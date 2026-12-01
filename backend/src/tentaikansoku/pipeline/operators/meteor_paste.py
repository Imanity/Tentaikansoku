"""meteor_paste：把被接受的流星贴回合成结果（algorithms.md §10.2）。

对每颗流星：全分辨率解码它所在的帧，只把流星附近的区域重采样到基准帧，减去天空堆栈（不含任何
瞬态目标，正好是背景模型）得到残差；再减去流星外侧一圈的残差中值（抵消该帧天光与基准的差别），
只取流星软带内的正残差，乘以天空蒙版（被地景遮挡的部分不贴），按亮度系数加到合成结果上。
两种贴回位置：

- **星空对齐**（stars）：流星按其所在帧的天空位置贴到基准时刻的星空坐标，同一辐射点的流星汇聚。
  整夜序列中离基准帧很远的帧，星空已转出画面，那里的流星贴不上；
- **地景对齐**（ground）：流星留在它在原片中的像素位置（固定机位下与合成结果同一坐标），整夜的
  流星都在画面内，但辐射点不再汇聚。背景取前后相邻帧重采样到本帧后的逐像素中值（天空堆栈只覆盖
  基准时刻的星空，对远离基准帧的帧不适用）。
"""

from __future__ import annotations

import math
import shutil
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Literal

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.align.transform import relative_transform
from tentaikansoku.core.calibration import CalibrationFrames
from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.hotpixels import HotPixelMap
from tentaikansoku.core.io import load_linear
from tentaikansoku.core.segment import sample_mask
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.alignment import CameraSpec, TransformSet, TransformSpec
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.frames import FrameIndex, ProxyFrames, WhiteBalance
from tentaikansoku.pipeline.meteors import (
    MeteorCandidate,
    MeteorCandidates,
    MeteorLayer,
    MeteorPatch,
    MeteorReviewInput,
)
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.operators.stack import downscale
from tentaikansoku.pipeline.segmentation import SkyMask

_DECODE_BYTES_PER_PIXEL = 16
_PREVIEW_LONG_EDGE = 2048
_NEIGHBORS = 2  # 地景对齐：前后各取这么多帧作背景
Placement = Literal["stars", "ground"]
MeteorGeometry = tuple[str, float, float, float, float, float]
"""``(候选 ID, x0, y0, x1, y1, 线宽)``，全分辨率基准帧坐标。"""


class PasteParams(BaseModel):
    auto_accept: bool = Field(
        True,
        title="自动贴回高置信度流星",
        description="开启时，没有人工审核的高置信度流星默认贴回；关闭时只贴回在「流星」视图中"
        "接受过的。被否决的候选始终不贴回。",
        json_schema_extra={"x-ui": {"basic": True}},
    )
    gain: float = Field(
        1.0,
        ge=0.0,
        le=3.0,
        title="流星亮度",
        description="贴回时流星亮度的倍数：1 为原始亮度。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "slider", "step": 0.1}},
    )
    feather: float = Field(
        2.0,
        ge=0.5,
        le=10.0,
        title="边缘柔化（像素）",
        description="流星软带边缘的过渡宽度（全分辨率像素）。",
    )
    placement: Placement = Field(
        "stars",
        title="贴回位置",
        description="stars：按星空对齐，流星贴到基准时刻的星空位置，同一辐射点的流星汇聚；"
        "整夜序列中星空转出画面的流星贴不上。ground：按地景对齐，流星留在它在原片中的位置，"
        "整夜的流星都在画面内，但辐射点不再汇聚（固定机位整夜流星合成常用）。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "select"}},
    )


def _distance_to_segment(
    xs: npt.NDArray[np.float32], ys: npt.NDArray[np.float32], seg: tuple[float, float, float, float]
) -> npt.NDArray[np.float32]:
    x0, y0, x1, y1 = seg
    dx, dy = x1 - x0, y1 - y0
    length2 = max(dx * dx + dy * dy, 1e-9)
    t = np.clip(((xs - x0) * dx + (ys - y0) * dy) / length2, 0.0, 1.0)
    px, py = x0 + t * dx, y0 + t * dy
    return np.asarray(np.hypot(xs - px, ys - py), dtype=np.float32)


def paste_frame(
    item: tuple[str, str, TransformSpec, list[MeteorGeometry]],
    *,
    camera: CameraSpec | None,
    sky_path: str,
    mask_path: str,
    width: int,
    height: int,
    white_balance: WhiteBalance,
    hot_pixels: HotPixelMap | None,
    calibration: CalibrationFrames | None,
    feather: float,
    out_dir: str,
) -> list[MeteorPatch]:
    """计算进程中执行：解码一帧，提取其中各流星的残差图像块（基准帧坐标，线性 RGB）。"""
    frame_id, source, spec, meteors = item
    image = load_linear(
        Path(source),
        white_balance=white_balance,
        hot_pixels=hot_pixels,
        calibration=calibration,
    )
    transform = spec.to_core(camera)
    sky = np.load(sky_path, mmap_mode="r")
    mask = np.load(mask_path).astype(np.float32) / 255.0
    patches: list[MeteorPatch] = []
    for cid, x0, y0, x1, y1, line_width in meteors:
        half = max(2.0, 1.2 * line_width)
        box = _box((x0, y0, x1, y1), half, feather, width, height)
        if box is None:
            continue
        xa, xb, ya, yb = box
        gx, gy = np.meshgrid(
            np.arange(xa, xb, dtype=np.float32), np.arange(ya, yb, dtype=np.float32)
        )
        sx, sy = transform.from_reference(gx.ravel(), gy.ravel())
        map_x = np.asarray(sx, dtype=np.float32).reshape(gx.shape)
        map_y = np.asarray(sy, dtype=np.float32).reshape(gx.shape)
        warped = np.asarray(
            cv2.remap(
                image,
                map_x,
                map_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(np.nan, np.nan, np.nan),
            ),
            dtype=np.float32,
        )
        residual = warped - np.asarray(sky[ya:yb, xa:xb], dtype=np.float32)
        patches.append(
            _save_patch(
                cid,
                residual,
                gx,
                gy,
                (x0, y0, x1, y1),
                half,
                feather,
                mask,
                width,
                height,
                (xa, ya),
                out_dir,
            )
        )
    workers.log("debug", "已提取流星", frame_id=frame_id, meteors=len(patches))
    return patches


def _box(
    seg: tuple[float, float, float, float], half: float, feather: float, width: int, height: int
) -> tuple[int, int, int, int] | None:
    x0, y0, x1, y1 = seg
    pad = math.ceil(half + feather + 16)
    xa, xb = max(0, math.floor(min(x0, x1)) - pad), min(width, math.ceil(max(x0, x1)) + pad + 1)
    ya, yb = max(0, math.floor(min(y0, y1)) - pad), min(height, math.ceil(max(y0, y1)) + pad + 1)
    if xb - xa < 4 or yb - ya < 4:
        return None
    return xa, xb, ya, yb


def _save_patch(
    cid: str,
    residual: npt.NDArray[np.float32],
    gx: npt.NDArray[np.float32],
    gy: npt.NDArray[np.float32],
    seg: tuple[float, float, float, float],
    half: float,
    feather: float,
    mask: npt.NDArray[np.float32],
    width: int,
    height: int,
    origin: tuple[int, int],
    out_dir: str,
) -> MeteorPatch:
    """残差减去流星外侧一圈的中值，只取软带内的正残差，乘以天空蒙版，存为图像块。"""
    d = _distance_to_segment(gx, gy, seg)
    ring = (d > half + feather + 4) & np.isfinite(residual).all(axis=2)
    offset = np.nanmedian(residual[ring], axis=0) if ring.sum() > 20 else np.zeros(3)
    clean = np.nan_to_num(residual - offset.astype(np.float32), nan=0.0)
    soft = np.clip((half + feather - d) / feather, 0.0, 1.0)
    in_sky = sample_mask(mask, gx, gy, width, height)
    patch = np.clip(clean, 0.0, None) * (soft * in_sky)[..., None]
    file = f"patches/{cid}.npy"
    (Path(out_dir) / "patches").mkdir(exist_ok=True)
    np.save(Path(out_dir) / file, patch.astype(np.float32))
    h, w = patch.shape[:2]
    return MeteorPatch(candidate=cid, x=origin[0], y=origin[1], width=w, height=h, file=file)


def paste_frame_ground(
    item: tuple[str, str, TransformSpec, list[tuple[str, TransformSpec]], list[MeteorGeometry]],
    *,
    camera: CameraSpec | None,
    mask_path: str,
    width: int,
    height: int,
    white_balance: WhiteBalance,
    hot_pixels: HotPixelMap | None,
    calibration: CalibrationFrames | None,
    feather: float,
    out_dir: str,
) -> list[MeteorPatch]:
    """计算进程中执行（按地景对齐）：流星的图像块留在本帧坐标中，背景为相邻帧的逐像素中值。

    相邻帧逐帧解码，只把各流星附近的区域重采样到本帧后保留，解码图随即释放。
    """
    frame_id, source, spec, neighbors, meteors = item
    decode = {
        "white_balance": white_balance,
        "hot_pixels": hot_pixels,
        "calibration": calibration,
    }
    image = load_linear(Path(source), **decode)  # type: ignore[arg-type]
    target = spec.to_core(camera)
    mask = np.load(mask_path).astype(np.float32) / 255.0
    boxes: list[
        tuple[
            str,
            tuple[float, float, float, float],
            float,
            tuple[int, int, int, int],
            npt.NDArray[np.float32],
            npt.NDArray[np.float32],
            list[npt.NDArray[np.float32]],
        ]
    ] = []
    for cid, x0, y0, x1, y1, line_width in meteors:
        half = max(2.0, 1.2 * line_width)
        box = _box((x0, y0, x1, y1), half, feather, width, height)
        if box is None:
            continue
        xa, xb, ya, yb = box
        gx, gy = np.meshgrid(
            np.arange(xa, xb, dtype=np.float32), np.arange(ya, yb, dtype=np.float32)
        )
        boxes.append((cid, (x0, y0, x1, y1), half, box, gx, gy, []))
    for n_source, n_spec in neighbors:
        other = load_linear(Path(n_source), **decode)  # type: ignore[arg-type]
        rel = relative_transform(target, n_spec.to_core(camera))
        for _, _, _, _, gx, gy, backgrounds in boxes:
            sx, sy = rel.from_reference(gx.ravel(), gy.ravel())
            backgrounds.append(
                np.asarray(
                    cv2.remap(
                        other,
                        np.asarray(sx, dtype=np.float32).reshape(gx.shape),
                        np.asarray(sy, dtype=np.float32).reshape(gx.shape),
                        cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(np.nan, np.nan, np.nan),
                    ),
                    dtype=np.float32,
                )
            )
        del other
    patches: list[MeteorPatch] = []
    for cid, seg, half, (xa, xb, ya, yb), gx, gy, backgrounds in boxes:
        region = np.asarray(image[ya:yb, xa:xb], dtype=np.float32)
        if backgrounds:
            with warnings.catch_warnings():  # 全为 NaN 的像素（相邻帧在此无数据）
                warnings.simplefilter("ignore", RuntimeWarning)
                background = np.nanmedian(np.stack(backgrounds), axis=0).astype(np.float32)
            residual = region - background
        else:  # 没有对齐的相邻帧：只减去外侧一圈的中值（软带内的星点会一起贴上）
            residual = region
        patches.append(
            _save_patch(
                cid, residual, gx, gy, seg, half, feather, mask, width, height, (xa, ya), out_dir
            )
        )
    workers.log("debug", "已提取流星（按地景对齐）", frame_id=frame_id, meteors=len(patches))
    return patches


class MeteorPasteOperator(Operator[PasteParams]):
    id: ClassVar[str] = "meteor_paste"
    version: ClassVar[int] = 2  # 按地景对齐；帧坐标的候选几何
    title: ClassVar[str] = "流星贴回"
    description: ClassVar[str] = (
        "把被接受的流星从各自的帧中取出，按天空对齐贴回合成结果；被地景遮挡的部分不贴。"
        "同时输出单独的流星图层，可在导出时分层保存。"
    )
    params_model = PasteParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "image": ImageLayer,
        "sky": ImageLayer,
        "mask": SkyMask,
        "transforms": TransformSet,
        "frames": FrameIndex,
        "proxies": ProxyFrames,
        "meteors": MeteorCandidates,
        "review": MeteorReviewInput,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer, "layer": MeteorLayer}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: PasteParams
    ) -> Mapping[str, Artifact]:
        composed = get_input(inputs, "image", ImageLayer)
        sky = get_input(inputs, "sky", ImageLayer)
        mask = get_input(inputs, "mask", SkyMask)
        transforms = get_input(inputs, "transforms", TransformSet)
        index = get_input(inputs, "frames", FrameIndex)
        proxies = get_input(inputs, "proxies", ProxyFrames)
        candidates = get_input(inputs, "meteors", MeteorCandidates)
        review = get_input(inputs, "review", MeteorReviewInput)
        width, height = composed.width, composed.height

        result_path = ctx.workdir / "result.npy"
        shutil.copyfile(composed.path(composed.file), result_path)
        outputs: dict[str, Artifact] = {
            "image": ImageLayer(file="result.npy", width=width, height=height, channels=3),
            "layer": MeteorLayer(width=width, height=height),
        }
        accepted = candidates.accepted(review.decisions, auto_accept=params.auto_accept)
        if not accepted or params.gain == 0:
            ctx.metric("meteors_pasted", 0)
            ctx.log.info("没有要贴回的流星", candidates=len(candidates.candidates))
            return outputs

        sources = {f.id: f.source for f in index.frames}
        specs = {f.id: f.transform for f in transforms.frames}
        decode: dict[str, Any] = {
            "camera": transforms.camera,
            "mask_path": str(mask.path(mask.file)),
            "width": width,
            "height": height,
            "white_balance": proxies.settings.white_balance,
            "hot_pixels": proxies.hot_pixel_map(),
            "calibration": proxies.calibration_frames(),
            "feather": params.feather,
            "out_dir": str(ctx.workdir),
        }
        frame_bytes = width * height * _DECODE_BYTES_PER_PIXEL
        if params.placement == "ground":
            items_g = self._ground_items(accepted, sources, specs, index, transforms)
            ctx.log.info("开始贴回流星（按地景对齐）", meteors=len(accepted), frames=len(items_g))
            results = ctx.map(
                paste_frame_ground,
                items_g,
                label="提取流星",
                max_parallel=max(1, int(ctx.memory_budget // (2 * frame_bytes))),
                **decode,
            )
        else:
            by_frame: dict[str, list[MeteorGeometry]] = {}
            outside = 0
            for c in accepted:
                seg = c.reference_segment
                if seg is None or not c.in_view:
                    outside += 1
                    continue
                if c.frame_id in sources and specs.get(c.frame_id) is not None:
                    by_frame.setdefault(c.frame_id, []).append((c.id, *seg, c.width))
            ctx.metric("meteors_outside_view", outside)
            if outside:
                ctx.log.warning(
                    "部分流星所在的天区已转出基准帧画面，按星空对齐贴不上；"
                    "整夜合成可把「贴回位置」改为按地景对齐",
                    meteors=outside,
                )
            items = [
                (fid, sources[fid], spec, geoms)
                for fid, geoms in by_frame.items()
                if (spec := specs[fid]) is not None
            ]
            ctx.log.info("开始贴回流星", meteors=len(accepted) - outside, frames=len(items))
            results = ctx.map(
                paste_frame,
                items,
                label="提取流星",
                max_parallel=max(1, int(ctx.memory_budget // frame_bytes)),
                sky_path=str(sky.path(sky.file)),
                **decode,
            )
        patches = [p for frame_patches in results for p in frame_patches]
        ctx.metric("meteors_pasted", len(patches))
        result = np.load(result_path, mmap_mode="r+")
        for p in patches:
            data = np.load(ctx.workdir / p.file)
            region = result[p.y : p.y + p.height, p.x : p.x + p.width]
            region += np.float32(params.gain) * data
        result.flush()
        outputs["layer"] = MeteorLayer(
            width=width, height=height, gain=params.gain, patches=patches
        )
        ctx.preview("result", auto_stretch(downscale(np.asarray(result), _PREVIEW_LONG_EDGE)))
        ctx.log.info("流星贴回完成", meteors=len(patches), gain=params.gain)
        return outputs

    @staticmethod
    def _ground_items(
        accepted: list[MeteorCandidate],
        sources: Mapping[str, str],
        specs: Mapping[str, TransformSpec | None],
        index: FrameIndex,
        transforms: TransformSet,
    ) -> list[
        tuple[str, str, TransformSpec, list[tuple[str, TransformSpec]], list[MeteorGeometry]]
    ]:
        """按帧分组；每帧配上时间上最近的、已对齐的前后各 ``_NEIGHBORS`` 帧作背景。"""
        usable_ids = {f.id for f in transforms.usable() if f.transform is not None}
        ordered = [f.id for f in index.frames if f.id in usable_ids]
        position = {fid: k for k, fid in enumerate(ordered)}
        by_frame: dict[str, list[MeteorGeometry]] = {}
        for c in accepted:
            if c.frame_id in position:
                by_frame.setdefault(c.frame_id, []).append((c.id, *c.frame_segment, c.width))
        items = []
        for fid, geoms in by_frame.items():
            spec = specs.get(fid)
            if spec is None or fid not in sources:
                continue
            k = position[fid]
            near = ordered[max(0, k - _NEIGHBORS) : k] + ordered[k + 1 : k + 1 + _NEIGHBORS]
            neighbors = [
                (sources[n], ns) for n in near if n in sources and (ns := specs.get(n)) is not None
            ]
            items.append((fid, sources[fid], spec, neighbors, geoms))
        return items
