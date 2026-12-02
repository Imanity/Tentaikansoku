"""meteor_paste：把被接受的流星贴回合成结果（algorithms.md §10.2）。

对每颗流星：逐帧解码原片及前后相邻帧，只重采样流星附近的图像块；相邻帧中值作背景，再扣除
带外稳健空间背景。平滑信噪比决定正残差支持区，避免把噪声整带整流成亮底。
流星软带乘以天空蒙版（被地景遮挡的部分不贴），按亮度系数加到合成结果上。
两种贴回位置：

- **星空对齐**（stars）：流星按其所在帧的天空位置贴到基准时刻的星空坐标，同一辐射点的流星汇聚。
  整夜序列中离基准帧很远的帧，星空已转出画面，那里的流星贴不上；
- **地景对齐**（ground）：流星留在它在原片中的像素位置（固定机位下与合成结果同一坐标），整夜的
  流星都在画面内，但辐射点不再汇聚。两种位置都使用相邻帧背景，以跟随天光和薄云的变化。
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
from tentaikansoku.core.meteor_patch import positive_line_residual, remove_patch_background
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
    """扣除流星外侧的稳健空间背景，只取软带内的正残差，乘以天空蒙版，存为图像块。"""
    d = _distance_to_segment(gx, gy, seg)
    ring = (d > half + feather + 4) & np.isfinite(residual).all(axis=2)
    clean = remove_patch_background(residual, ring)
    soft = np.clip((half + feather - d) / feather, 0.0, 1.0)
    in_sky = sample_mask(mask, gx, gy, width, height)
    patch = positive_line_residual(clean, ring) * (soft * in_sky)[..., None]
    file = f"patches/{cid}.npy"
    (Path(out_dir) / "patches").mkdir(exist_ok=True)
    np.save(Path(out_dir) / file, patch.astype(np.float32))
    h, w = patch.shape[:2]
    return MeteorPatch(candidate=cid, x=origin[0], y=origin[1], width=w, height=h, file=file)


def paste_frame(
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
    placement: Placement = "ground",
) -> list[MeteorPatch]:
    """计算进程中执行：背景取相邻帧的逐像素中值，图像块按星空或地景坐标输出。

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
        workers.check_cancelled()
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
        workers.check_cancelled()
        other = load_linear(Path(n_source), **decode)  # type: ignore[arg-type]
        other_transform = n_spec.to_core(camera)
        rel = (
            relative_transform(target, other_transform)
            if placement == "ground"
            else other_transform
        )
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
        workers.check_cancelled()
        if placement == "ground":
            region = np.asarray(image[ya:yb, xa:xb], dtype=np.float32)
        else:
            sx, sy = target.from_reference(gx.ravel(), gy.ravel())
            region = np.asarray(
                cv2.remap(
                    image,
                    np.asarray(sx, dtype=np.float32).reshape(gx.shape),
                    np.asarray(sy, dtype=np.float32).reshape(gx.shape),
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(np.nan, np.nan, np.nan),
                ),
                dtype=np.float32,
            )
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
    workers.log("debug", "已提取流星", frame_id=frame_id, meteors=len(patches), placement=placement)
    return patches


class MeteorPasteOperator(Operator[PasteParams]):
    id: ClassVar[str] = "meteor_paste"
    version: ClassVar[int] = 5  # 相邻帧背景、空间匹配与噪声支持区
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
        items = self._paste_items(accepted, sources, specs, index, transforms, params.placement)
        outside = sum(c.reference_segment is None or not c.in_view for c in accepted)
        ctx.metric("meteors_outside_view", outside if params.placement == "stars" else 0)
        if outside and params.placement == "stars":
            ctx.log.warning("部分流星已转出基准帧画面，可改为按地景对齐", meteors=outside)
        ctx.log.info(
            "开始贴回流星",
            meteors=sum(len(x[-1]) for x in items),
            frames=len(items),
            placement=params.placement,
            background="temporal",
        )
        results = ctx.map(
            paste_frame,
            items,
            label="提取流星",
            max_parallel=max(1, int(ctx.memory_budget // (2 * frame_bytes))),
            placement=params.placement,
            progress_range=(0.0, 0.9),
            **decode,
        )
        patches = [p for frame_patches in results for p in frame_patches]
        ctx.metric("meteors_pasted", len(patches))
        result = np.load(result_path, mmap_mode="r+")
        for i, p in enumerate(patches):
            ctx.check_cancelled()
            data = np.load(ctx.workdir / p.file)
            region = result[p.y : p.y + p.height, p.x : p.x + p.width]
            region += np.float32(params.gain) * data
            ctx.progress(
                i + 1, len(patches), "贴回流星", fraction=0.9 + 0.08 * (i + 1) / len(patches)
            )
        result.flush()
        outputs["layer"] = MeteorLayer(
            width=width, height=height, gain=params.gain, patches=patches
        )
        ctx.preview("result", auto_stretch(downscale(np.asarray(result), _PREVIEW_LONG_EDGE)))
        ctx.log.info("流星贴回完成", meteors=len(patches), gain=params.gain)
        return outputs

    @staticmethod
    def _paste_items(
        accepted: list[MeteorCandidate],
        sources: Mapping[str, str],
        specs: Mapping[str, TransformSpec | None],
        index: FrameIndex,
        transforms: TransformSet,
        placement: Placement,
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
                seg = c.frame_segment if placement == "ground" else c.reference_segment
                if seg is not None and (placement == "ground" or c.in_view):
                    by_frame.setdefault(c.frame_id, []).append((c.id, *seg, c.width))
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
