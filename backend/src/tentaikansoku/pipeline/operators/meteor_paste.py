"""meteor_paste：把被接受的流星贴回合成结果（algorithms.md §10.2）。

对每颗流星：全分辨率解码它所在的帧，只把流星附近的区域重采样到基准帧，减去天空堆栈（不含任何
瞬态目标，正好是背景模型）得到残差；再减去流星外侧一圈的残差中值（抵消该帧天光与基准的差别），
只取流星软带内的正残差，乘以天空蒙版（被地景遮挡的部分不贴），按亮度系数加到合成结果上。
流星按其所在帧的天空位置贴到基准时刻的星空坐标，这是摄影上的通行做法。
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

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
        pad = math.ceil(half + feather + 16)
        xa, xb = max(0, math.floor(min(x0, x1)) - pad), min(width, math.ceil(max(x0, x1)) + pad + 1)
        ya, yb = (
            max(0, math.floor(min(y0, y1)) - pad),
            min(height, math.ceil(max(y0, y1)) + pad + 1),
        )
        if xb - xa < 4 or yb - ya < 4:
            continue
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
        d = _distance_to_segment(gx, gy, (x0, y0, x1, y1))
        ring = (d > half + feather + 4) & np.isfinite(residual).all(axis=2)
        offset = np.nanmedian(residual[ring], axis=0) if ring.sum() > 20 else np.zeros(3)
        residual = np.nan_to_num(residual - offset.astype(np.float32), nan=0.0)
        soft = np.clip((half + feather - d) / feather, 0.0, 1.0)
        in_sky = sample_mask(mask, gx, gy, width, height)
        patch = np.clip(residual, 0.0, None) * (soft * in_sky)[..., None]
        file = f"patches/{cid}.npy"
        (Path(out_dir) / "patches").mkdir(exist_ok=True)
        np.save(Path(out_dir) / file, patch.astype(np.float32))
        patches.append(
            MeteorPatch(candidate=cid, x=xa, y=ya, width=xb - xa, height=yb - ya, file=file)
        )
    workers.log("debug", "已提取流星", frame_id=frame_id, meteors=len(patches))
    return patches


class MeteorPasteOperator(Operator[PasteParams]):
    id: ClassVar[str] = "meteor_paste"
    version: ClassVar[int] = 1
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
        ctx.metric("meteors_pasted", len(accepted))
        if not accepted or params.gain == 0:
            ctx.log.info("没有要贴回的流星", candidates=len(candidates.candidates))
            return outputs

        sources = {f.id: f.source for f in index.frames}
        specs = {f.id: f.transform for f in transforms.frames}
        by_frame: dict[str, list[tuple[str, float, float, float, float, float]]] = {}
        for c in accepted:
            if c.frame_id in sources and specs.get(c.frame_id) is not None:
                by_frame.setdefault(c.frame_id, []).append((c.id, c.x0, c.y0, c.x1, c.y1, c.width))
        items = [
            (fid, sources[fid], specs[fid], geoms)
            for fid, geoms in by_frame.items()
            if specs[fid] is not None
        ]
        parallel = max(1, int(ctx.memory_budget // (width * height * _DECODE_BYTES_PER_PIXEL)))
        ctx.log.info("开始贴回流星", meteors=len(accepted), frames=len(items))
        results = ctx.map(
            paste_frame,
            items,
            label="提取流星",
            max_parallel=parallel,
            camera=transforms.camera,
            sky_path=str(sky.path(sky.file)),
            mask_path=str(mask.path(mask.file)),
            width=width,
            height=height,
            white_balance=proxies.settings.white_balance,
            hot_pixels=proxies.hot_pixel_map(),
            calibration=proxies.calibration_frames(),
            feather=params.feather,
            out_dir=str(ctx.workdir),
        )
        patches = [p for frame_patches in results for p in frame_patches]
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
