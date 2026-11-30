"""segment：天地分离（algorithms.md §5，经典方法 v1）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.segment import segment_sky
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import FrameIndex, ProxyFrames
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.segmentation import SkyMask

SegmentMode = Literal["auto", "all_sky"]
_LOW_CONFIDENCE = 0.5
_OVERLAY_RGBA = (255, 120, 40, 120)  # 地景着色：橙色、半透明


class SegmentParams(BaseModel):
    mode: SegmentMode = Field(
        "auto",
        title="分割方式",
        description="auto：根据星点移动与地平线剪影自动分出天空和地景；"
        "all_sky：整幅都当天空（纯星空、没有地景的照片）。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "select"}},
    )
    max_frames: int = Field(
        24,
        ge=2,
        le=200,
        title="参与分割的帧数",
        description="从序列中均匀抽取的帧数。帧越多、时间跨度越大，星点移动越明显，分割越可靠。",
    )
    edge_radius: int = Field(
        0,
        ge=0,
        le=64,
        title="边缘贴合半径",
        description="导向滤波半径（代理图像素），决定软边缘的宽度与贴合程度；0 表示自动。",
    )


def _overlay(mask: np.ndarray) -> np.ndarray:
    """RGBA 叠加图：地景着色、天空透明（OpenCV 写 PNG 用 BGRA 顺序）。"""
    ground = (1.0 - mask)[..., None]
    r, g, b, a = _OVERLAY_RGBA
    color = np.array([b, g, r], dtype=np.float32)[None, None, :]
    bgra = np.concatenate([np.broadcast_to(color, (*mask.shape, 3)), ground * a], axis=2).astype(
        np.uint8
    )
    return bgra


class SegmentOperator(Operator[SegmentParams]):
    id: ClassVar[str] = "segment"
    version: ClassVar[int] = 1
    title: ClassVar[str] = "天地分离"
    description: ClassVar[str] = (
        "分出天空与地景，输出全序列共用的软蒙版。线索：天空中星点随时间移动而地景静止；"
        "看不到星的地平线附近，地景剪影比其上方的天空暗。"
    )
    params_model = SegmentParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "frames": FrameIndex,
        "proxies": ProxyFrames,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"mask": SkyMask}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: SegmentParams
    ) -> Mapping[str, Artifact]:
        index = get_input(inputs, "frames", FrameIndex)
        proxies = get_input(inputs, "proxies", ProxyFrames)
        by_id = {p.id: p for p in proxies.frames}
        ordered = [by_id[f.id] for f in index.frames if f.id in by_id]  # 按拍摄时间
        if not ordered:
            raise ValueError("没有可用的代理图")
        n = len(ordered)
        count = min(n, params.max_frames)
        picks = sorted({round(i * (n - 1) / max(1, count - 1)) for i in range(count)})
        ctx.log.info("开始天地分离", frames=len(picks), mode=params.mode)

        frames = []
        for k, i in enumerate(picks):
            ctx.check_cancelled()
            rgb = np.load(proxies.path(ordered[i].file)).astype(np.float32) / 65535.0
            frames.append(np.ascontiguousarray(rgb.mean(axis=2), dtype=np.float32))
            ctx.progress(k + 1, len(picks), "读取代理图")
        mh, mw = frames[0].shape
        first = next(f for f in index.frames if f.id == ordered[0].id)
        full_w, full_h = first.width, first.height

        if params.mode == "all_sky":
            mask, confidence, has_ground = np.ones((mh, mw), np.float32), 1.0, False
        else:
            result = segment_sky(frames, edge_radius=params.edge_radius or None)
            mask, confidence, has_ground = result.mask, result.confidence, result.has_ground
            if not result.used_motion:
                ctx.log.warning("帧数太少，无法利用星点移动，只按亮度分割，结果可能不准")
        np.save(ctx.workdir / "mask.npy", np.round(mask * 255).astype(np.uint8))
        ok, buf = cv2.imencode(".png", _overlay(mask))
        if ok:
            buf.tofile(ctx.workdir / "overlay.png")

        ground_fraction = float(1.0 - mask.mean())
        ctx.metric("ground_fraction", ground_fraction)
        ctx.metric("confidence", confidence)
        median = np.median(np.stack(frames), axis=0).astype(np.float32)
        view = auto_stretch(median)
        preview = np.repeat(view[..., None], 3, axis=2).astype(np.float32)
        tint = np.array([255.0, 120.0, 40.0], dtype=np.float32)
        alpha = (0.45 * (1.0 - mask))[..., None]
        preview = preview * (1 - alpha) + tint * alpha
        ctx.preview("mask", np.clip(preview, 0, 255).astype(np.uint8))
        if has_ground and confidence < _LOW_CONFIDENCE:
            ctx.log.warning("天地分离置信度较低，建议检查蒙版", confidence=round(confidence, 2))
        ctx.log.info(
            "天地分离完成",
            has_ground=has_ground,
            ground_fraction=round(ground_fraction, 3),
            confidence=round(confidence, 2),
        )
        return {
            "mask": SkyMask(
                file="mask.npy",
                overlay="overlay.png" if ok else None,
                width=full_w,
                height=full_h,
                mask_width=mw,
                mask_height=mh,
                has_ground=has_ground,
                confidence=round(confidence, 4),
            )
        }
