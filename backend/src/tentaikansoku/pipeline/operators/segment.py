"""segment：天地分离（algorithms.md §5，经典方法 v1 + 笔刷约束精修）。"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from time import perf_counter
from typing import ClassVar, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.segment import LABEL_GROUND, LABEL_SKY, rasterize_strokes, segment_sky
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import FrameIndex, GroundFramesInput, ProxyFrames
from tentaikansoku.pipeline.models import ModelUnavailableError, SkyModelInput, open_sky_predictor
from tentaikansoku.pipeline.operator import (
    OpContext,
    Operator,
    get_input,
    get_optional_input,
)
from tentaikansoku.pipeline.segmentation import MaskStrokesInput, SkyMask

SegmentMode = Literal["auto", "all_sky"]
SegmentSource = Literal["sequence", "ground_frames"]
_LOW_CONFIDENCE = 0.5
_OVERLAY_RGBA = (255, 120, 40, 120)  # 地景着色：橙色、半透明
_GROUND_TINT = (255.0, 120.0, 40.0)
_STROKE_TINTS = {LABEL_SKY: (60.0, 170.0, 255.0), LABEL_GROUND: (230.0, 50.0, 50.0)}


class SegmentParams(BaseModel):
    method: Literal["auto", "classic", "ai"] = Field(
        "auto",
        title="分割算法",
        description="auto：已安装天空模型时融合 AI 与时序线索，否则使用经典分割；"
        "classic：仅使用时序与剪影；ai：必须使用天空模型。人工笔刷始终优先。",
        json_schema_extra={
            "x-ui": {
                "basic": True,
                "widget": "select",
                "labels": {
                    "auto": "自动（优先 AI）",
                    "classic": "经典分割",
                    "ai": "AI 与时序融合",
                },
            }
        },
    )
    device: Literal["cuda", "cpu"] = Field(
        "cuda",
        title="模型计算设备",
        description="默认优先 GPU；CUDA 不可用或显存不足时回退 CPU 模型推理。"
        "每次只推理至多三张代理图，模型不会在各个 CPU 工作进程中重复加载。",
        json_schema_extra={
            "x-ui": {
                "widget": "select",
                "labels": {
                    "cuda": "GPU（不可用时使用 CPU）",
                    "cpu": "CPU",
                },
            }
        },
    )
    mode: SegmentMode = Field(
        "auto",
        title="分割方式",
        description="auto：根据星点移动与地平线剪影自动分出天空和地景；"
        "all_sky：整幅都当天空（纯星空、没有地景的照片）。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "select"}},
    )
    source: SegmentSource = Field(
        "sequence",
        title="分割依据",
        description="sequence：用序列本身（固定机位）；ground_frames：只用指定的地景帧"
        "（跟踪拍摄时，跟踪帧中地景在移动，用未跟踪拍摄的地景帧分割）。",
        json_schema_extra={"x-ui": {"widget": "select"}},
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
        title="羽化宽度",
        description="天空与地景之间软过渡的宽度（导向滤波半径，代理图像素）。"
        "越大过渡越宽，越能贴合树枝等细碎轮廓；0 表示自动（约为画面宽度的 1/400）。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "slider", "step": 1}},
    )
    stroke_reach: float = Field(
        0.1,
        ge=0.02,
        le=0.5,
        title="笔刷影响范围",
        description="蒙版笔刷是硬约束：画到的地方一定是所选类别。笔刷周围这个范围（占画面宽度的"
        "比例）内，与笔刷颜色相近、相连的区域会一起重新判定，边界贴合到明暗边缘；范围外不变。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 0.01}},
    )


def _preview(view: np.ndarray, mask: np.ndarray, labels: np.ndarray | None) -> np.ndarray:
    """预览图：地景着色；有笔刷时把笔刷叠加上去（蓝 = 加天空，红 = 加地景）。"""
    preview = np.repeat(view[..., None], 3, axis=2).astype(np.float32)
    alpha = np.asarray(0.45 * (1.0 - mask), np.float32)[..., None]
    preview = np.asarray(preview * (1 - alpha) + np.array(_GROUND_TINT, np.float32) * alpha)
    if labels is not None:
        for value, tint in _STROKE_TINTS.items():
            hit = labels == value
            preview[hit] = 0.4 * preview[hit] + 0.6 * np.array(tint, np.float32)
    return np.clip(preview, 0, 255).astype(np.uint8)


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
    version: ClassVar[int] = 4  # AI-02：可选模型与经典结果融合，笔刷优先
    title: ClassVar[str] = "天地分离"
    description: ClassVar[str] = (
        "分出天空与地景，输出全序列共用的软蒙版。自动优先使用已安装的天空模型与时序融合，"
        "也可选择经典方法。线索：天空中星点随时间移动而地景静止；"
        "看不到星的地平线附近，地景剪影比其上方的天空暗。"
        "用户的蒙版笔刷（加天空 / 加地景）作为硬约束，在笔刷附近重新分割，边缘自动贴合。"
    )
    params_model = SegmentParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "frames": FrameIndex,
        "proxies": ProxyFrames,
        "strokes": MaskStrokesInput,
        "ground_frames": GroundFramesInput,
        "model": SkyModelInput,
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset({"ground_frames", "model"})
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"mask": SkyMask}
    reviewable: ClassVar[bool] = True

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: SegmentParams
    ) -> Mapping[str, Artifact]:
        index = get_input(inputs, "frames", FrameIndex)
        proxies = get_input(inputs, "proxies", ProxyFrames)
        strokes = get_input(inputs, "strokes", MaskStrokesInput).to_core()
        by_id = {p.id: p for p in proxies.frames}
        ordered = [by_id[f.id] for f in index.frames if f.id in by_id]  # 按拍摄时间
        if params.source == "ground_frames":
            ground_input = get_optional_input(inputs, "ground_frames", GroundFramesInput)
            chosen = set(ground_input.frames) if ground_input is not None else set()
            if not chosen:
                raise ValueError("按地景帧分割需要先指定地景帧（帧视图中按 G）")
            ordered = [p for p in ordered if p.id in chosen]
        if not ordered:
            raise ValueError("没有可用的代理图")
        n = len(ordered)
        count = min(n, params.max_frames)
        picks = sorted({round(i * (n - 1) / max(1, count - 1)) for i in range(count)})
        ctx.log.info("开始天地分离", frames=len(picks), mode=params.mode, strokes=len(strokes))

        frames = []
        probabilities: list[np.ndarray] = []
        asset = get_optional_input(inputs, "model", SkyModelInput) or SkyModelInput()
        use_ai = (
            params.mode != "all_sky"
            and params.method != "classic"
            and (params.method == "ai" or asset.availability == "ready")
        )
        if use_ai and asset.availability != "ready":
            raise ModelUnavailableError("天空模型未就绪，请安装 AI 依赖和权重，或选择 classic")
        model_picks = {0, len(picks) // 2, len(picks) - 1}
        color_sum: np.ndarray | None = None
        model_device: str | None = None
        model_seconds = 0.0
        with ExitStack() as stack:
            predictor = None
            if use_ai:
                ctx.progress(0, 1, "加载天空分割模型", fraction=0.01)
                started = perf_counter()
                predictor = stack.enter_context(
                    open_sky_predictor(asset, params.device, ctx.check_cancelled)
                )
                model_seconds += perf_counter() - started
            elif params.method == "auto" and params.mode != "all_sky":
                ctx.log.info("天空模型未就绪，使用经典分割", availability=asset.availability)
            for k, i in enumerate(picks):
                ctx.check_cancelled()
                rgb = np.load(proxies.path(ordered[i].file)).astype(np.float32) / 65535.0
                frames.append(np.ascontiguousarray(rgb.mean(axis=2), dtype=np.float32))
                color_sum = rgb if color_sum is None else color_sum + rgb
                if predictor is not None and k in model_picks:
                    ctx.progress(
                        k, len(picks), "模型识别天空", fraction=0.05 + 0.6 * k / len(picks)
                    )
                    started = perf_counter()
                    probabilities.append(predictor.predict(rgb))
                    model_seconds += perf_counter() - started
                    ctx.check_cancelled()
                ctx.progress(
                    k + 1, len(picks), "读取代理图", fraction=0.05 + 0.6 * (k + 1) / len(picks)
                )
            if predictor is not None:
                model_device = predictor.device
                if predictor.fallback_reason:
                    ctx.log.warning("天空模型回退 CPU", reason=predictor.fallback_reason)
        assert color_sum is not None
        color = (color_sum / np.float32(len(picks))).astype(np.float32)  # 笔刷精修的颜色依据
        del color_sum
        mh, mw = frames[0].shape
        first = next(f for f in index.frames if f.id == ordered[0].id)
        full_w, full_h = first.width, first.height

        edited = 0.0
        disagreement = 0.0
        used_motion = True
        labels = None
        probability = (
            np.median(np.stack(probabilities), axis=0).astype(np.float32) if probabilities else None
        )
        ctx.progress(0, 1, "融合天空蒙版与笔刷修正", fraction=0.7)
        if params.mode == "all_sky":
            mask, confidence, has_ground = np.ones((mh, mw), np.float32), 1.0, False
            if strokes:
                ctx.log.warning("分割方式为 all_sky（整幅都当天空），蒙版笔刷不生效")
        else:
            result = segment_sky(
                frames,
                edge_radius=params.edge_radius or None,
                strokes=strokes,
                stroke_reach=params.stroke_reach,
                color=color,
                sky_probability=probability,
            )
            mask, confidence, has_ground = result.mask, result.confidence, result.has_ground
            edited = result.edited_fraction
            used_motion = result.used_motion
            disagreement = result.model_disagreement
            if strokes:
                labels = rasterize_strokes(strokes, mw, mh)
        ctx.progress(0, 1, "保存天空蒙版", fraction=0.94)
        np.save(ctx.workdir / "mask.npy", np.round(mask * 255).astype(np.uint8))
        ctx.check_cancelled()
        ok, buf = cv2.imencode(".png", _overlay(mask))
        if ok:
            buf.tofile(ctx.workdir / "overlay.png")

        ground_fraction = float(1.0 - mask.mean())
        ctx.metric("ground_fraction", ground_fraction)
        ctx.metric("confidence", confidence)
        ctx.metric("stroke_count", len(strokes))
        ctx.metric("stroke_edited_fraction", edited)
        ctx.metric("model_used", int(use_ai))
        ctx.metric("model_frames", len(probabilities))
        ctx.metric("model_seconds", model_seconds)
        ctx.metric("model_disagreement", disagreement)
        if model_device is not None:
            ctx.metric("model_cuda", int(model_device == "cuda"))
        median = np.median(np.stack(frames), axis=0).astype(np.float32)
        ctx.preview("mask", _preview(auto_stretch(median), mask, labels))
        if use_ai and not strokes and disagreement > 0.05:
            ctx.request_review(
                f"模型与经典分割在 {disagreement:.1%} 的区域有分歧。"
                "请检查地平线、云雾与树枝，必要时用笔刷修正；模型置信分数不代表真实正确率。"
            )
        elif has_ground and not strokes and not used_motion and not use_ai:
            ctx.request_review(
                "帧数太少（少于 3 帧），无法利用星点移动，只按亮度分割，结果可能不准。"
                "请在帧视图中检查蒙版（M），必要时用「编辑蒙版」的笔刷修正。"
            )
        elif has_ground and not strokes and confidence < _LOW_CONFIDENCE:
            ctx.request_review(
                f"天地分离置信度较低（{confidence:.2f}）：天空与地景不易区分（如低云、雾带、"
                "被照亮的前景）。请在帧视图中检查蒙版（M），必要时用「编辑蒙版」的笔刷修正。"
            )
        ctx.log.info(
            "天地分离完成",
            has_ground=has_ground,
            ground_fraction=round(ground_fraction, 3),
            confidence=round(confidence, 2),
            strokes=len(strokes),
            edited_fraction=round(edited, 4),
            method="ai" if use_ai else "classic",
            device=model_device,
            model_sha256=asset.sha256 if use_ai else None,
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
                method="ai" if use_ai else "classic",
                model_id=asset.model_id if use_ai else None,
                model_sha256=asset.sha256 if use_ai else None,
                device=model_device,
            )
        }
