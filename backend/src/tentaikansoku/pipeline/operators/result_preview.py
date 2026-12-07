"""按真实像素尺度生成小范围草稿对比，统计缓存不随显隐、增益或缩星强度改变。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import ClassVar

import numpy as np
from pydantic import BaseModel, Field

from tentaikansoku.core.display import stretch_params
from tentaikansoku.core.halpha import apply_enhancement
from tentaikansoku.core.segment import mask_rows
from tentaikansoku.core.star_reduce import StarDomain, halo, reduce_stars
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input, get_optional_input
from tentaikansoku.pipeline.operators.star_reduce import StarReduceOperator, StarReduceParams
from tentaikansoku.pipeline.result_preview import (
    PreviewHalphaInput,
    PreviewImageInput,
    PreviewMaskInput,
    PreviewMeteorsInput,
    PreviewRegion,
    PreviewStarStats,
    ResultDraftInput,
)


class PreviewStatsParams(BaseModel):
    max_star_size: int = Field(
        0, ge=0, le=64, title="最大星点直径", description="全图像素；0 按原图宽度推算。"
    )
    threshold: float = Field(
        3.0, ge=1.5, le=8, title="星点阈值", description="与最终缩星使用相同噪声阈值。"
    )
    domain: StarDomain = Field("asinh", title="缩星域", description="与最终缩星使用相同处理域。")


class ResultStatsOperator(Operator[PreviewStatsParams]):
    id: ClassVar[str] = "result_stats"
    version: ClassVar[int] = 1
    title: ClassVar[str] = "准备局部预览"
    description: ClassVar[str] = "复用全图取样尺度估计缩星统计，供多次局部草稿预览共用。"
    params_model = PreviewStatsParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "image": PreviewImageInput,
        "mask": PreviewMaskInput,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"stats": PreviewStarStats}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: PreviewStatsParams
    ) -> Mapping[str, Artifact]:
        layer = get_input(inputs, "image", PreviewImageInput).resolve()
        mask_art = get_input(inputs, "mask", PreviewMaskInput).resolve()
        image = np.load(layer.path(layer.file), mmap_mode="r")
        try:
            size = params.max_star_size or max(5, round(layer.width / 500))
            ctx.progress(0, 1, "准备缩星统计")
            beta, threshold = StarReduceOperator._statistics(
                image,
                mask_art.load() if mask_art.has_ground else None,
                size,
                StarReduceParams(**params.model_dump()),
                check_cancelled=ctx.check_cancelled,
            )
            ctx.check_cancelled()
            return {
                "stats": PreviewStarStats(
                    beta=beta, threshold=threshold if math.isfinite(threshold) else None, size=size
                )
            }
        finally:
            image._mmap.close()


class ResultPreviewParams(BaseModel):
    stars: StarReduceParams = Field(
        default_factory=StarReduceParams,
        title="缩星参数",
        description="采用原图尺度、同一统计与算法，仅渲染局部。",
    )
    gain: float = Field(1.0, ge=0, le=3, title="整体流星亮度", description="与单颗草稿亮度相乘。")


class ResultPreviewOperator(Operator[ResultPreviewParams]):
    id: ClassVar[str] = "result_preview"
    version: ClassVar[int] = 2
    title: ClassVar[str] = "局部草稿预览"
    description: ClassVar[str] = (
        "在所选流星中心或天空中心生成至多 768×512 的真实像素局部对比；不导出或保存正式参数。"
    )
    params_model = ResultPreviewParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "image": PreviewImageInput,
        "mask": PreviewMaskInput,
        "before": PreviewImageInput,
        "meteors": PreviewMeteorsInput,
        "draft": ResultDraftInput,
        "stats": PreviewStarStats,
        "halpha": PreviewHalphaInput,
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset({"halpha"})
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "image": ImageLayer,
        "before": ImageLayer,
        "region": PreviewRegion,
    }

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: ResultPreviewParams
    ) -> Mapping[str, Artifact]:
        base = get_input(inputs, "image", PreviewImageInput).resolve()
        saved = get_input(inputs, "before", PreviewImageInput).resolve()
        mask_art = get_input(inputs, "mask", PreviewMaskInput).resolve()
        meteors = get_input(inputs, "meteors", PreviewMeteorsInput).resolve()
        draft = get_input(inputs, "draft", ResultDraftInput)
        stats = get_input(inputs, "stats", PreviewStarStats)
        mask = mask_art.load() if mask_art.has_ground else None
        width, height = base.width, base.height
        cw, ch = min(768, width), min(512, height)
        selected = next((p for p in meteors.patches if p.candidate == draft.candidate), None)
        cx, cy = (
            (selected.x + selected.width / 2, selected.y + selected.height / 2)
            if selected
            else (width / 2, height / 3)
        )
        x, y = (
            min(max(0, round(cx - cw / 2)), width - cw),
            min(max(0, round(cy - ch / 2)), height - ch),
        )
        pad = halo(stats.size, params.stars.iterations, 1.0)
        xa, xb, ya, yb = (
            max(0, x - pad),
            min(width, x + cw + pad),
            max(0, y - pad),
            min(height, y + ch + pad),
        )
        image = np.load(base.path(base.file), mmap_mode="r")
        previous = np.load(saved.path(saved.file), mmap_mode="r")
        try:
            ctx.check_cancelled()
            strip = np.asarray(image[ya:yb, xa:xb], dtype=np.float32)
            core = (slice(y - ya, y - ya + ch), slice(x - xa, x - xa + cw))
            original = strip[core]
            if params.stars.strength > 0:
                reduced, _ = reduce_stars(
                    strip,
                    strength=params.stars.strength,
                    iterations=params.stars.iterations,
                    max_size=stats.size,
                    domain=params.stars.domain,
                    beta=stats.beta,
                    sigma=stats.threshold if stats.threshold is not None else float("inf"),
                    feather=1.0,
                )
                weight = (
                    mask_rows(mask, width, height, y, y + ch)[:, x : x + cw]
                    if mask is not None
                    else np.ones((ch, cw), np.float32)
                )
                after = original + weight[..., None] * (reduced[core] - original)
            else:
                after = original.copy()
            halpha = get_optional_input(inputs, "halpha", PreviewHalphaInput)
            if halpha is not None:
                layer = halpha.resolve()
                enhancement = np.load(layer.path(layer.file), mmap_mode="r")
                try:
                    after = apply_enhancement(
                        after, enhancement[y : y + ch, x : x + cw], halpha.strength
                    )
                finally:
                    enhancement._mmap.close()
            ctx.progress(1, 2, "缩星局部预览")
            for patch in meteors.patches:
                ctx.check_cancelled()
                edit = draft.edits.get(patch.candidate)
                if edit is not None and not edit.enabled:
                    continue
                gain = params.gain * patch.gain * (edit.gain if edit is not None else 1.0)
                a, b, c, d = (
                    max(x, patch.x),
                    min(x + cw, patch.x + patch.width),
                    max(y, patch.y),
                    min(y + ch, patch.y + patch.height),
                )
                if gain == 0 or a >= b or c >= d:
                    continue
                data = np.load(meteors.path(patch.file), mmap_mode="r")
                try:
                    after[c - y : d - y, a - x : b - x] += (
                        np.float32(gain)
                        * data[c - patch.y : d - patch.y, a - patch.x : b - patch.x]
                    )
                finally:
                    data._mmap.close()
            before = np.asarray(previous[y : y + ch, x : x + cw], dtype=np.float32).copy()
            step = max(1, math.ceil(max(width, height) / 1024))
            display = stretch_params(np.asarray(previous[::step, ::step]), ignore_zero=True)
            np.save(ctx.workdir / "result.npy", after)
            np.save(ctx.workdir / "before.npy", before)
            ctx.preview("result", (display.apply(after) * 255 + 0.5).astype(np.uint8))
            ctx.preview("before", (display.apply(before) * 255 + 0.5).astype(np.uint8))
            ctx.metric("preview_pixels", cw * ch)
            ctx.progress(2, 2, "局部预览完成")
            return {
                "image": ImageLayer(file="result.npy", width=cw, height=ch, channels=3),
                "before": ImageLayer(file="before.npy", width=cw, height=ch, channels=3),
                "region": PreviewRegion(x=x, y=y, width=cw, height=ch),
            }
        finally:
            image._mmap.close()
            previous._mmap.close()
