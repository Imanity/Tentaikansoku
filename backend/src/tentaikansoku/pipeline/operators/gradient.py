"""gradient_remove：去除天空背景梯度（光污染、天光、残余暗角；algorithms.md §9.1）。

在合成结果上进行，只改天空（按天空蒙版加权），地景不动。放在合成之后而不是天空堆栈之后：
合成时地平线附近覆盖不足的天空用基准帧原始数据补齐，只校正天空堆栈会在那里留下接缝。

低分辨率上取样、拟合背景模型，再按行条带上采样到全分辨率并校正，内存与画面大小无关。
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Mapping
from typing import ClassVar, Literal

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.background import (
    BackgroundModel,
    BackgroundSamples,
    apply_background_correction,
    block_mean,
    boundary_colors,
    boundary_sky_weight,
    exclusion_mask,
    fit_background,
    grid_samples,
    normalized_grid,
    see_through_scale,
)
from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.segment import mask_rows
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.background import GradientExclusionsInput
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input, get_optional_input
from tentaikansoku.pipeline.operators.stack import downscale
from tentaikansoku.pipeline.segmentation import SkyMask

_STRIP_ROWS = 256
_WORK_LONG_EDGE = 1024  # 取样与拟合用的低分辨率长边
_PREVIEW_LONG_EDGE = 2048
_SKY_SAMPLE = 0.9  # 蒙版不低于此值的像素才取样
_OPAQUE = 0.99  # 合成透明度不低于此值才算有完整数据
_EXCLUDE_TINT = (255, 170, 0)  # 与前端排除笔刷同色
_EPS = 1e-6

GradientMethod = Literal["polynomial", "rbf", "off"]
GradientMode = Literal["subtract", "divide"]


class GradientParams(BaseModel):
    method: GradientMethod = Field(
        "polynomial",
        title="背景模型",
        description="polynomial：低阶多项式，稳健，适合光污染造成的大尺度梯度；"
        "rbf：薄板样条，能跟随地平线附近局部的光害穹顶，但更容易把大片银河当成背景；"
        "off：不处理。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "select"}},
    )
    order: int = Field(
        2,
        ge=1,
        le=4,
        title="多项式阶数",
        description="越高越能贴合复杂的梯度，也越容易“吃掉”银河。广角画面建议 2–3。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "slider", "step": 1}},
    )
    neutralize: bool = Field(
        True,
        title="背景中性化",
        description="把校正后的天空背景调成中性灰（去掉光污染的偏色）；关闭时保留原背景颜色。",
        json_schema_extra={"x-ui": {"basic": True}},
    )
    mode: GradientMode = Field(
        "subtract",
        title="校正方式",
        description="subtract：减去背景（光污染、天光是叠加上去的）；"
        "divide：除以背景（残余暗角是乘性的）。",
    )
    edge_protection: bool = Field(
        True,
        title="边界色彩保护",
        description="参考邻近天空和地景的颜色，估计软边界的天空成分，减少亮边并保护暗山沿；"
        "减背景时还按透光系数处理地景附近的天空：镂空树冠里被细枝遮暗的天空只扣除可见部分，"
        "不再压成黑块。关闭后直接按蒙版校正，适合精确的透明度蒙版。",
    )
    grid: int = Field(
        32,
        ge=12,
        le=64,
        title="取样网格",
        description="长边方向的取样格数。格越多越能看到局部变化，但单格受星点、银河影响也越大。",
    )
    clip_sigma: float = Field(
        2.0,
        ge=1.0,
        le=5.0,
        title="亮结构剔除阈值（σ）",
        description="高于背景模型多少倍噪声的格视为银河、星团等亮结构，不参与拟合。越小剔除越多。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 0.25}},
    )
    horizon_band: float = Field(
        0.0,
        ge=0.0,
        le=0.1,
        title="地平线以下的过渡带",
        description="默认 0，只校正天空，保留山沿与地景亮度。仅确认远山被雾气或光害照亮时手动增大："
        "在蒙版以下这段距离（占画面高度的比例）内按距离递减地减去背景；过大会压暗山沿。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 0.005}},
    )
    smoothness: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        title="RBF 平滑度",
        description="仅 rbf：越大模型越平滑；太小会跟随银河等结构。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 0.05}},
    )


class GradientRemoveOperator(Operator[GradientParams]):
    id: ClassVar[str] = "gradient_remove"
    version: ClassVar[int] = 6  # v5 透光系数；v6 按合成透明度：透明处不取样、校正按透明度缩放
    title: ClassVar[str] = "去除背景梯度"
    description: ClassVar[str] = (
        "在天空区域网格取样，剔除银河等亮结构后拟合低频背景（光污染、天光、残余暗角），"
        "从天空中减去；地景不受影响。预览中可查看背景模型与取样格。"
    )
    params_model = GradientParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "image": ImageLayer,
        "mask": SkyMask,
        "exclusions": GradientExclusionsInput,
        "alpha": ImageLayer,
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset({"exclusions", "alpha"})
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: GradientParams
    ) -> Mapping[str, Artifact]:
        layer = get_input(inputs, "image", ImageLayer)
        mask_art = get_input(inputs, "mask", SkyMask)
        result = ImageLayer(
            file="result.npy", width=layer.width, height=layer.height, channels=layer.channels
        )
        out_path = ctx.workdir / "result.npy"
        if params.method == "off" or layer.channels != 3:
            shutil.copyfile(layer.path(layer.file), out_path)
            ctx.log.info("不去除背景梯度")
            return {"image": result}

        image = np.load(layer.path(layer.file), mmap_mode="r")
        height, width = image.shape[:2]
        factor = max(1, math.ceil(max(height, width) / _WORK_LONG_EDGE))
        small = block_mean(image, factor)
        mask = mask_art.load() if mask_art.has_ground else np.ones((2, 2), np.float32)
        small_mask = np.asarray(
            cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA),
            dtype=np.float32,
        )
        sky = small_mask >= _SKY_SAMPLE
        opacity = _opacity(get_optional_input(inputs, "alpha", ImageLayer), height, width)
        if opacity is not None:
            # 全景中无数据 / 渐隐的天空是预乘过的暗值，不能当背景取样
            sky &= block_mean(opacity, factor) >= _OPAQUE
        excluded = self._exclusions(ctx, inputs, small.shape[1], small.shape[0])
        try:
            samples = grid_samples(small, sky, cells=params.grid, exclude=excluded)
            model = fit_background(
                samples,
                method=params.method,
                order=params.order,
                smoothness=params.smoothness,
                clip_sigma=params.clip_sigma,
            )
        except InvalidInputError as e:
            ctx.log.warning("天空样本不足，不去除背景梯度", reason=str(e))
            shutil.copyfile(layer.path(layer.file), out_path)
            return {"image": result}

        xs, ys = normalized_grid(*small.shape[:2])
        background = model.evaluate(xs, ys).astype(np.float32)  # (h, w, 3)
        levels = np.median(background[sky], axis=0) if sky.any() else background.mean(axis=(0, 1))
        target = np.full(3, levels.mean()) if params.neutralize else levels
        target = target.astype(np.float32)
        lum = background.mean(axis=2)[sky] if sky.any() else background.mean(axis=2).ravel()
        amplitude = float((lum.max() - lum.min()) / max(float(target.mean()), _EPS))
        ctx.log.info(
            "背景模型",
            method=model.method,
            order=model.order,
            samples=int(samples.values.shape[0]),
            rejected=int((~model.used).sum()),
            amplitude=round(amplitude, 3),
        )

        out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=image.shape)
        channels = [np.ascontiguousarray(background[..., c]) for c in range(3)]
        references = (
            boundary_colors(small, small_mask)
            if mask_art.has_ground and params.edge_protection
            else None
        )
        ground_channels = (
            [np.ascontiguousarray(references.ground[..., c]) for c in range(3)]
            if references is not None
            else []
        )
        sky_channels = (
            [np.ascontiguousarray(references.sky[..., c]) for c in range(3)]
            if references is not None
            else []
        )
        see_through = (
            see_through_scale(small, small_mask, background, target)
            if references is not None and params.mode == "subtract"
            else None
        )
        darken = (
            horizon_band(mask, params.horizon_band)
            if mask_art.has_ground and params.horizon_band > 0
            else None
        )
        boundary_pixels = 0
        refined_pixels = 0
        capped_pixels = 0
        for y0 in range(0, height, _STRIP_ROWS):
            ctx.check_cancelled()
            y1 = min(height, y0 + _STRIP_ROWS)
            strip = np.asarray(image[y0:y1], dtype=np.float32)
            bg = np.stack([mask_rows(ch, width, height, y0, y1) for ch in channels], axis=2)
            if params.mode == "subtract":
                change = target - bg  # 负值：减去光污染；正值：提亮比目标暗的天空
                if opacity is not None:  # 结果按透明度预乘：校正量同样预乘，透明处保持为 0
                    change = change * np.clip(opacity[y0:y1], 0.0, 1.0)[..., None]
            else:
                change = strip * (target / np.maximum(bg, _EPS) - 1.0)
            if not mask_art.has_ground:
                out[y0:y1] = strip + change
            else:
                m = mask_rows(mask, width, height, y0, y1)
                effective = m
                boundary_pixels += int(((m > 0) & (m < 1)).sum())
                if references is not None and ((m > 0) & (m < 1)).any():
                    fg = np.stack(
                        [mask_rows(ch, width, height, y0, y1) for ch in ground_channels], axis=2
                    )
                    local_sky = np.stack(
                        [mask_rows(ch, width, height, y0, y1) for ch in sky_channels], axis=2
                    )
                    support = mask_rows(references.support, width, height, y0, y1)
                    effective = boundary_sky_weight(strip, m, local_sky, fg, support, change)
                    refined_pixels += int((np.abs(effective - m) > 1e-6).sum())
                if see_through is not None:
                    before = effective
                    effective = before * mask_rows(see_through, width, height, y0, y1)
                    capped_pixels += int((effective < before - 1e-3).sum())
                # 延伸只来自用户设置的额外地景带，不能把减少的天空权重又当作地景扣掉。
                w = (
                    effective + np.maximum(mask_rows(darken, width, height, y0, y1) - m, 0.0)
                    if darken is not None
                    else None
                )
                out[y0:y1] = apply_background_correction(strip, change, effective, w)
            ctx.progress(y1, height, "校正背景")
        out.flush()

        ctx.metric("samples_used", int(model.used.sum()))
        ctx.metric("samples_rejected", int((~model.used).sum()))
        ctx.metric("gradient_amplitude", amplitude)
        ctx.metric("boundary_pixels", boundary_pixels)
        ctx.metric("boundary_refined_pixels", refined_pixels)
        ctx.metric("see_through_capped_pixels", capped_pixels)
        ctx.preview("result", auto_stretch(downscale(np.asarray(out), _PREVIEW_LONG_EDGE)))
        ctx.preview("background", _background_view(background, sky))
        ctx.preview("samples", _samples_view(small, samples, model, excluded))
        return {"image": result}

    @staticmethod
    def _exclusions(
        ctx: OpContext, inputs: Mapping[str, Artifact], width: int, height: int
    ) -> npt.NDArray[np.bool_] | None:
        art = get_optional_input(inputs, "exclusions", GradientExclusionsInput)
        if art is None or not art.strokes:
            return None
        excluded = exclusion_mask(art.to_core(), width, height)
        ctx.log.info(
            "排除区域不参与取样",
            strokes=len(art.strokes),
            fraction=round(float(excluded.mean()), 3),
        )
        return excluded if excluded.any() else None


def _opacity(layer: ImageLayer | None, height: int, width: int) -> npt.NDArray[np.float32] | None:
    """合成的透明度（内存映射，``(H, W)``）；没有输入、尺寸不符或全不透明时为 None。"""
    if layer is None or (layer.height, layer.width) != (height, width):
        return None
    alpha: npt.NDArray[np.float32] = np.load(layer.path(layer.file), mmap_mode="r")
    if alpha.ndim != 2 or float(np.min(alpha)) >= _OPAQUE:
        return None
    return alpha


def horizon_band(mask: npt.NDArray[np.float32], band: float) -> npt.NDArray[np.float32]:
    """变暗校正的权重（蒙版分辨率）：天空为蒙版值；地平线以下按到天空的距离平滑递减到 0。

    地平线附近天空与地景的分界常落在雾气、光害照亮的远山上，那里与上方天空一样带着光害；
    只按蒙版校正，过渡带会留下一条亮边。
    """
    if band <= 0:
        return mask
    sky = (mask >= 0.5).astype(np.uint8)
    distance = cv2.distanceTransform(1 - sky, cv2.DIST_L2, 5)
    ramp = np.clip(1.0 - distance / max(1.0, band * mask.shape[0]), 0.0, 1.0)
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)  # smoothstep：两端平滑
    weight: npt.NDArray[np.float32] = np.maximum(mask, ramp).astype(np.float32)
    return weight


def _background_view(
    background: npt.NDArray[np.float32], sky: npt.NDArray[np.bool_]
) -> npt.NDArray[np.uint8]:
    """背景模型：按天空内的最小 / 最大值拉伸，保留颜色（偏橙即光污染）。"""
    region = background[sky] if sky.any() else background.reshape(-1, 3)
    lo, hi = float(region.min()), float(region.max())
    view = (background - lo) / max(hi - lo, _EPS)
    return np.asarray(np.clip(view * 255.0 + 0.5, 0, 255), dtype=np.uint8)


def _samples_view(
    small: npt.NDArray[np.float32],
    samples: BackgroundSamples,
    model: BackgroundModel,
    excluded: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.uint8]:
    """取样格：绿 = 参与拟合，红 = 视为亮结构剔除；用户排除的区域蒙上一层橙色。"""
    view = np.ascontiguousarray(auto_stretch(small))
    if excluded is not None:
        tint = np.array(_EXCLUDE_TINT, np.float32)
        blended = view[excluded].astype(np.float32) * 0.6 + tint * 0.4
        view[excluded] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
    _, _, ch, cw = samples.cell
    for r, c, used in zip(samples.rows, samples.cols, model.used, strict=True):
        color = (60, 200, 90) if used else (230, 60, 60)
        cv2.rectangle(
            view,
            (int(c * cw), int(r * ch)),
            (int((c + 1) * cw) - 1, int((r + 1) * ch) - 1),
            color,
            1,
        )
    return view
