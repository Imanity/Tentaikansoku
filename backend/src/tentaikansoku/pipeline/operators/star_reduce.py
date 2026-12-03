"""star_reduce：缩星（algorithms.md §9.2）。

在去除背景梯度后的结果上进行，只作用于天空（按天空蒙版加权），地景灯光不受影响；
流星在之后才贴回，也不受影响。按行条带处理（上下多读一段，避免条带边界的形态学误差）。
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Mapping
from typing import ClassVar

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.display import auto_stretch, stretch_params
from tentaikansoku.core.segment import mask_rows
from tentaikansoku.core.star_reduce import (
    StarDomain,
    halo,
    reduce_stars,
    tophat_of,
    tophat_threshold,
)
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.operators.stack import downscale
from tentaikansoku.pipeline.segmentation import SkyMask

_STRIP_ROWS = 512
_PREVIEW_LONG_EDGE = 2048
_STAT_STRIPS = 6  # 估计阈值与背景时抽取的条带数
_FEATHER = 1.0
_DETAIL = (400, 600)  # 前后对比裁切（高, 宽），全分辨率
_SKY = 0.9


class StarReduceParams(BaseModel):
    strength: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        title="缩星强度",
        description="0 为不缩星；越大星点越小越暗，银河、星云等大结构不受影响。0.3–0.6 较自然。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "slider", "step": 0.05}},
    )
    iterations: int = Field(
        1,
        ge=1,
        le=3,
        title="收缩次数",
        description="每次约把星点半径缩小 1 像素；高分辨率画面中的大星点可用 2。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "slider", "step": 1}},
    )
    max_star_size: int = Field(
        0,
        ge=0,
        le=64,
        title="最大星点直径（像素）",
        description="比它大的亮结构（银河、星云、亮星周围的大光晕）受保护、不被缩小。"
        "0 表示自动（约为画面宽度的 1/500）。",
    )
    threshold: float = Field(
        3.0,
        ge=1.5,
        le=8.0,
        title="星点检测阈值（σ）",
        description="越小检出的暗星越多。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 0.25}},
    )
    domain: StarDomain = Field(
        "asinh",
        title="处理域",
        description="asinh：先做可逆的 asinh 拉伸再检测与混合（暗星、亮星处理得更均匀）；"
        "linear：直接在线性数据上处理。两者差别不大（见 algorithms.md §9.2 的 S4 结论）。",
    )


class StarReduceOperator(Operator[StarReduceParams]):
    id: ClassVar[str] = "star_reduce"
    version: ClassVar[int] = 1
    title: ClassVar[str] = "缩星"
    description: ClassVar[str] = (
        "缩小天空中的星点，突出银河与星云；只作用于小尺度的亮结构与天空区域，地景与流星不受影响。"
        "预览中有 100% 裁切的前后对比。"
    )
    params_model = StarReduceParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer, "mask": SkyMask}
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: StarReduceParams
    ) -> Mapping[str, Artifact]:
        layer = get_input(inputs, "image", ImageLayer)
        mask_art = get_input(inputs, "mask", SkyMask)
        result = ImageLayer(
            file="result.npy", width=layer.width, height=layer.height, channels=layer.channels
        )
        out_path = ctx.workdir / "result.npy"
        if params.strength <= 0 or layer.channels != 3:
            shutil.copyfile(layer.path(layer.file), out_path)
            ctx.log.info("不缩星")
            return {"image": result}

        image = np.load(layer.path(layer.file), mmap_mode="r")
        height, width = image.shape[:2]
        size = params.max_star_size or max(5, round(width / 500))
        mask = mask_art.load() if mask_art.has_ground else None
        beta, threshold = self._statistics(image, mask, size, params)
        ctx.log.info(
            "开始缩星",
            strength=params.strength,
            iterations=params.iterations,
            max_star_size=size,
            domain=params.domain,
        )
        pad = halo(size, params.iterations, _FEATHER)
        out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=image.shape)
        star_pixels = 0.0
        sky_pixels = 0.0
        for y0 in range(0, height, _STRIP_ROWS):
            ctx.check_cancelled()
            y1 = min(height, y0 + _STRIP_ROWS)
            a0, a1 = max(0, y0 - pad), min(height, y1 + pad)
            strip = np.asarray(image[a0:a1], dtype=np.float32)
            reduced, stars = reduce_stars(
                strip,
                strength=params.strength,
                iterations=params.iterations,
                max_size=size,
                domain=params.domain,
                beta=beta,
                sigma=threshold,
                feather=_FEATHER,
            )
            core = slice(y0 - a0, y1 - a0)
            original = strip[core]
            m = (
                mask_rows(mask, width, height, y0, y1)
                if mask is not None
                else np.ones((y1 - y0, width), np.float32)
            )
            out[y0:y1] = original + m[..., None] * (reduced[core] - original)
            star_pixels += float((stars[core] * m).sum())
            sky_pixels += float(m.sum())
            ctx.progress(y1, height, "缩星")
        out.flush()

        fraction = star_pixels / max(sky_pixels, 1.0)
        ctx.metric("star_fraction", fraction)
        ctx.log.info("缩星完成", star_fraction=round(fraction, 4))
        ctx.preview("result", auto_stretch(downscale(np.asarray(out), _PREVIEW_LONG_EDGE)))
        detail = _detail(image, out, mask)
        if detail is not None:
            ctx.preview("detail", detail)
        return {"image": result}

    @staticmethod
    def _statistics(
        image: npt.NDArray[np.float32],
        mask: npt.NDArray[np.float32] | None,
        size: int,
        params: StarReduceParams,
        *,
        check_cancelled: Callable[[], None] | None = None,
    ) -> tuple[float, float]:
        """由若干条带估计天空背景（asinh 的软化系数）与星点阈值，保证各条带阈值一致。"""
        height, width = image.shape[:2]
        rows = min(_STRIP_ROWS, height)
        starts = np.linspace(0, height - rows, _STAT_STRIPS).astype(int)
        lums, skies = [], []
        for y0 in starts:
            if check_cancelled is not None:
                check_cancelled()
            strip = np.asarray(image[y0 : y0 + rows], dtype=np.float32).mean(axis=2)
            m = mask_rows(mask, width, height, y0, y0 + rows) if mask is not None else None
            lums.append(strip)
            skies.append(np.ones_like(strip, bool) if m is None else m >= _SKY)
        sky_values = np.concatenate([lum[s] for lum, s in zip(lums, skies, strict=True)])
        beta = max(float(np.median(sky_values)) if sky_values.size else 0.01, 1e-4)
        tophats = []
        for lum, sky in zip(lums, skies, strict=True):
            if check_cancelled is not None:
                check_cancelled()
            work = np.arcsinh(lum / np.float32(beta)) if params.domain == "asinh" else lum
            tophats.append(tophat_of(work.astype(np.float32), size)[sky])
        values = np.concatenate(tophats).astype(np.float32)
        threshold = tophat_threshold(values, params.threshold) if values.size else float("inf")
        return beta, threshold


def _detail(
    before: npt.NDArray[np.float32],
    after: npt.NDArray[np.float32],
    mask: npt.NDArray[np.float32] | None,
) -> npt.NDArray[np.uint8] | None:
    """天空中央 100% 裁切的前后对比（左：缩星前，右：缩星后），同一拉伸。"""
    height, width = before.shape[:2]
    ch, cw = min(_DETAIL[0], height), min(_DETAIL[1], width // 2)
    cy = height // 3
    if mask is not None:  # 取天空中部：蒙版第一列天空占比过半的行的中间
        rows = np.flatnonzero(mask.mean(axis=1) > 0.5)
        if rows.size:
            cy = int((rows[0] + rows[-1]) / 2 * height / mask.shape[0])
    y0 = int(np.clip(cy - ch // 2, 0, height - ch))
    x0 = (width - cw) // 2
    a = np.asarray(before[y0 : y0 + ch, x0 : x0 + cw], dtype=np.float32)
    b = np.asarray(after[y0 : y0 + ch, x0 : x0 + cw], dtype=np.float32)
    sp = stretch_params(a)
    left = (sp.apply(a) * 255 + 0.5).astype(np.uint8)
    right = (sp.apply(b) * 255 + 0.5).astype(np.uint8)
    gap = np.full((ch, 4, 3), 90, np.uint8)
    return np.concatenate([left, gap, right], axis=1)
