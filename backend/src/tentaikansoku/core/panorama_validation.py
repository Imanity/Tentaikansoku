"""相同留出点上的RGB / 色差比较；避免平均亮度掩盖颜色退化。"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.panorama_background import F32


@dataclass(frozen=True)
class BackgroundErrors:
    """逐通道(3,)和逐配对(n,) float32误差，以及全局背景 / 色差统计。"""

    median: float
    p95: float
    channel_median: F32
    channel_p95: F32
    chroma_median: float
    chroma_p95: float
    pairs: F32


def background_errors(residuals: Sequence[F32]) -> BackgroundErrors:
    """共同留出点的逐对(n,3) float32有符号RGB残差→背景 / 色差指标。

    色差为R-G、B-G的绝对残差均值，使用线性光差，避免暗部色比不稳定。

    Args:
        residuals: 各重叠对的(n,3) float32有符号RGB残差，必须有限且非空。

    Returns:
        全局、逐通道与逐配对统计；所有指标在共同输出曝光之前计算。
    """
    if not residuals or any(
        r.ndim != 2 or r.shape[1] != 3 or not len(r) or not np.isfinite(r).all() for r in residuals
    ):
        raise InvalidInputError("背景验证需要非空、有限的RGB残差")
    values = np.concatenate(residuals)
    absolute = np.abs(values)
    rgb = absolute.mean(axis=1)
    chroma = np.abs(values[:, [0, 2]] - values[:, 1:2]).mean(axis=1)
    return BackgroundErrors(
        float(np.median(rgb)),
        float(np.quantile(rgb, 0.95)),
        np.median(absolute, axis=0).astype(np.float32),
        np.quantile(absolute, 0.95, axis=0).astype(np.float32),
        float(np.median(chroma)),
        float(np.quantile(chroma, 0.95)),
        np.array([np.median(np.abs(r).mean(axis=1)) for r in residuals], np.float32),
    )


def background_rejection(
    candidate: BackgroundErrors, references: Sequence[BackgroundErrors]
) -> str | None:
    """候选须比每个参考改善10%，逐通道 / 色差与尾部不得明显退化。

    所有指标必须来自相同留出点；每对容差沿用15%+5e-5，颜色容差5%+2e-5。

    Args:
        candidate: 候选模型在独立留出上的误差统计。
        references: 相同留出点上的原始、旧常量及可行同条件常量统计。

    Returns:
        拒绝原因；全部改善与不退化门槛通过时为None。
    """
    if not references or any(r.pairs.shape != candidate.pairs.shape for r in references):
        raise InvalidInputError("背景候选与参考的配对数量不一致")
    for reference in references:
        if (
            candidate.median >= reference.median * 0.9
            or reference.median - candidate.median < 2e-5
            or candidate.p95 > reference.p95 * 1.05 + 2e-5
            or np.any(candidate.pairs > reference.pairs * 1.15 + 5e-5)
        ):
            return "validation_failed"
        if (
            np.any(candidate.channel_median > reference.channel_median * 1.05 + 2e-5)
            or np.any(candidate.channel_p95 > reference.channel_p95 * 1.05 + 2e-5)
            or candidate.chroma_median > reference.chroma_median * 1.05 + 2e-5
            or candidate.chroma_p95 > reference.chroma_p95 * 1.05 + 2e-5
        ):
            return "color_validation_failed"
    return None
