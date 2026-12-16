"""相同留出点上的RGB / 色差比较；避免平均亮度掩盖颜色退化。"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.panorama_background import F32
from tentaikansoku.core.panorama_sampling import BackgroundSamplingReport


@dataclass(frozen=True)
class RegionalResiduals:
    """独立留出点的(n,2) int32格ID、(n,3) float32候选 / 各参考残差。"""

    source: int
    target: int
    blocks: npt.NDArray[np.int32] | None
    candidate: F32
    references: tuple[F32, ...]
    edge_tags: npt.NDArray[np.uint8] | None = None
    sampling: BackgroundSamplingReport | None = None


@dataclass(frozen=True)
class RegionalCell:
    """配对格统计；longitude / latitude为0.18rad格索引，非角度。"""

    source: int
    target: int
    longitude: int
    latitude: int
    samples: int
    supported: bool
    before: float | None
    after: float | None
    chroma_before: float | None
    chroma_after: float | None
    rgb_worse: bool
    chroma_worse: bool
    available: int = 0
    boundary_worse: bool = False


@dataclass(frozen=True)
class BoundaryCell:
    source: int
    target: int
    frame: int
    side: int
    observed: int
    available: int
    samples: int
    blocks: int
    supported: bool
    before: float | None
    after: float | None
    chroma_before: float | None
    chroma_after: float | None
    rgb_worse: bool
    chroma_worse: bool
    available_blocks: int | None = None
    support_reason: str | None = None


@dataclass(frozen=True)
class PairSamplingReport:
    source: int
    target: int
    report: BackgroundSamplingReport


@dataclass(frozen=True)
class RegionalBackgroundReport:
    """配对格支持与退化证据；计数不等同独立天空格数。"""

    cells: tuple[RegionalCell, ...] = ()
    supported: int = 0
    unsupported: int = 0
    worsened: int = 0
    reason: str | None = None
    boundaries: tuple[BoundaryCell, ...] = ()
    boundary_supported: int = 0
    boundary_unsupported: int = 0
    boundary_worsened: int = 0
    sampling: tuple[PairSamplingReport, ...] = ()
    boundary_candidate_limited: int = 0
    boundary_sampling_limited: int = 0


def _errors(
    candidate: F32, references: tuple[F32, ...], supported: bool
) -> tuple[float | None, float | None, float | None, float | None, bool, bool]:
    if not len(candidate):
        return None, None, None, None, False, False
    rgb = np.abs(candidate).mean(axis=1)
    chroma = np.abs(candidate[:, [0, 2]] - candidate[:, 1:2]).mean(axis=1)
    before, colors = [], []
    rgb_worse = chroma_worse = False
    for reference in references:
        original = np.abs(reference).mean(axis=1)
        color = np.abs(reference[:, [0, 2]] - reference[:, 1:2]).mean(axis=1)
        before.append(float(np.median(original)))
        colors.append(float(np.median(color)))
        rgb_worse |= supported and bool(
            np.median(rgb) > np.median(original) * 1.25 + 5e-5
            and np.mean(rgb > original + 5e-5) >= 0.75
        )
        chroma_worse |= supported and bool(
            np.median(chroma) > np.median(color) * 1.25 + 5e-5
            and np.mean(chroma > color + 5e-5) >= 0.75
        )
    return (
        min(before),
        float(np.median(rgb)),
        min(colors),
        float(np.median(chroma)),
        rgb_worse,
        chroma_worse,
    )


def regional_background_check(
    samples: Sequence[RegionalResiduals],
    *,
    check: Callable[[], None] = lambda: None,
) -> RegionalBackgroundReport:
    """验证每个来源对的天球宏块，防止小范围系统性退化被整体指标掩盖。

    Args:
        samples: 各对独立留出点的(n,2) int32宏块ID、(n,3) float32候选与参考残差。
        check: 长序列区域循环的取消检查。

    Returns:
        宏块统计；至少6点、误差增加25%+5e-5且至少75%点增加>5e-5才判退化。
        至少3个有支持的配对宏块、每个来源至少参与一个；不足时明确拒绝。
        这些是保守的一致性门槛，不是独立像素噪声下的显著性概率。
    """
    if not samples or any(item.blocks is None for item in samples):
        return RegionalBackgroundReport(reason="regional_support_missing")
    cells: list[RegionalCell] = []
    boundaries: list[BoundaryCell] = []
    sampling: list[PairSamplingReport] = []
    frames: set[int] = set()
    covered: set[int] = set()
    boundary_blocks: set[tuple[int, int, int, int]] = set()
    for item in samples:
        check()
        blocks, data, references = item.blocks, item.candidate, item.references
        assert blocks is not None
        if (
            data.ndim != 2
            or data.shape[1] != 3
            or blocks.shape != (len(data), 2)
            or blocks.dtype.kind not in "iu"
            or not np.isfinite(data).all()
            or not references
            or any(r.shape != data.shape or not np.isfinite(r).all() for r in references)
            or (
                item.edge_tags is not None
                and (
                    item.edge_tags.shape != (len(data), 2) or item.edge_tags.dtype.kind not in "iu"
                )
            )
        ):
            raise InvalidInputError("区域背景验证的宏块 / RGB残差不合法")
        frames.update((item.source, item.target))
        inventory = {
            (int(k[0]), int(k[1])): int(np.count_nonzero(np.all(blocks == k, axis=1)))
            for k in np.unique(blocks, axis=0)
        }
        if item.sampling is not None:
            sampling.append(PairSamplingReport(item.source, item.target, item.sampling))
            for cell in item.sampling.cells:
                if cell.validation:
                    inventory[(cell.longitude, cell.latitude)] = cell.available
        for key, available in sorted(inventory.items()):
            check()
            keep = np.all(blocks == key, axis=1)
            count = int(keep.sum())
            supported = count >= 6
            errors = _errors(data[keep], tuple(r[keep] for r in references), supported)
            if supported:
                covered.update((item.source, item.target))
            cells.append(
                RegionalCell(
                    item.source, item.target, key[0], key[1], count, supported, *errors, available
                )
            )
        if item.edge_tags is None and item.sampling is None:
            continue
        inventory_edges = (
            {(e.role, e.side): e for e in item.sampling.boundaries} if item.sampling else {}
        )
        for role in (0, 1):
            for side in range(5):
                check()
                keep = (
                    ((item.edge_tags[:, role] & (1 << side)) != 0)
                    if item.edge_tags is not None
                    else np.zeros(len(data), bool)
                )
                meta = inventory_edges.get((role, side))
                count = int(keep.sum())
                observed = meta.observed if meta else count
                available = meta.available if meta else count
                number = len(np.unique(blocks[keep], axis=0))
                supported = count >= 6 and number >= 2
                available_blocks = meta.available_blocks if meta else number
                support_reason = (
                    None
                    if supported
                    else "no_overlap"
                    if observed == 0
                    else "no_holdout"
                    if available == 0
                    else "too_few_candidates"
                    if available < 6
                    else "candidate_support_unknown"
                    if available_blocks is None
                    else "single_block"
                    if available_blocks < 2
                    else "sampling_insufficient"
                )
                errors = _errors(data[keep], tuple(r[keep] for r in references), supported)
                boundaries.append(
                    BoundaryCell(
                        item.source,
                        item.target,
                        item.source if role == 0 else item.target,
                        side,
                        observed,
                        available,
                        count,
                        number,
                        supported,
                        *errors,
                        available_blocks,
                        support_reason,
                    )
                )
                if errors[-2] or errors[-1]:
                    marked = data[keep]
                    worse = np.zeros(count, bool)
                    for reference in references:
                        original = reference[keep]
                        if errors[-2]:
                            worse |= (
                                np.abs(marked).mean(axis=1) > np.abs(original).mean(axis=1) + 5e-5
                            )
                        if errors[-1]:
                            worse |= (
                                np.abs(marked[:, [0, 2]] - marked[:, 1:2]).mean(axis=1)
                                > np.abs(original[:, [0, 2]] - original[:, 1:2]).mean(axis=1) + 5e-5
                            )
                    boundary_blocks.update(
                        (item.source, item.target, int(k[0]), int(k[1]))
                        for k in blocks[keep][worse]
                    )
    cells = [
        replace(c, boundary_worse=(c.source, c.target, c.longitude, c.latitude) in boundary_blocks)
        for c in cells
    ]
    supported_count = sum(c.supported for c in cells)
    worsened = sum(c.rgb_worse or c.chroma_worse for c in cells)
    edge_supported = sum(c.supported for c in boundaries)
    edge_unsupported = sum(c.observed > 0 and not c.supported for c in boundaries)
    edge_worsened = sum(c.rgb_worse or c.chroma_worse for c in boundaries)
    reason = (
        "regional_support_insufficient"
        if supported_count < 3 or covered != frames
        else "regional_validation_failed"
        if worsened
        else "boundary_validation_failed"
        if edge_worsened
        else None
    )
    return RegionalBackgroundReport(
        tuple(cells),
        supported_count,
        len(cells) - supported_count,
        worsened,
        reason,
        tuple(boundaries),
        edge_supported,
        edge_unsupported,
        edge_worsened,
        tuple(sampling),
        sum(
            c.support_reason in ("no_holdout", "too_few_candidates", "single_block")
            for c in boundaries
        ),
        sum(c.support_reason == "sampling_insufficient" for c in boundaries),
    )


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
