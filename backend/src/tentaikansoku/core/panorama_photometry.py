"""共同天区的稳健加性RGB背景匹配，不修改源片局部对比度。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import lsmr

from tentaikansoku.core.errors import InvalidInputError

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class BackgroundOverlap:
    """两个源帧在共同天球位置的RGB差，``target - source``，(N,3) float32。"""

    source: int
    target: int
    differences: F32


@dataclass(frozen=True)
class BackgroundFit:
    """每帧加性RGB修正，``(frames,3)`` float32；未接受 / 无连接处为0。"""

    offsets: F32
    connected: tuple[int, ...]
    accepted: bool
    validation_before: float
    validation_after: float
    samples: int
    limited_frames: int = 0


def fit_background_offsets(
    frames: int,
    overlaps: Sequence[BackgroundOverlap],
    *,
    anchor: int,
    check: Callable[[], None],
    max_correction: float = 0.05,
    lower_bounds: F32 | None = None,
) -> BackgroundFit:
    """从重叠图拟合各源片的常量RGB背景，固定锚点为0。

    不以星图全幅统计匹配颜色，避免把不同天区的银河差异当作背景。
    每条边交错留出1/5采样，训练用稳健中值和稀疏图优化。
    留出改善不足、修正过大或无锚点连接时保持原值。

    Args:
        frames: 来源数量。
        overlaps: 共同天空位置的目标减来源RGB差，分别为(N, 3) float32。
        anchor: 不改变背景的来源索引。
        check: 调用方的取消检查。
        max_correction: 每通道绝对修正上限，使用线性满量程单位。
        lower_bounds: 可选(frames, 3) float32非正下限，约束暗部负修正。

    Returns:
        含(frames, 3) float32偏移、连通来源与留出诊断的拟合结果。
    """
    if frames < 1 or not 0 <= anchor < frames or max_correction <= 0:
        raise InvalidInputError("背景匹配的帧数、锚点或修正上限不合法")
    offsets = np.zeros((frames, 3), np.float32)
    usable: list[BackgroundOverlap] = []
    medians, scatters, held_out = [], [], []
    for edge in overlaps:
        check()
        if not 0 <= edge.source < frames or not 0 <= edge.target < frames:
            raise InvalidInputError("背景重叠图包含未知源片")
        data = np.asarray(edge.differences, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] != 3:
            raise InvalidInputError("RGB背景差需要(N,3)数组")
        data = data[np.isfinite(data).all(axis=1)]
        if len(data) < 25 or edge.source == edge.target:
            continue
        validation = np.arange(len(data)) % 5 == 0
        train = data[~validation]
        median = np.median(train, axis=0)
        scatter = np.maximum(np.median(np.abs(train - median), axis=0) * 1.4826, 1e-5)
        keep = np.all(np.abs(train - median) <= 4 * scatter, axis=1)
        if int(keep.sum()) < 16:
            continue
        usable.append(edge)
        medians.append(np.median(train[keep], axis=0))
        scatters.append(float(np.mean(scatter)))
        held_out.append(data[validation])
    adjacency: dict[int, set[int]] = {}
    for edge in usable:
        adjacency.setdefault(edge.source, set()).add(edge.target)
        adjacency.setdefault(edge.target, set()).add(edge.source)
    connected, pending = {anchor}, [anchor]
    while pending:
        for i in adjacency.get(pending.pop(), set()) - connected:
            connected.add(i)
            pending.append(i)
    active = [
        i for i, edge in enumerate(usable) if edge.source in connected and edge.target in connected
    ]
    if not active:
        return BackgroundFit(offsets, (anchor,), False, 0, 0, 0)
    nodes = sorted(connected - {anchor})
    columns = {node: i for i, node in enumerate(nodes)}
    rows, cols, values = [], [], []
    for row, k in enumerate(active):
        edge = usable[k]
        for node, sign in ((edge.source, 1.0), (edge.target, -1.0)):
            if node != anchor:
                rows.append(row)
                cols.append(columns[node])
                values.append(sign)
    matrix = coo_matrix((values, (rows, cols)), shape=(len(active), len(nodes))).tocsr()
    target = np.asarray(medians, dtype=np.float64)[active]
    scatter_array = np.asarray(scatters, dtype=np.float64)[active]
    weights = np.clip(np.median(scatter_array) / scatter_array, 0.1, 10)
    solution = np.zeros((len(nodes), 3), np.float64)
    for _ in range(4):
        check()
        weighted = diags(weights) @ matrix
        regularized = vstack([weighted, diags(np.full(len(nodes), 1e-4))]).tocsr()
        for channel in range(3):
            solution[:, channel] = lsmr(
                regularized,
                np.r_[target[:, channel] * weights, np.zeros(len(nodes))],
                atol=1e-9,
                btol=1e-9,
                maxiter=min(2000, max(100, len(nodes) * 2)),
            )[0]
        residual = np.linalg.norm(matrix @ solution - target, axis=1)
        limit = np.maximum(scatter_array * 3, 2e-5)
        weights *= np.minimum(1, limit / np.maximum(residual, 1e-10))
    offsets[nodes] = solution.astype(np.float32)
    limited = 0
    if lower_bounds is not None:
        if (
            lower_bounds.shape != offsets.shape
            or not np.isfinite(lower_bounds).all()
            or (lower_bounds > 0).any()
        ):
            raise InvalidInputError("暗部保护下限需要每帧非正RGB值")
        limited = int(np.any(offsets < lower_bounds, axis=1).sum())
        offsets = np.maximum(offsets, lower_bounds)
    before, after = [], []
    for k in active:
        edge = usable[k]
        data = held_out[k]
        before.extend(np.mean(np.abs(data), axis=1).tolist())
        after.extend(
            np.mean(np.abs(data + offsets[edge.target] - offsets[edge.source]), axis=1).tolist()
        )
    baseline, corrected = float(np.median(before)), float(np.median(after))
    accepted = (
        corrected <= baseline * 0.95
        and baseline - corrected >= 2e-5
        and bool(np.isfinite(offsets).all())
        and float(np.abs(offsets).max()) <= max_correction
    )
    if not accepted:
        offsets.fill(0)
    return BackgroundFit(
        offsets,
        tuple(sorted(connected)),
        accepted,
        baseline,
        corrected,
        sum(len(usable[k].differences) for k in active),
        limited,
    )
