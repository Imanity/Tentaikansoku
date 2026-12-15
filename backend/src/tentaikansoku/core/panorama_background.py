"""只从共同天区差分估计每源低频背景，不拟合天空本身。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_matrix, csr_matrix, diags, vstack
from scipy.sparse.linalg import lsmr

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.panorama_sampling import BackgroundSamplingReport

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class SpatialOverlap:
    """共同位置的源 / 目标归一化坐标(N,2)、目标减源RGB差(N,3)与空间留出。"""

    source: int
    target: int
    source_xy: F32
    target_xy: F32
    differences: F32
    validation: npt.NDArray[np.bool_]
    blocks: npt.NDArray[np.int32] | None = None
    edge_tags: npt.NDArray[np.uint8] | None = None
    sampling: BackgroundSamplingReport | None = None


@dataclass(frozen=True)
class BackgroundSupport:
    """源片整个天空的保护网格：(N,2)归一化坐标与(N,3)非正修正下限。"""

    xy: F32
    lower: F32


@dataclass(frozen=True)
class SpatialBackgroundFit:
    """每源(6,3)二阶加性系数；拒绝时全0，由调用方回退常量。"""

    coefficients: F32
    accepted: bool
    before: float = 0
    after: float = 0
    baseline: float = 0
    limited_frames: int = 0
    samples: int = 0
    connected: tuple[int, ...] = ()
    worsened_pairs: int = 0


def background_basis(xy: F32) -> F32:
    """将归一化源坐标变为[1,x,y,x²,xy,y²]。

    Args:
        xy: (...,2) float32归一化相机坐标。

    Returns:
        (...,6) float32低阶基。
    """
    x, y = xy[..., 0], xy[..., 1]
    return np.stack((np.ones_like(x), x, y, x * x, x * y, y * y), axis=-1)


def evaluate_background(coefficients: F32, xy: F32, lower: F32 | None = None) -> F32:
    """计算低频加性背景，可选每通道负向下限。

    Args:
        coefficients: (6,3) float32多项式系数。
        xy: (...,2) float32归一化相机坐标。
        lower: 可选(3,) float32负向下限。

    Returns:
        (...,3) float32 RGB加性修正。
    """
    value = np.asarray(background_basis(xy) @ coefficients, dtype=np.float32)
    return np.maximum(value, lower) if lower is not None else value


def fit_spatial_background(
    frames: int,
    overlaps: Sequence[SpatialOverlap],
    support: Sequence[BackgroundSupport],
    *,
    anchor: int,
    baseline: F32,
    check: Callable[[], None],
    max_correction: float = 0.05,
    lower_bounds: F32 | None = None,
) -> SpatialBackgroundFit:
    """稳健联合拟合相对锚点的源片二维背景，空间留出不优于常量时拒绝。

    Args:
        frames: 源片数量。
        overlaps: 共同天球位置的采样，每项包含(N,2) float32坐标及(N,3)RGB差。
        support: 每源整个有效天空的坐标与局部负向下限，防止边缘无约束外推。
        anchor: 所有系数固定为0的内部锚点。
        baseline: 已验证常量模式的(frames,3) float32修正。
        check: 取消检查。
        max_correction: 整个源画幅内的线性RGB修正绝对上限。
        lower_bounds: 可选(frames,3) float32非正下限，与常量模式同源的全局暗部保护。

    Returns:
        (frames,6,3) float32系数及独立空间留出诊断；拒绝时系数全0。
    """
    zero = np.zeros((frames, 6, 3), np.float32)
    if lower_bounds is not None and (
        lower_bounds.shape != (frames, 3)
        or not np.isfinite(lower_bounds).all()
        or (lower_bounds > 0).any()
    ):
        raise InvalidInputError("二维背景的全局负向下限不合法")
    if (
        frames < 2
        or not 0 <= anchor < frames
        or baseline.shape != (frames, 3)
        or not np.isfinite(baseline).all()
        or len(support) != frames
        or max_correction <= 0
    ):
        raise InvalidInputError("二维背景输入的帧数、锚点或常量基线不合法")
    # 三张以上才对二维模型做交叉约束；对小规模不足观测保留常量。
    if frames < 3 or not overlaps or len(overlaps) > 1000:
        return SpatialBackgroundFit(zero, False)
    edges: list[SpatialOverlap] = []
    adjacency: dict[int, set[int]] = {}
    cap = min(256, 48_000 // len(overlaps))
    if cap < 48:
        return SpatialBackgroundFit(zero, False)
    for edge in overlaps:
        check()
        n = len(edge.differences)
        if (
            not 0 <= edge.source < frames
            or not 0 <= edge.target < frames
            or edge.source_xy.shape != (n, 2)
            or edge.target_xy.shape != (n, 2)
            or edge.differences.shape != (n, 3)
            or edge.validation.shape != (n,)
            or not np.isfinite(edge.source_xy).all()
            or not np.isfinite(edge.target_xy).all()
            or not np.isfinite(edge.differences).all()
        ):
            raise InvalidInputError("二维背景的坐标、RGB差或空间留出不合法")
        if edge.source == edge.target or n < 48:
            continue
        take = np.linspace(0, n - 1, min(n, cap)).astype(int)
        item = SpatialOverlap(
            edge.source,
            edge.target,
            edge.source_xy[take],
            edge.target_xy[take],
            edge.differences[take],
            edge.validation[take],
        )
        if item.validation.sum() < 8 or (~item.validation).sum() < 30:
            continue
        edges.append(item)
        adjacency.setdefault(item.source, set()).add(item.target)
        adjacency.setdefault(item.target, set()).add(item.source)
    connected, pending = {anchor}, [anchor]
    while pending:
        for i in adjacency.get(pending.pop(), set()) - connected:
            connected.add(i)
            pending.append(i)
    if len(connected) < 3:
        return SpatialBackgroundFit(zero, False)
    edges = [e for e in edges if e.source in connected and e.target in connected]
    nodes = sorted(connected - {anchor})
    columns = {node: i for i, node in enumerate(nodes)}
    rows, cols, values, targets, sides, floors_source, floors_target = [], [], [], [], [], [], []
    positions: dict[int, list[F32]] = {i: [] for i in nodes}
    cursor = 0
    for edge in edges:
        train = ~edge.validation
        count = int(train.sum())
        targets.append(edge.differences[train])
        if lower_bounds is not None:
            floors_source.append(np.tile(lower_bounds[edge.source], (count, 1)))
            floors_target.append(np.tile(lower_bounds[edge.target], (count, 1)))
        for node, xy, sign in (
            (edge.source, edge.source_xy, 1.0),
            (edge.target, edge.target_xy, -1.0),
        ):
            if node == anchor:
                continue
            positions[node].append(xy[train])
            rows.extend(np.repeat(np.arange(cursor, cursor + count), 6).tolist())
            cols.extend(
                np.tile(np.arange(columns[node] * 6, columns[node] * 6 + 6), count).tolist()
            )
            values.extend((background_basis(xy[train]) * sign).ravel().tolist())
            sides.extend([node == edge.source] * (count * 6))
        cursor += count
    for parts in positions.values():
        xy = np.concatenate(parts)
        singular = np.linalg.svd(background_basis(xy), compute_uv=False)
        if np.min(np.ptp(xy, axis=0)) < 0.5 or singular[-1] < singular[0] * 0.01:
            return SpatialBackgroundFit(zero, False)
    matrix = coo_matrix((values, (rows, cols)), shape=(cursor, len(nodes) * 6)).tocsr()
    target = np.concatenate(targets).astype(np.float64)
    weights = np.ones(cursor, np.float64)
    regularizer = diags(np.tile([0.001, 1, 1, 2, 2, 2], len(nodes)) * 0.02)
    solution = np.zeros((len(nodes) * 6, 3), np.float64)
    for _ in range(6):
        check()
        weighted = diags(weights) @ matrix
        system = vstack([weighted, regularizer]).tocsr()
        for channel in range(3):
            solution[:, channel] = lsmr(
                system,
                np.r_[target[:, channel] * weights, np.zeros(len(nodes) * 6)],
                atol=1e-8,
                btol=1e-8,
                maxiter=min(1500, max(100, len(nodes) * 12)),
            )[0]
        residual = np.linalg.norm(matrix @ solution - target, axis=1)
        threshold = max(1e-4, float(np.median(residual)) * 3)
        weights = np.sqrt(np.minimum(1, threshold / np.maximum(residual, 1e-10)))
    if lower_bounds is not None:
        # 负向限幅改变了最优解；用限幅后的真实模型重新求解，避免只在事后截断。
        row_index, col_index, entries = np.asarray(rows), np.asarray(cols), np.asarray(values)
        source_side = np.asarray(sides)
        shape = matrix.shape
        source_matrix = coo_matrix(
            (entries[source_side], (row_index[source_side], col_index[source_side])), shape=shape
        ).tocsr()
        target_matrix = coo_matrix(
            (-entries[~source_side], (row_index[~source_side], col_index[~source_side])),
            shape=shape,
        ).tocsr()
        source_floor, target_floor = np.concatenate(floors_source), np.concatenate(floors_target)
        solution = _refine_floor_solution(
            source_matrix,
            target_matrix,
            source_floor,
            target_floor,
            target,
            regularizer.tocsr(),
            solution,
            check,
        )
    coefficients = zero.copy()
    coefficients[nodes] = solution.reshape(-1, 6, 3).astype(np.float32)
    limited = 0
    for i in nodes:
        check()
        points = support[i]
        if (
            points.xy.ndim != 2
            or points.xy.shape[1] != 2
            or points.lower.shape != (len(points.xy), 3)
            or len(points.xy) < 48
            or not np.isfinite(points.lower).all()
            or not np.isfinite(points.xy).all()
            or (points.lower > 0).any()
        ):
            return SpatialBackgroundFit(zero, False)
        correction = evaluate_background(
            coefficients[i], points.xy, lower_bounds[i] if lower_bounds is not None else None
        )
        negative = correction < 0
        scale = min(
            1.0,
            float(np.min(points.lower[negative] / correction[negative])) if negative.any() else 1.0,
            max_correction / max(1e-10, float(np.abs(correction).max())),
        )
        if scale < 0.999:
            limited += 1
            coefficients[i] *= max(0, scale)
    before, after, constant = [], [], []
    for edge in edges:
        keep = edge.validation
        data = edge.differences[keep]
        corrected = (
            data
            + evaluate_background(
                coefficients[edge.target],
                edge.target_xy[keep],
                lower_bounds[edge.target] if lower_bounds is not None else None,
            )
            - evaluate_background(
                coefficients[edge.source],
                edge.source_xy[keep],
                lower_bounds[edge.source] if lower_bounds is not None else None,
            )
        )
        before.append(np.mean(np.abs(data), axis=1))
        after.append(np.mean(np.abs(corrected), axis=1))
        constant.append(
            np.mean(np.abs(data + baseline[edge.target] - baseline[edge.source]), axis=1)
        )
    raw, corrected_error, baseline_error = (
        np.concatenate(items) for items in (before, after, constant)
    )
    first, final, base = (float(np.median(a)) for a in (raw, corrected_error, baseline_error))
    worsened = sum(
        float(np.median(a)) > float(np.median(b)) * 1.15 + 5e-5
        for a, b in zip(after, constant, strict=True)
    )
    accepted = (
        final < min(first * 0.9, base * 0.9)
        and min(first, base) - final >= 2e-5
        and np.quantile(corrected_error, 0.95) <= np.quantile(baseline_error, 0.95) * 1.05 + 2e-5
        and bool(np.isfinite(coefficients).all())
        and worsened == 0
    )
    if not accepted:
        coefficients.fill(0)
    return SpatialBackgroundFit(
        coefficients,
        accepted,
        first,
        final,
        base,
        limited,
        sum(len(e.differences) for e in edges),
        tuple(sorted(connected)),
        worsened,
    )


def _refine_floor_solution(
    source_matrix: csr_matrix,
    target_matrix: csr_matrix,
    source_floor: F32,
    target_floor: F32,
    target: F64,
    regularizer: csr_matrix,
    solution: F64,
    check: Callable[[], None],
) -> F64:
    """对带负向限幅的模型做至多10轮稳健增量求解，回溯只使用训练误差。"""
    for channel in range(3):
        coefficient = solution[:, channel].copy()
        for _ in range(10):
            check()
            source_raw, target_raw = source_matrix @ coefficient, target_matrix @ coefficient
            prediction = np.maximum(source_raw, source_floor[:, channel]) - np.maximum(
                target_raw, target_floor[:, channel]
            )
            residual = prediction - target[:, channel]
            threshold = max(1e-4, float(np.median(np.abs(residual))) * 3)
            weights = np.sqrt(np.minimum(1, threshold / np.maximum(np.abs(residual), 1e-10)))
            jacobian = (
                diags((source_raw > source_floor[:, channel]).astype(np.float64)) @ source_matrix
                - diags((target_raw > target_floor[:, channel]).astype(np.float64)) @ target_matrix
            )
            system = vstack([diags(weights) @ jacobian, regularizer]).tocsr()
            change = lsmr(
                system,
                np.r_[-residual * weights, -(regularizer @ coefficient)],
                atol=1e-8,
                btol=1e-8,
                maxiter=min(1500, max(100, solution.shape[0] * 2)),
            )[0]
            old_cost = float(
                np.sum(
                    np.where(
                        np.abs(residual) <= threshold,
                        residual**2 / 2,
                        threshold * (np.abs(residual) - threshold / 2),
                    )
                )
                + np.sum((regularizer @ coefficient) ** 2) / 2
            )
            improved = False
            for scale in (1.0, 0.5, 0.25, 0.125):
                trial = coefficient + change * scale
                error = (
                    np.maximum(source_matrix @ trial, source_floor[:, channel])
                    - np.maximum(target_matrix @ trial, target_floor[:, channel])
                    - target[:, channel]
                )
                cost = float(
                    np.sum(
                        np.where(
                            np.abs(error) <= threshold,
                            error**2 / 2,
                            threshold * (np.abs(error) - threshold / 2),
                        )
                    )
                    + np.sum((regularizer @ trial) ** 2) / 2
                )
                if cost < old_cost:
                    coefficient = trial
                    improved = True
                    break
            if not improved or np.linalg.norm(change) < 1e-7:
                break
        solution[:, channel] = coefficient
    return solution
