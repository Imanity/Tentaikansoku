"""共同天区差分约束的共享相机背景；不对天空或星点乘局部增益。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from math import comb
from typing import Literal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize
from scipy.sparse import coo_matrix, csr_matrix, diags, hstack, vstack
from scipy.sparse.linalg import lsmr

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.panorama_background import F32, F64, SpatialOverlap
from tentaikansoku.core.panorama_sampling import balanced_background_samples
from tentaikansoku.core.panorama_validation import (
    RegionalBackgroundReport,
    RegionalResiduals,
    background_errors,
    background_rejection,
    regional_background_check,
)


@dataclass(frozen=True)
class SharedBackgroundFit:
    offsets: F32
    coefficients: F32
    accepted: bool = False
    reason: str = "insufficient_support"
    before: float = 0
    after: float = 0
    baseline: float = 0
    samples: int = 0
    rank: int = 0
    worsened_pairs: int = 0
    pedestal: float = 0
    output_scale: float = 1
    constraint_refined: bool = False
    candidate_peak: float = 0
    peak: float = 0
    model: Literal["shared", "constant"] = "shared"
    matched_baseline: float = 0
    matched_valid: bool = False
    matched_chroma: float = 0
    validation_chroma: float = 0
    spatial_validation: float = 0
    spatial_reason: str | None = None
    regional: RegionalBackgroundReport | None = None
    regional_model: Literal["shared", "constant"] = "shared"


def safe_constant_headroom(offsets: F32, maximum: float) -> tuple[float, float] | None:
    """为共享模式的旧常量回退保留共同输出余量。

    Args:
        offsets: (frames,3) float32线性常量，包含零锚点。
        maximum: 全部修正加共同黑位后的幅度上限。

    Returns:
        共同黑位和线性曝光；无法在上限内保护时为None，调用方保留原始背景。
    """
    if (
        offsets.ndim != 2
        or offsets.shape[1] != 3
        or not len(offsets)
        or not np.isfinite(offsets).all()
    ):
        raise InvalidInputError("常量余量需要有限的RGB偏移")
    pedestal = max(0.0, -float(offsets.min())) + 1e-6
    peak = max(pedestal, pedestal + float(offsets.max())) + 1e-6
    return (pedestal, 1 / (1 + peak)) if peak <= maximum else None


def shared_basis(xy: F32) -> F32:
    """(...,2)归一化相机坐标→(...,6) float32：[x,y,x²,xy,y²,r⁴]。

    r²=(x²+y²)/2，坐标矩形为[-1,1]²；不是物理镜头标定。
    """
    x, y = xy[..., 0], xy[..., 1]
    return np.stack((x, y, x * x, x * y, y * y, ((x * x + y * y) / 2) ** 2), axis=-1)


def evaluate_shared_background(coefficients: F32, xy: F32) -> F32:
    """计算共享加性RGB场；(6,3)系数与(...,2)坐标→(...,3) float32。"""
    return np.asarray(shared_basis(xy) @ coefficients, dtype=np.float32)


def _bernstein_basis(domain: F32 | None) -> F64:
    """4×4子矩形的四次Bernstein控制点，凸包覆盖整个连续相机坐标域。"""
    area = np.array([[-1, -1], [1, 1]], np.float64) if domain is None else domain.astype(np.float64)
    powers = np.zeros((6, 5, 5))
    for k, x, y in ((0, 1, 0), (1, 0, 1), (2, 2, 0), (3, 1, 1), (4, 0, 2)):
        powers[k, x, y] = 1
    powers[5, 4, 0], powers[5, 2, 2], powers[5, 0, 4] = 0.25, 0.5, 0.25

    def transform(low: float, high: float) -> F64:
        out = np.zeros((5, 5))
        for i in range(5):
            for k in range(5):
                out[i, k] = sum(
                    comb(k, j) * low ** (k - j) * (high - low) ** j * comb(i, j) / comb(4, j)
                    for j in range(min(i, k) + 1)
                )
        return out

    control = []
    xs, ys = np.linspace(area[0, 0], area[1, 0], 5), np.linspace(area[0, 1], area[1, 1], 5)
    for x in range(4):
        for y in range(4):
            tx, ty = (
                transform(float(xs[x]), float(xs[x + 1])),
                transform(float(ys[y]), float(ys[y + 1])),
            )
            control.append(np.stack([(tx @ p @ ty.T).ravel() for p in powers], axis=1))
    return np.concatenate(control)


def shared_field_bounds(coefficients: F32, domain: F32 | None = None) -> tuple[F32, F32]:
    """用Bernstein凸包包围连续RGB场，防止采样点之间的暗部或高光外推。

    coefficients: (6,3) float32。返回每通道下界 / 上界(3,) float32。
    """
    value = _bernstein_basis(domain) @ coefficients.astype(np.float64)
    return (value.min(axis=0) - 2e-7).astype(np.float32), (value.max(axis=0) + 2e-7).astype(
        np.float32
    )


def _quadratic_cost(value: F64, hessian: F64, linear: F64) -> float:
    return float(0.5 * value @ hessian @ value - linear @ value)


def _quadratic_gradient(value: F64, hessian: F64, linear: F64) -> F64:
    return np.asarray(hessian @ value - linear)


def _constraint_memory(frames: int, rank: int) -> int:
    rows, columns = 6 * (400 + frames), 3 * (frames - 1 + rank) + 7
    return 12 * rows * columns * 8 + 6 * columns * columns * 8


def _robust_solution(system: csr_matrix, target: F64, check: Callable[[], None]) -> F64:
    """常量与空间场使用同一训练点、RGB稳健权重与正则，不读取留出数据。"""
    weights = np.ones(len(target))
    solution = np.zeros((system.shape[1], 3))
    regularizer = diags(np.full(system.shape[1], 0.001))
    for _ in range(8):
        check()
        weighted = vstack((system.multiply(weights[:, None]), regularizer)).tocsr()
        for channel in range(3):
            solution[:, channel] = lsmr(
                weighted,
                np.r_[target[:, channel] * weights, np.zeros(system.shape[1])],
                atol=1e-10,
                btol=1e-10,
                maxiter=1500,
            )[0]
        residual = np.linalg.norm(system @ solution - target, axis=1)
        limit = max(1e-4, float(np.median(residual)) * 3)
        weights = np.sqrt(np.minimum(1, limit / np.maximum(residual, 1e-12)))
    return solution


def _constrained_solution(
    system: csr_matrix,
    target: F64,
    vectors: F64,
    frames: int,
    anchor: int,
    domain: F32 | None,
    cap: float,
    memory_budget: int,
    check: Callable[[], None],
) -> F64 | None:
    """仅用训练集重拟合凸二次问题，控制点 / 帧零点 / 共同黑位一起受限。"""
    n = system.shape[1]
    control = _bernstein_basis(domain) @ vectors
    m, size = 6 * (len(control) + frames), 3 * n + 7
    if _constraint_memory(frames, vectors.shape[1]) > memory_budget:
        return None
    matrix = np.zeros((m, size))
    lower, upper = np.full(m, -np.inf), np.full(m, np.inf)
    columns = {f: i for i, f in enumerate(f for f in range(frames) if f != anchor)}
    cursor = 0
    roundoff_margin = min(0.25, max(1e-4, 1e-6 / cap))
    for c in range(3):
        shape = slice(c * n + frames - 1, (c + 1) * n)
        for sign, bound_column in ((1, 3 * n + c), (-1, 3 * n + 3 + c)):
            end = cursor + len(control)
            matrix[cursor:end, shape] = sign * control
            matrix[cursor:end, bound_column] = -sign
            lower[cursor:end] = 0
            cursor = end
        for frame in range(frames):
            if frame != anchor:
                matrix[cursor : cursor + 2, c * n + columns[frame]] = 1
            matrix[cursor, 3 * n + c] = 1
            matrix[cursor + 1, 3 * n + 3 + c] = 1
            matrix[cursor : cursor + 2, -1] = 1
            lower[cursor], upper[cursor + 1] = roundoff_margin, 1 - roundoff_margin
            cursor += 2
    constraints = LinearConstraint(matrix, lower, upper)
    lo, hi = np.full(size, -np.inf), np.full(size, np.inf)
    lo[-1], hi[-1] = 0, 1
    value = np.zeros(size)
    value[3 * n : 3 * n + 3], value[3 * n + 3 : 3 * n + 6], value[-1] = -0.1, 0.1, 0.5
    weights = np.ones(len(target))
    for _ in range(5):
        check()
        weighted = system.multiply(weights[:, None]).tocsr()
        gram = (weighted.T @ weighted).toarray() / len(target) + np.eye(n) * 1e-8
        rhs = np.asarray(weighted.T @ (target / cap * weights[:, None])) / len(target)
        hessian, linear = np.eye(size) * 1e-10, np.zeros(size)
        for c in range(3):
            hessian[c * n : (c + 1) * n, c * n : (c + 1) * n] = gram
            linear[c * n : (c + 1) * n] = rhs[:, c]
        result = minimize(
            _quadratic_cost,
            value,
            args=(hessian, linear),
            jac=_quadratic_gradient,
            method="SLSQP",
            constraints=[constraints],
            bounds=Bounds(lo, hi),
            callback=lambda _: check(),
            options={"maxiter": 200, "ftol": 1e-11},
        )
        candidate = np.asarray(result.x, np.float64)
        constrained = matrix @ candidate
        feasible = (
            np.isfinite(candidate).all()
            and np.all(constrained >= lower - 1e-8)
            and np.all(constrained <= upper + 1e-8)
        )
        improved = (
            _quadratic_cost(candidate, hessian, linear)
            <= _quadratic_cost(value, hessian, linear) + 1e-10
        )
        if not feasible or not improved:
            return None
        value = candidate
        solution = value[: 3 * n].reshape(3, n).T * cap
        residual = np.linalg.norm(system @ solution - target, axis=1)
        limit = max(1e-4, float(np.median(residual)) * 3)
        weights = np.sqrt(np.minimum(1, limit / np.maximum(residual, 1e-12)))
    return solution


@dataclass(frozen=True)
class _Candidate:
    offsets: F32
    coefficients: F32
    pedestal: float
    peak: float
    raw_peak: float
    refined: bool
    reason: str | None


def _fit_candidate(
    system: csr_matrix,
    target: F64,
    vectors: F64,
    frames: int,
    anchor: int,
    domain: F32 | None,
    cap: float,
    memory_budget: int,
    check: Callable[[], None],
) -> _Candidate:
    """常量和空间候选遵循相同训练、连续域约束与输出余量。"""
    nodes = [f for f in range(frames) if f != anchor]
    solution = _robust_solution(system, target, check)
    offsets = np.zeros((frames, 3), np.float32)

    def unpack(value: F64) -> tuple[F32, float, float]:
        offsets[nodes] = value[: frames - 1].astype(np.float32)
        coefficients = (vectors @ value[frames - 1 :]).astype(np.float32)
        minimum, maximum = shared_field_bounds(coefficients, domain)
        pedestal = max(0.0, -float(np.min(offsets + minimum)))
        peak = max(pedestal, float(np.max(offsets + maximum)) + pedestal)
        return coefficients, pedestal, peak

    coefficients, pedestal, peak = unpack(solution)
    candidate = _Candidate(offsets, coefficients, pedestal, peak, peak, False, None)
    if not np.isfinite(peak):
        return replace(candidate, reason="amplitude_limit")
    if peak > cap:
        if _constraint_memory(frames, vectors.shape[1]) > memory_budget:
            return replace(candidate, reason="resource_budget")
        constrained = _constrained_solution(
            system,
            target,
            vectors,
            frames,
            anchor,
            domain,
            cap,
            memory_budget,
            check,
        )
        if constrained is None:
            return replace(candidate, reason="constraint_solver_failed")
        coefficients, pedestal, peak = unpack(constrained)
        candidate = replace(
            candidate, coefficients=coefficients, pedestal=pedestal, peak=peak, refined=True
        )
    return replace(candidate, reason="amplitude_limit" if peak > cap else None)


def fit_shared_background(
    frames: int,
    overlaps: Sequence[SpatialOverlap],
    *,
    anchor: int,
    baseline: F32,
    check: Callable[[], None] = lambda: None,
    max_correction: float = 0.05,
    domain: F32 | None = None,
    memory_budget: int = 256 * 1024**2,
) -> SharedBackgroundFit:
    """拟合各帧常量和同一相机场，空间留出不足时拒绝。

    Args:
        frames: 帧数，最多300。
        overlaps: 共同天区坐标 / RGB差 / 天球宏块留出，每边最多256点。
        anchor: 常量零点固定为0的内部帧。
        baseline: (frames,3) float32，已验证常量修正。
        check: 取消检查。
        max_correction: 实际加性修正上限，线性满量程单位。
        domain: (2,2) float32，蒙版有效天空的保守包围矩形，默认整个[-1,1]²。
        memory_budget: 受约束求解的临时数组预算，单位字节；超出时拒绝候选。

    Returns:
        选中的共享(6,3)系数或全0常量场，以及每帧RGB常量；拒绝时修正全0。
        常量与空间场使用同样的训练 / 留出、幅度与颜色约束。共同中性pedestal
        和高光余量缩放由最终取景在合成地景后统一应用。
    """
    if (
        frames < 1
        or not 0 <= anchor < frames
        or baseline.shape != (frames, 3)
        or not np.isfinite(baseline).all()
        or not np.isfinite(max_correction)
        or max_correction <= 0
        or memory_budget < 1
    ):
        raise InvalidInputError("共享背景的帧数、锚点或基线不合法")
    if domain is not None and (
        domain.shape != (2, 2)
        or not np.isfinite(domain).all()
        or np.max(np.abs(domain)) > 1
        or (domain[1] <= domain[0]).any()
    ):
        raise InvalidInputError("共享背景的相机坐标范围不合法")
    result = SharedBackgroundFit(np.zeros((frames, 3), np.float32), np.zeros((6, 3), np.float32))
    if frames < 3 or frames > 300 or not overlaps or len(overlaps) > 1000:
        return result
    edges = []
    cap = min(256, 48000 // len(overlaps))
    if cap < 48:
        return result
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
            or edge.validation.dtype.kind != "b"
            or (
                edge.edge_tags is not None
                and (edge.edge_tags.shape != (n, 2) or edge.edge_tags.dtype.kind not in "iu")
            )
            or (
                edge.blocks is not None
                and (edge.blocks.shape != (n, 2) or edge.blocks.dtype.kind not in "iu")
            )
            or not np.isfinite(edge.source_xy).all()
            or not np.isfinite(edge.target_xy).all()
            or not np.isfinite(edge.differences).all()
            or np.max(np.abs(edge.source_xy), initial=0) > 1.00001
            or np.max(np.abs(edge.target_xy), initial=0) > 1.00001
        ):
            raise InvalidInputError("共享背景的重叠坐标或RGB差不合法")
        if edge.source == edge.target or n < 48:
            continue
        sampling = edge.sampling
        if n > cap and edge.blocks is not None:
            selection = balanced_background_samples(
                np.column_stack((edge.source_xy, edge.target_xy)),
                edge.blocks,
                edge.validation,
                cap=cap,
                edge_tags=edge.edge_tags,
                min_distance=0,
                check=check,
            )
            take = selection.indices
            sampling = selection.report
        else:
            take = np.linspace(0, n - 1, min(n, cap)).astype(np.int64)
        item = SpatialOverlap(
            edge.source,
            edge.target,
            edge.source_xy[take],
            edge.target_xy[take],
            edge.differences[take],
            edge.validation[take],
            edge.blocks[take] if edge.blocks is not None else None,
            edge.edge_tags[take] if edge.edge_tags is not None else None,
            sampling,
        )
        if item.validation.sum() >= 8 and (~item.validation).sum() >= 30:
            edges.append(item)
    adjacent: list[set[int]] = [set() for _ in range(frames)]
    for edge in edges:
        adjacent[edge.source].add(edge.target)
        adjacent[edge.target].add(edge.source)
    connected, pending = {anchor}, [anchor]
    while pending:
        for other in adjacent[pending.pop()] - connected:
            connected.add(other)
            pending.append(other)
    if len(connected) != frames:
        return result
    nodes = [f for f in range(frames) if f != anchor]
    columns = {f: i for i, f in enumerate(nodes)}
    rows: list[int] = []
    cols: list[int] = []
    values: list[int] = []
    targets: list[F32] = []
    bases: list[F32] = []
    cursor = 0
    for edge in edges:
        train = ~edge.validation
        count = int(train.sum())
        for frame, sign in ((edge.source, 1), (edge.target, -1)):
            if frame != anchor:
                rows.extend(range(cursor, cursor + count))
                cols.extend([columns[frame]] * count)
                values.extend([sign] * count)
        targets.append(edge.differences[train])
        bases.append(shared_basis(edge.source_xy[train]) - shared_basis(edge.target_xy[train]))
        cursor += count
    if cursor < (frames + 5) * 8:
        return result
    matrix = coo_matrix((values, (rows, cols)), shape=(cursor, frames - 1)).tocsr()
    field = np.concatenate(bases).astype(np.float64)
    # 只保留训练差分中可辨识的形状；纯平移的线性面可与逐帧零点混淆。
    remainder = field.copy()
    for k in range(6):
        check()
        remainder[:, k] -= matrix @ lsmr(matrix, field[:, k], atol=1e-10, btol=1e-10)[0]
    _, singular, vectors = np.linalg.svd(remainder, full_matrices=False)
    keep = singular / np.sqrt(cursor) >= max(0.005, float(singular[0]) / np.sqrt(cursor) / 50)
    rank = int(keep.sum())
    result = replace(result, rank=rank, samples=sum(len(e.differences) for e in edges))
    if rank < 2:
        return replace(result, reason="motion_degenerate")
    basis_vectors = vectors[keep].T
    target = np.concatenate(targets).astype(np.float64)
    constant = _fit_candidate(
        matrix,
        target,
        np.zeros((6, 0)),
        frames,
        anchor,
        domain,
        max_correction,
        memory_budget,
        check,
    )
    system = hstack((matrix, csr_matrix(field @ basis_vectors))).tocsr()
    spatial = _fit_candidate(
        system,
        target,
        basis_vectors,
        frames,
        anchor,
        domain,
        max_correction,
        memory_budget,
        check,
    )
    raw_residuals, old_residuals, constant_residuals, spatial_residuals = [], [], [], []
    for edge in edges:
        check()
        held = edge.validation
        data = edge.differences[held]
        raw_residuals.append(data)
        old_residuals.append(data - baseline[edge.source] + baseline[edge.target])
        constant_residuals.append(
            data - constant.offsets[edge.source] + constant.offsets[edge.target]
        )
        correction = (
            spatial.offsets[edge.source]
            - spatial.offsets[edge.target]
            + evaluate_shared_background(spatial.coefficients, edge.source_xy[held])
            - evaluate_shared_background(spatial.coefficients, edge.target_xy[held])
        )
        spatial_residuals.append(data - correction)
    raw, old, simple, complex_error = (
        background_errors(items)
        for items in (raw_residuals, old_residuals, constant_residuals, spatial_residuals)
    )

    def regional(residuals: list[F32], reference_data: list[list[F32]]) -> RegionalBackgroundReport:
        return regional_background_check(
            [
                RegionalResiduals(
                    edge.source,
                    edge.target,
                    edge.blocks[edge.validation] if edge.blocks is not None else None,
                    residuals[i],
                    tuple(reference[i] for reference in reference_data),
                    edge.edge_tags[edge.validation] if edge.edge_tags is not None else None,
                    edge.sampling,
                )
                for i, edge in enumerate(edges)
            ],
            check=check,
        )

    constant_regions = regional(constant_residuals, [raw_residuals, old_residuals])
    spatial_regions = regional(
        spatial_residuals,
        [raw_residuals, old_residuals] + ([constant_residuals] if constant.reason is None else []),
    )
    references = [raw, old]
    if constant.reason is None:
        references.append(simple)
    spatial_reason = (
        spatial.reason or background_rejection(complex_error, references) or spatial_regions.reason
    )
    constant_reason = constant.reason or background_rejection(simple, [raw, old])
    result = replace(
        result,
        before=raw.median,
        baseline=old.median,
        matched_baseline=simple.median,
        matched_chroma=simple.chroma_median,
        matched_valid=constant.reason is None,
        spatial_validation=complex_error.median,
        spatial_reason=spatial_reason,
        regional=spatial_regions,
        candidate_peak=spatial.raw_peak,
        peak=spatial.peak,
        constraint_refined=spatial.refined,
        after=complex_error.median,
        validation_chroma=complex_error.chroma_median,
        worsened_pairs=int(np.sum(complex_error.pairs > old.pairs * 1.15 + 5e-5)),
    )
    model: Literal["shared", "constant"]
    if spatial_reason is None:
        selected, error, reason, model = spatial, complex_error, "passed", "shared"
    elif constant_reason is None and constant_regions.reason is None:
        selected, error, reason, model = constant, simple, "constant_preferred", "constant"
    else:
        if constant_reason is None:
            return replace(
                result,
                reason=constant_regions.reason or spatial_reason,
                after=simple.median,
                validation_chroma=simple.chroma_median,
                regional=constant_regions,
                regional_model="constant",
            )
        return replace(result, reason=spatial_reason)
    return replace(
        result,
        offsets=selected.offsets,
        coefficients=selected.coefficients,
        accepted=True,
        reason=reason,
        model=model,
        regional=constant_regions if model == "constant" else spatial_regions,
        regional_model=model,
        after=error.median,
        validation_chroma=error.chroma_median,
        worsened_pairs=int(np.sum(error.pairs > old.pairs * 1.15 + 5e-5)),
        pedestal=selected.pedestal,
        peak=selected.peak,
        constraint_refined=selected.refined,
        output_scale=1 / (1 + max(0.0, selected.peak)),
    )
