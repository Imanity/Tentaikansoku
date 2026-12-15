"""共同恒星的孔径测光与相对径向响应诊断；不修改图像。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsmr
from scipy.spatial import cKDTree
from scipy.stats import chi2

from tentaikansoku.core.stars.photometry import aperture_errors, local_background

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ApertureRejections:
    saturated: int = 0
    crowded: int = 0
    edge: int = 0
    ground: int = 0
    low_signal: int = 0
    growth: int = 0
    background: int = 0


@dataclass(frozen=True)
class ApertureCatalog:
    """合格孤立星：原始候选下标、RGB孔径通量、信噪比和小 / 大孔径比。"""

    indices: npt.NDArray[np.int64]
    flux: F64
    snr: F64
    growth: F64
    rejected: ApertureRejections = ApertureRejections()
    growth_error: F64 = field(default_factory=lambda: np.empty(0))


def aperture_photometry(
    image: npt.NDArray[np.float32] | npt.NDArray[np.uint16],
    xy: F64,
    sky: npt.NDArray[np.float32],
    saturated: npt.NDArray[np.bool_],
    *,
    radii: tuple[float, float, float, float] = (3.5, 5.5, 7.5, 10.5),
    isolation: float = 12,
    check: Callable[[], None] = lambda: None,
) -> ApertureCatalog:
    """逐个小区域测量RGB通量，扣局部背景面并传播相关背景噪声。

    Args:
        image: (H, W, 3) float32 linear 或uint16线性RGB，后者仅小区域归一化。
        xy: (N, 2) float64 图像像素中心；候选表应包含邻星。
        sky: (h, w) float32 天空有效性，可为代理分辨率，1为天空。
        saturated: (N,) bool，从原生图像检查的饱和标记。
        radii: 小孔径、大孔径、背景环内外半径，单位为图像像素。
        isolation: 拒绝与任一候选距离小于此值的星，单位为图像像素。
        check: 取消检查。

    Returns:
        通过天空、孤立性、信噪比与双孔径稳定性筛选的小表。
    """
    kept: list[int] = []
    rejected = np.zeros(7, dtype=int)
    fluxes, snrs, growths = [], [], []
    growth_errors = []
    if len(xy) == 0:
        return ApertureCatalog(np.empty(0, np.int64), np.empty((0, 3)), np.empty(0), np.empty(0))
    distance = cKDTree(xy).query(xy, k=2)[0][:, 1]
    margin = int(np.ceil(radii[3])) + 1
    yy, xx = np.mgrid[-margin : margin + 1, -margin : margin + 1]
    offsets = (np.arange(4) + 0.5) / 4 - 0.5
    for i, (x, y) in enumerate(xy):
        if i % 32 == 0:
            check()
        if saturated[i]:
            rejected[0] += 1
            continue
        if distance[i] < isolation:
            rejected[1] += 1
            continue
        ix, iy = round(x), round(y)
        if (
            ix < margin
            or iy < margin
            or ix + margin >= image.shape[1]
            or iy + margin >= image.shape[0]
        ):
            rejected[2] += 1
            continue
        my = np.clip(
            ((iy + yy + 0.5) * sky.shape[0] / image.shape[0]).astype(int), 0, sky.shape[0] - 1
        )
        mx = np.clip(
            ((ix + xx + 0.5) * sky.shape[1] / image.shape[1]).astype(int), 0, sky.shape[1] - 1
        )
        if np.min(sky[my, mx]) < 0.95:
            rejected[3] += 1
            continue
        dx, dy = xx + ix - x, yy + iy - y
        r2 = dx * dx + dy * dy
        annulus = (r2 >= radii[2] ** 2) & (r2 <= radii[3] ** 2)
        patch = image[iy - margin : iy + margin + 1, ix - margin : ix + margin + 1].astype(
            np.float64
        )
        if image.dtype == np.uint16:
            patch /= 65535
        background = local_background(patch, dx, dy, annulus)
        if background is None:
            rejected[6] += 1
            continue
        weights = np.zeros((2, 2 * margin + 1, 2 * margin + 1), dtype=np.float64)
        for ox in offsets:
            for oy in offsets:
                rr = (dx + ox) ** 2 + (dy + oy) ** 2
                weights += rr[None] < np.array(radii[:2])[:, None, None] ** 2
        weights /= 16
        flux = np.einsum("khw,hwc->kc", weights, patch - background.image)
        growth = float(np.mean(flux[0]) / max(1e-12, np.mean(flux[1])))
        if np.any(flux[1] <= 0):
            rejected[4] += 1
            continue
        if not 0.90 <= growth <= 1.04:
            rejected[5] += 1
            continue
        error, growth_error = aperture_errors(weights, background, growth, float(np.mean(flux[1])))
        snr = float(np.mean(flux[1]) / error)
        if snr < 20 or not np.isfinite(growth_error) or growth_error / growth > 0.05:
            rejected[4] += 1
            continue
        kept.append(i)
        fluxes.append(flux[1])
        snrs.append(snr)
        growths.append(growth)
        growth_errors.append(growth_error)
    return ApertureCatalog(
        np.asarray(kept, dtype=np.int64),
        np.asarray(fluxes).reshape(-1, 3),
        np.asarray(snrs),
        np.asarray(growths),
        ApertureRejections(*rejected.tolist()),
        np.asarray(growth_errors),
    )


def associate_stars(rays: Sequence[F64], tolerance: float) -> list[npt.NDArray[np.int64]]:
    """按天球位置跨帧关联，互为最近邻且同帧不复用；内存随观测数增长。

    Args:
        rays: 各帧 (N, 3) float64 单位天球方向。
        tolerance: 单位向量弦长阈值，近似小角度弧度。
    """
    representatives = np.empty((0, 3), dtype=np.float64)
    groups = []
    for frame in rays:
        ids = np.full(len(frame), -1, dtype=np.int64)
        if len(frame) and len(representatives):
            distance, nearest = cKDTree(representatives).query(frame)
            reverse = cKDTree(frame).query(representatives)[1]
            good = (distance <= tolerance) & (reverse[nearest] == np.arange(len(frame)))
            ids[good] = nearest[good]
        new = ids < 0
        ids[new] = np.arange(len(representatives), len(representatives) + np.sum(new))
        representatives = np.concatenate((representatives, frame[new]))
        groups.append(ids)
    return groups


def reference_stars(
    rays: Sequence[F64],
    tolerance: float,
    limit: int,
    *,
    check: Callable[[], None] = lambda: None,
) -> F64:
    """构造至少两次检出的共同天球候选，供所有帧在同位置强制测光。

    合并后平均方向，按确定性哈希有界抽样，不根据待测通量挑选候选。
    rays各项为(N, 3)float64单位天球方向，返回(K, 3)float64，K≤limit。
    """
    groups = associate_stars(rays, tolerance)
    if not groups or not any(len(g) for g in groups):
        return np.empty((0, 3))
    count = max(int(g.max()) for g in groups if len(g)) + 1
    positions = np.zeros((count, 3))
    detections = np.zeros(count, dtype=np.int64)
    for frame, ids in zip(rays, groups, strict=True):
        check()
        np.add.at(positions, ids, frame)
        np.add.at(detections, ids, 1)
    eligible = np.flatnonzero(detections >= 2)
    order = np.argsort((eligible * 2654435761) % 2**32, kind="stable")
    positions = positions[eligible[order[:limit]]]
    return positions / np.linalg.norm(positions, axis=1)[:, None]


@dataclass(frozen=True)
class GainObservations:
    """小型测光表；每行是一个星在一个帧上的测量。"""

    frame: npt.NDArray[np.int64]
    star: npt.NDArray[np.int64]
    radius_squared: F64
    flux: F64
    snr: F64
    growth: F64
    growth_error: F64 | None = None


@dataclass(frozen=True)
class GainFit:
    """诊断候选，accepted仅表示通过恒星检验，不代表可应用于天空背景。"""

    accepted: bool = False
    reason: str = "insufficient_stars"
    train_stars: int = 0
    validation_stars: int = 0
    observations: int = 0
    noise_consistent_stars: int = 0
    unstable_stars: int = 0
    fitted: bool = False
    train_support: tuple[int, ...] = ()
    validation_support: tuple[int, ...] = ()
    before: float = 0
    after: float = 0
    p95_before: float = 0
    p95_after: float = 0
    excitation: float = 0
    condition: float = 0
    gain_min: float = 1
    gain_max: float = 1
    coefficients: tuple[float, float] = (0, 0)
    frame_zeropoints: tuple[float, ...] = ()


def _solve(matrix: csr_matrix, value: F64, check: Callable[[], None], sigma: F64) -> F64:
    weights = np.ones(len(value))
    result = np.zeros(matrix.shape[1])
    for _ in range(8):
        check()
        result = lsmr(
            matrix.multiply((np.sqrt(weights) / sigma)[:, None]),
            value * np.sqrt(weights) / sigma,
            atol=1e-10,
            btol=1e-10,
            maxiter=600,
        )[0]
        residual = (matrix @ result - value) / sigma
        scale = max(1.0, float(np.median(np.abs(residual))) * 1.4826)
        weights = np.minimum(1, 1.5 * scale / np.maximum(np.abs(residual), 1e-12))
    return np.asarray(result)


def fit_star_response(
    data: GainObservations,
    frame_count: int,
    *,
    anchor: int = 0,
    check: Callable[[], None] = lambda: None,
) -> GainFit:
    """拟合 log F = 星亮度 + 帧零点 + b r² + c r⁴，整颗恒星独立留出。

    只诊断灰度共享径向响应，最多300帧 / 60000观测；拒绝欠约束、退化、
    留出无收益或增益超出[0.8,1.25]的候选，不把大气消光当作已知镜头平场。
    """
    if not 3 <= frame_count <= 300 or len(data.star) > 60000:
        return GainFit(reason="budget_or_frames")
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    targets: list[float] = []
    validation: list[bool] = []
    row_stars: list[int] = []
    pair_sigma: list[float] = []
    noise_consistent, unstable = 0, 0
    stable = np.isfinite(data.flux).all(axis=1) & (data.flux.min(axis=1) > 0)
    stable &= np.isfinite(data.radius_squared) & (data.snr >= 20)
    stable &= np.isfinite(data.growth) & (data.growth > 0)
    stable &= (data.frame >= 0) & (data.frame < frame_count)
    if data.growth_error is not None:
        stable &= np.isfinite(data.growth_error) & (data.growth_error > 0)
        stable &= data.growth_error / np.maximum(data.growth, 1e-12) <= 0.05
    frame_columns = {f: i for i, f in enumerate(f for f in range(frame_count) if f != anchor)}
    order = np.flatnonzero(stable)
    order = order[np.argsort(data.star[order], kind="stable")]
    groups = np.split(order, np.flatnonzero(np.diff(data.star[order])) + 1)
    neighbors: list[set[int]] = [set() for _ in range(frame_count)]
    support = np.zeros((2, frame_count), dtype=int)
    for group_index, ids in enumerate(groups):
        if group_index % 64 == 0:
            check()
        if len(ids) < 3 or len(np.unique(data.frame[ids])) != len(ids):
            continue
        log_growth = np.log(data.growth[ids])
        legacy_variable = np.ptp(log_growth) > 0.03
        if data.growth_error is None:
            variable = legacy_variable
        else:
            # 1%额外对数RMS与已测噪声合并；p<1%才拒绝孔径一致性。
            variance = (data.growth_error[ids] / data.growth[ids]) ** 2 + 0.01**2
            mean = float(np.average(log_growth, weights=1 / variance))
            statistic = float(np.sum((log_growth - mean) ** 2 / variance))
            variable = float(chi2.sf(statistic, len(ids) - 1)) < 0.01
        if variable:
            unstable += 1
            continue
        noise_consistent += int(legacy_variable)
        star = int(data.star[ids[0]])
        held = (star * 2654435761 % 2**32) % 5 == 0
        support[int(held), data.frame[ids]] += 1
        first = ids[0]
        for other in ids[1:]:
            if not held:
                left, right = int(data.frame[first]), int(data.frame[other])
                neighbors[left].add(right)
                neighbors[right].add(left)
            row = len(targets)
            for item, sign in ((other, 1), (first, -1)):
                frame = int(data.frame[item])
                if frame != anchor:
                    rows.append(row)
                    columns.append(frame_columns[frame])
                    values.append(float(sign))
            for power in (1, 2):
                rows.append(row)
                columns.append(frame_count - 2 + power)
                values.append(
                    float(data.radius_squared[other] ** power - data.radius_squared[first] ** power)
                )
            targets.append(float(np.log(np.mean(data.flux[other]) / np.mean(data.flux[first]))))
            pair_sigma.append(
                float(np.clip(np.hypot(1 / data.snr[other], 1 / data.snr[first]), 0.005, 0.1))
            )
            validation.append(held)
            row_stars.append(int(star))
    heldout = np.asarray(validation, dtype=bool)
    stars = np.asarray(row_stars)
    train_stars = len(np.unique(stars[~heldout]))
    validation_stars = len(np.unique(stars[heldout]))
    result = GainFit(
        train_stars=train_stars,
        validation_stars=validation_stars,
        observations=int(np.sum(stable)),
        noise_consistent_stars=noise_consistent,
        unstable_stars=unstable,
        train_support=tuple(support[0].tolist()),
        validation_support=tuple(support[1].tolist()),
    )
    if train_stars < 80 or validation_stars < 20:
        return result
    connected = {anchor}
    pending = [anchor]
    while pending:
        for other in neighbors[pending.pop()] - connected:
            connected.add(other)
            pending.append(other)
    if len(connected) != frame_count:
        return replace(result, reason="frame_support")
    matrix = csr_matrix((values, (rows, columns)), shape=(len(targets), frame_count + 1))
    train, test = matrix[~heldout], matrix[heldout]
    target = np.asarray(targets)
    sigma = np.asarray(pair_sigma)[~heldout]
    frame_matrix = train[:, : frame_count - 1]
    # 帧零点移除后仍必须有两种独立径向运动，避免把时间变化误认为暗角。
    radial = train[:, -2:].toarray()
    remainder = radial.copy()
    weighted_frames = frame_matrix.multiply((1 / sigma)[:, None])
    for column in range(2):
        remainder[:, column] -= (
            frame_matrix
            @ lsmr(weighted_frames, radial[:, column] / sigma, atol=1e-10, btol=1e-10)[0]
        )
    singular = np.linalg.svd(remainder / sigma[:, None], compute_uv=False) / np.linalg.norm(
        1 / sigma
    )
    excitation = float(singular[-1])
    condition = float(singular[0] / max(singular[-1], 1e-12))
    if excitation < 0.005 or condition > 50:
        return replace(
            result, reason="radial_degenerate", excitation=excitation, condition=condition
        )
    baseline = _solve(frame_matrix, target[~heldout], check, sigma)
    candidate = _solve(train, target[~heldout], check, sigma)
    before = np.abs(test[:, : frame_count - 1] @ baseline - target[heldout])
    after = np.abs(test @ candidate - target[heldout])
    median_before, median_after = float(np.median(before)), float(np.median(after))
    p95_before, p95_after = float(np.quantile(before, 0.95)), float(np.quantile(after, 0.95))
    zeropoints = np.zeros(frame_count)
    for frame, column in frame_columns.items():
        zeropoints[frame] = candidate[column]
    b, c = candidate[-2:]
    radii = [0.0, 1.0]
    if abs(c) > 1e-12 and 0 < -b / (2 * c) < 1:
        radii.append(float(-b / (2 * c)))
    log_gains = -zeropoints[:, None] - b * np.asarray(radii) - c * np.asarray(radii) ** 2
    gain_min, gain_max = (
        float(np.exp(np.clip(log_gains.min(), -50, 50))),
        float(np.exp(np.clip(log_gains.max(), -50, 50))),
    )
    reason = "passed"
    # 每帧必须在训练与留出中连通；留出任一帧显著退化即拒绝。
    for column in frame_columns.values():
        touched_train = np.asarray(abs(train[:, column]).sum(axis=1)).ravel() > 0
        touched_test = np.asarray(abs(test[:, column]).sum(axis=1)).ravel() > 0
        if np.sum(touched_train) < 15 or np.sum(touched_test) < 8:
            reason = "frame_support"
        elif np.median(after[touched_test]) > np.median(before[touched_test]) * 1.05 + 0.003:
            reason = "frame_regression"
    if (
        median_after > median_before * 0.85
        or median_before - median_after < 0.005
        or p95_after > p95_before * 1.05 + 0.003
    ):
        reason = "validation_failed"
    if gain_min < 0.8 or gain_max > 1.25:
        reason = "gain_limit"
    if np.min(support[0]) < 15 or np.min(support[1]) < 8:
        reason = "frame_support"
    return replace(
        result,
        accepted=reason == "passed",
        fitted=True,
        reason=reason,
        before=median_before,
        after=median_after,
        p95_before=p95_before,
        p95_after=p95_after,
        excitation=excitation,
        condition=condition,
        gain_min=gain_min,
        gain_max=gain_max,
        coefficients=(float(b), float(c)),
        frame_zeropoints=tuple(zeropoints.tolist()),
    )
