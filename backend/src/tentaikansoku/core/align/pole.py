"""固定机位长序列的对齐先验：天球绕天极匀速转动（algorithms.md §6.6）。

固定机位下，每帧到基准帧的旋转 ``v_ref = R · v`` 都绕同一根轴（天极在基准相机坐标中的方向），
转角与拍摄时间差成正比（恒星日速率）：``R(Δt) = exp([a]× · Δt)``，``a`` = 轴 × 角速度。
由已对齐帧的旋转向量 ``ω_i = log R_i`` 线性拟合 ``a``（``ω_i ≈ a · Δt_i``），就能按拍摄时间预测
任意一帧的旋转，再在预测位置附近与基准帧的星点做最近邻匹配。

三角形不变量匹配在广角画面转过 7° 以上就失效（投影变形使局部三角形不再相似，实测 30 分钟外的
帧全部失败）；预测 + 最近邻不受转角影响，只要两帧还有共同的天区。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.align.models import PointPairs, fit_rotation
from tentaikansoku.core.align.transform import RotationTransform, Transform

Float64Array = npt.NDArray[np.float64]

SIDEREAL_RATE = 2.0 * math.pi / 86164.0905
"""恒星日角速度（弧度 / 秒）。"""
_MIN_ANGLE = math.radians(0.2)  # 已对齐帧中最大转角至少这么大，转轴才估得准
_RATE_RANGE = (0.5, 1.5)  # 拟合的角速度应在恒星日速率的这个倍数范围内（否则不是固定机位）
_MIN_PAIRS = 6
_AGREE_ABS = 2e-3  # 一致性投票：旋转向量误差容差（弧度，约 0.1°）
_AGREE_REL = 0.03  # 加上转角的这个比例（短时间外推到长时间的相对误差）


@dataclass(frozen=True)
class PoleModel:
    """``a`` = 天极方向 × 角速度（弧度 / 秒），基准相机坐标。"""

    a: Float64Array

    @property
    def rate(self) -> float:
        return float(np.linalg.norm(self.a))

    @property
    def axis(self) -> Float64Array:
        out: Float64Array = self.a / max(self.rate, 1e-18)
        return out

    def rotation(self, dt: float) -> Float64Array:
        """拍摄时间比基准帧晚 ``dt`` 秒的帧的预测旋转 ``R``（``v_ref = R · v``）。"""
        out: Float64Array = Rotation.from_rotvec(self.a * dt).as_matrix()
        return out


def fit_pole(rotations: Sequence[npt.ArrayLike], dts: Sequence[float]) -> PoleModel | None:
    """由已对齐帧的旋转与时间差拟合天极。

    远离基准帧的帧，三角形初配偶尔会整组配错，给出离谱的旋转。所以先做一致性投票：每帧给出一个
    假设 ``a_i = ω_i / Δt_i``，选与之相符的帧最多的假设（同票时取时间跨度大的，外推更准），
    再只用这些帧做过原点的线性最小二乘。

    Returns:
        转角太小（转轴估不准）或角速度与恒星日速率相差太远（不是固定机位）时返回 ``None``。
    """
    if not rotations:
        return None
    omega = Rotation.from_matrix(
        np.stack([np.asarray(r, dtype=np.float64) for r in rotations])
    ).as_rotvec()
    t = np.asarray(dts, dtype=np.float64)
    angles = np.linalg.norm(omega, axis=1)
    if float(np.max(angles)) < _MIN_ANGLE:
        return None
    usable = np.flatnonzero(np.abs(t) > 1.0)
    best_score, inliers = -1.0, np.zeros(len(t), dtype=bool)
    for i in usable:
        hypothesis = omega[i] / t[i]
        error = np.linalg.norm(omega - np.outer(t, hypothesis), axis=1)
        agree = error <= _AGREE_ABS + _AGREE_REL * angles
        score = float(agree.sum()) + float(np.abs(t[agree]).sum()) / (1.0 + np.abs(t).sum())
        if score > best_score:
            best_score, inliers = score, agree
    if not inliers.any():
        return None
    tt = t[inliers]
    denom = float(np.sum(tt * tt))
    if denom <= 0:
        return None
    a = (omega[inliers] * tt[:, None]).sum(axis=0) / denom
    pole = PoleModel(a)
    lo, hi = _RATE_RANGE
    if not lo * SIDEREAL_RATE <= pole.rate <= hi * SIDEREAL_RATE:
        return None
    return pole


def nearest_pairs(
    transform: Transform, frame_xy: Float64Array, ref_xy: Float64Array, *, radius: float
) -> PointPairs:
    """把帧星点按 ``transform`` 映射到基准帧，在半径内取互为唯一的最近邻。"""
    empty = PointPairs(np.zeros((0, 2)), np.zeros((0, 2)))
    if len(frame_xy) == 0 or len(ref_xy) == 0:
        return empty
    px, py = transform.to_reference(frame_xy[:, 0], frame_xy[:, 1])
    proj = np.stack([px, py], axis=1)
    finite = np.all(np.isfinite(proj), axis=1)
    if not finite.any():
        return empty
    tree = cKDTree(ref_xy)
    dist = np.full(len(proj), np.inf)
    idx = np.full(len(proj), len(ref_xy))
    dist[finite], idx[finite] = tree.query(proj[finite], distance_upper_bound=radius)
    ok = np.isfinite(dist)
    src, dst, d = np.flatnonzero(ok), idx[ok], dist[ok]
    order = np.argsort(d)
    _, first = np.unique(dst[order], return_index=True)
    keep = order[first]
    return PointPairs(frame_xy[src[keep]], ref_xy[dst[keep]])


def match_predicted(
    camera: CameraModel,
    rotation: npt.ArrayLike,
    frame_xy: Float64Array,
    ref_xy: Float64Array,
    *,
    radius: float,
    refine_radius: float,
) -> PointPairs | None:
    """从预测的旋转出发与基准帧星点配对：大半径找初配，逐步收紧半径重新拟合旋转。"""
    transform: RotationTransform = RotationTransform(camera, np.asarray(rotation, dtype=np.float64))
    pairs = nearest_pairs(transform, frame_xy, ref_xy, radius=radius)
    for r in (max(refine_radius, radius / 3.0), refine_radius):
        if len(pairs.frame) < _MIN_PAIRS:
            return None
        transform = fit_rotation(camera, pairs)
        pairs = nearest_pairs(transform, frame_xy, ref_xy, radius=r)
    return pairs if len(pairs.frame) >= _MIN_PAIRS else None
