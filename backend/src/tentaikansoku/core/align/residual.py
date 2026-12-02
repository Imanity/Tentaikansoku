"""有留出验证的平滑局部残差场；不改变全局相机模型。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_matrix, csr_matrix, eye, vstack
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree

from tentaikansoku.core.errors import InvalidInputError

Float64Array = npt.NDArray[np.float64]
_NX, _NY = 13, 9
_MAX_OFFSET = 3.0


@dataclass(frozen=True)
class ResidualGrid:
    """基准坐标中的修正量，``offsets: (ny, nx, 2) float64``，单位为像素。"""

    width: int
    height: int
    offsets: Float64Array

    def __post_init__(self) -> None:
        a = self.offsets
        if (
            self.width < 2
            or self.height < 2
            or a.ndim != 3
            or a.shape[-1] != 2
            or min(a.shape[:2]) < 2
            or not np.isfinite(a).all()
            or np.linalg.norm(a, axis=2).max() > 3.000001
        ):
            raise InvalidInputError("残差网格必须为不超过 3px 的有限二维修正")
        if _slope(a, self.width, self.height) > 0.15:
            raise InvalidInputError("残差网格梯度过大，不能保证可逆")

    def evaluate(self, x: npt.ArrayLike, y: npt.ArrayLike) -> tuple[Float64Array, Float64Array]:
        """双线性取样；画面外一格内淡出，远处为零，避免外推。"""
        xs, ys = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        finite = np.isfinite(xs) & np.isfinite(ys)
        xs, ys = np.where(finite, xs, 0), np.where(finite, ys, 0)
        ny, nx = self.offsets.shape[:2]
        tx = np.clip(xs / (self.width - 1) * (nx - 1), 0, nx - 1)
        ty = np.clip(ys / (self.height - 1) * (ny - 1), 0, ny - 1)
        i = np.minimum(tx.astype(np.intp), nx - 2)
        j = np.minimum(ty.astype(np.intp), ny - 2)
        u, v = tx - i, ty - j
        value = (
            self.offsets[j, i] * ((1 - u) * (1 - v))[..., None]
            + self.offsets[j, i + 1] * (u * (1 - v))[..., None]
            + self.offsets[j + 1, i] * ((1 - u) * v)[..., None]
            + self.offsets[j + 1, i + 1] * (u * v)[..., None]
        )
        margin = max(self.width / (nx - 1), self.height / (ny - 1))
        fade = np.clip(
            np.minimum.reduce(
                [
                    xs + margin,
                    self.width - 1 + margin - xs,
                    ys + margin,
                    self.height - 1 + margin - ys,
                ]
            )
            / margin,
            0,
            1,
        )
        fade *= finite
        return value[..., 0] * fade, value[..., 1] * fade


@dataclass(frozen=True)
class ResidualFit:
    grid: ResidualGrid
    validation_before: float
    validation_after: float
    validation_stars: int


def _slope(offsets: Float64Array, width: int, height: int) -> float:
    ny, nx = offsets.shape[:2]
    return float(
        max(
            float(np.linalg.norm(np.diff(offsets, axis=1), axis=2).max())
            / ((width - 1) / (nx - 1)),
            float(np.linalg.norm(np.diff(offsets, axis=0), axis=2).max())
            / ((height - 1) / (ny - 1)),
        )
    )


def _design(xy: Float64Array, width: int, height: int) -> csr_matrix:
    x = np.clip(xy[:, 0] / (width - 1) * (_NX - 1), 0, _NX - 1)
    y = np.clip(xy[:, 1] / (height - 1) * (_NY - 1), 0, _NY - 1)
    i, j = np.minimum(x.astype(int), _NX - 2), np.minimum(y.astype(int), _NY - 2)
    u, v = x - i, y - j
    return coo_matrix(
        (
            np.column_stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v]).ravel(),
            (
                np.repeat(np.arange(len(xy)), 4),
                np.column_stack(
                    [j * _NX + i, j * _NX + i + 1, (j + 1) * _NX + i, (j + 1) * _NX + i + 1]
                ).ravel(),
            ),
        ),
        shape=(len(xy), _NX * _NY),
    ).tocsr()


def _regularizer() -> csr_matrix:
    lap = np.zeros((_NX * _NY, _NX * _NY))
    for j in range(_NY):
        for i in range(_NX):
            near = [
                (a, b)
                for a, b in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
                if 0 <= a < _NX and 0 <= b < _NY
            ]
            lap[j * _NX + i, j * _NX + i] = 1
            for a, b in near:
                lap[j * _NX + i, b * _NX + a] = -1 / len(near)
    return vstack([csr_matrix(lap) * 2, eye(_NX * _NY) * 0.1]).tocsr()


def _fit(xy: Float64Array, delta: Float64Array, width: int, height: int) -> ResidualGrid:
    a, reg = _design(xy, width, height), _regularizer()
    weights = np.ones(len(xy))
    values = np.zeros((_NX * _NY, 2))
    for _ in range(3):
        w = np.sqrt(weights)
        system = vstack([a.multiply(w[:, None]), reg]).tocsr()
        values = np.column_stack(
            [
                lsqr(system, np.r_[delta[:, k] * w, np.zeros(reg.shape[0])], atol=1e-8, btol=1e-8)[
                    0
                ]
                for k in range(2)
            ]
        )
        error = np.linalg.norm(delta - a @ values, axis=1)
        weights = np.minimum(1, 0.35 / np.maximum(error, 1e-9))
    # 无邻近匹配支持的节点向零收缩，地景 / 无共同天区不任意外推。
    gx, gy = np.meshgrid(np.linspace(0, width - 1, _NX), np.linspace(0, height - 1, _NY))
    distance = cKDTree(xy).query(np.c_[gx.ravel(), gy.ravel()])[0]
    spacing = max(width / (_NX - 1), height / (_NY - 1))
    values *= np.clip(2 - distance / spacing, 0, 1)[:, None]
    norm = np.linalg.norm(values, axis=1)
    values *= np.minimum(1, _MAX_OFFSET / np.maximum(norm, 1e-9))[:, None]
    offsets = values.reshape(_NY, _NX, 2)
    offsets *= min(1, 0.1 / max(_slope(offsets, width, height), 1e-9))
    return ResidualGrid(width, height, offsets)


def fit_residual_grid(
    predicted: Float64Array, reference: Float64Array, width: int, height: int
) -> ResidualFit | None:
    """用 ``(N,2) float64`` 匹配点拟合小位移；独立留出集没有改善则返回 None。

    三分之一点仅用于验证；至少 200 对、六个空间分区。相邻帧原误差已很小时不拟合。
    修正节点最大 3px，正则化抑制稀疏区抖动；不把训练误差作为验收指标。
    """
    if (
        width < 2
        or height < 2
        or predicted.shape != reference.shape
        or predicted.ndim != 2
        or predicted.shape[1] != 2
    ):
        return None
    good = np.isfinite(predicted).all(axis=1) & np.isfinite(reference).all(axis=1)
    good &= np.linalg.norm(reference - predicted, axis=1) < 3
    good &= (predicted[:, 0] >= 0) & (predicted[:, 0] < width)
    good &= (predicted[:, 1] >= 0) & (predicted[:, 1] < height)
    q, delta = predicted[good], (reference - predicted)[good]
    if len(q) < 200:
        return None
    cells = np.minimum((q / [width, height] * [4, 3]).astype(int), [3, 2])
    if len(np.unique(cells, axis=0)) < 6:
        return None
    # 星表按亮度排序；分散留出，避免只留最暗星作验证。
    test = np.arange(len(q)) % 3 == 0
    before = float(np.median(np.linalg.norm(delta[test], axis=1)))
    if before < 0.15:
        return None
    grid = _fit(q[~test], delta[~test], width, height)
    dx, dy = grid.evaluate(q[test, 0], q[test, 1])
    remaining = delta[test] - np.c_[dx, dy]
    after = float(np.median(np.linalg.norm(remaining, axis=1)))
    if after > min(before * 0.9, before - 0.03):
        return None
    # 大分区至少有十颗留出星时，不能以改善中央为代价显著损害边角。
    for cell in np.unique(cells[test], axis=0):
        mask = np.all(cells[test] == cell, axis=1)
        if mask.sum() < 10:
            continue
        old = float(np.median(np.linalg.norm(delta[test][mask], axis=1)))
        new = float(np.median(np.linalg.norm(remaining[mask], axis=1)))
        if new > old * 1.1 + 0.03:
            return None
    # 保留训练集拟合，留出指标始终对应实际应用的网格。
    return ResidualFit(grid, before, after, int(test.sum()))
