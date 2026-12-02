"""帧 → 基准帧的几何变换（algorithms.md §6.5）。

方向约定：``to_reference`` 把**当前帧像素**映射到**基准帧像素**；``from_reference`` 为其逆，
重采样（逆映射）时使用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.align.residual import ResidualGrid

Float64Array = npt.NDArray[np.float64]


class Transform(Protocol):
    def to_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[Float64Array, Float64Array]: ...

    def from_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[Float64Array, Float64Array]: ...


def _apply_h(
    h: Float64Array, x: npt.ArrayLike, y: npt.ArrayLike
) -> tuple[Float64Array, Float64Array]:
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    w = h[2, 0] * xs + h[2, 1] * ys + h[2, 2]
    xr = (h[0, 0] * xs + h[0, 1] * ys + h[0, 2]) / w
    yr = (h[1, 0] * xs + h[1, 1] * ys + h[1, 2]) / w
    return xr, yr


@dataclass(frozen=True)
class HomographyTransform:
    """平面单应：``p_ref ~ H · p``。"""

    h: Float64Array

    def to_reference(self, x: npt.ArrayLike, y: npt.ArrayLike) -> tuple[Float64Array, Float64Array]:
        return _apply_h(self.h, x, y)

    def from_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[Float64Array, Float64Array]:
        return _apply_h(np.linalg.inv(self.h), x, y)


@dataclass(frozen=True)
class RotationTransform:
    """固定机位的天球旋转：方向向量 ``v_ref = R · v``，相机内参（含畸变）全序列共享。"""

    camera: CameraModel
    r: Float64Array

    def to_reference(self, x: npt.ArrayLike, y: npt.ArrayLike) -> tuple[Float64Array, Float64Array]:
        shape = np.shape(x)
        rays = self.camera.pixel_to_ray(x, y) @ self.r.T
        xr, yr = self.camera.ray_to_pixel(rays)
        return xr.reshape(shape), yr.reshape(shape)

    def from_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[Float64Array, Float64Array]:
        shape = np.shape(x)
        rays = self.camera.pixel_to_ray(x, y) @ self.r  # 左乘 Rᵀ
        xs, ys = self.camera.ray_to_pixel(rays)
        return xs.reshape(shape), ys.reshape(shape)


IDENTITY = HomographyTransform(np.eye(3))


@dataclass(frozen=True)
class ResidualTransform:
    """全局变换之后，在基准坐标中施加小幅平滑修正。"""

    base: Transform
    grid: ResidualGrid

    def to_reference(self, x: npt.ArrayLike, y: npt.ArrayLike) -> tuple[Float64Array, Float64Array]:
        qx, qy = self.base.to_reference(x, y)
        dx, dy = self.grid.evaluate(qx, qy)
        return qx + dx, qy + dy

    def from_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[Float64Array, Float64Array]:
        tx, ty = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        qx, qy = tx, ty
        for _ in range(6):
            dx, dy = self.grid.evaluate(qx, qy)
            qx, qy = tx - dx, ty - dy
        return self.base.from_reference(qx, qy)


@dataclass(frozen=True)
class RelativeTransform:
    """带局部修正的相对变换；没有共同基准视场时退回直接组合全局变换。"""

    target: Transform
    source: Transform
    fallback: Transform

    def to_reference(self, x: npt.ArrayLike, y: npt.ArrayLike) -> tuple[Float64Array, Float64Array]:
        xs, ys = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        qx, qy = self.source.to_reference(xs, ys)
        # 从基准投影往返必须一致。旋转越过投影平面时，有限像素坐标会丢失射线半球信息。
        bx, by = self.source.from_reference(qx, qy)
        valid = np.isfinite(qx) & np.isfinite(qy) & (np.hypot(bx - xs, by - ys) < 1e-3)
        fx, fy = self.fallback.to_reference(xs, ys)
        if not valid.any():
            return fx, fy
        rx, ry = self.target.from_reference(qx[valid], qy[valid])
        fx, fy = fx.copy(), fy.copy()
        fx[valid], fy[valid] = rx, ry
        return fx, fy

    def from_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[Float64Array, Float64Array]:
        return RelativeTransform(
            self.source, self.target, _InverseTransform(self.fallback)
        ).to_reference(x, y)


@dataclass(frozen=True)
class _InverseTransform:
    base: Transform

    def to_reference(self, x: npt.ArrayLike, y: npt.ArrayLike) -> tuple[Float64Array, Float64Array]:
        return self.base.from_reference(x, y)

    def from_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[Float64Array, Float64Array]:
        return self.base.to_reference(x, y)


class ScaledTransform:
    """把全分辨率坐标下的变换用于缩放后的图像（如代理图）：坐标按像素中心换算。"""

    def __init__(self, transform: Transform, scale: float) -> None:
        self._t = transform
        self._s = scale

    def _to_full(self, v: npt.ArrayLike) -> Float64Array:
        return (np.asarray(v, dtype=np.float64) + 0.5) / self._s - 0.5

    def _to_scaled(self, v: Float64Array) -> Float64Array:
        return (v + 0.5) * self._s - 0.5

    def to_reference(self, x: npt.ArrayLike, y: npt.ArrayLike) -> tuple[Float64Array, Float64Array]:
        rx, ry = self._t.to_reference(self._to_full(x), self._to_full(y))
        return self._to_scaled(rx), self._to_scaled(ry)

    def from_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[Float64Array, Float64Array]:
        fx, fy = self._t.from_reference(self._to_full(x), self._to_full(y))
        return self._to_scaled(fx), self._to_scaled(fy)


def transform_matrix(transform: HomographyTransform | RotationTransform) -> Float64Array:
    """变换的 3×3 矩阵：单应 H 或旋转 R（序列化用）。"""
    return transform.h if isinstance(transform, HomographyTransform) else transform.r


def relative_transform(
    target: HomographyTransform | RotationTransform | Transform,
    source: HomographyTransform | RotationTransform | Transform,
) -> Transform:
    """把 ``source`` 帧像素映射到 ``target`` 帧像素的变换（以 ``target`` 帧为「基准」）。

    两帧都以同一基准帧描述：旋转直接相乘（``v_t = R_tᵀ · R_s · v_s``），单应 ``H_t⁻¹ · H_s``。
    不经过基准帧的像素坐标：整夜序列中两帧都可能指向基准帧画面以外的天区。
    """
    if isinstance(target, ResidualTransform) or isinstance(source, ResidualTransform):
        target_base = target.base if isinstance(target, ResidualTransform) else target
        source_base = source.base if isinstance(source, ResidualTransform) else source
        return RelativeTransform(target, source, relative_transform(target_base, source_base))
    if isinstance(target, RotationTransform) and isinstance(source, RotationTransform):
        return RotationTransform(target.camera, target.r.T @ source.r)
    if isinstance(target, HomographyTransform) and isinstance(source, HomographyTransform):
        return HomographyTransform(np.linalg.inv(target.h) @ source.h)
    raise TypeError("两帧的变换模型不同，无法组合")
