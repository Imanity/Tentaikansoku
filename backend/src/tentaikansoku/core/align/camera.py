"""相机模型：针孔 + 径向畸变（algorithms.md §6.2）。

坐标约定：像素中心为整数坐标，``(x, y)``；相机坐标系 x 向右、y 向下、z 朝前。
归一化坐标 ``(xn, yn) = (X/Z, Y/Z)``；
畸变 ``(xd, yd) = (xn, yn)·(1 + k1·r² + k2·r⁴)``，其中 ``r² = xn² + yn²``。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

Float64Array = npt.NDArray[np.float64]

FULL_FRAME_DIAGONAL_MM = math.hypot(36.0, 24.0)
_UNDISTORT_ITERATIONS = 30


@dataclass(frozen=True)
class CameraModel:
    width: int
    height: int
    focal_px: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0

    @classmethod
    def from_focal_35mm(
        cls, width: int, height: int, focal_35mm: float, *, k1: float = 0.0, k2: float = 0.0
    ) -> CameraModel:
        """由 35mm 等效焦距估计像素焦距（按对角线换算），主点取画面中心。"""
        focal_px = focal_35mm * math.hypot(width, height) / FULL_FRAME_DIAGONAL_MM
        return cls(width, height, focal_px, (width - 1) / 2.0, (height - 1) / 2.0, k1, k2)

    @property
    def focal_35mm(self) -> float:
        return self.focal_px * FULL_FRAME_DIAGONAL_MM / math.hypot(self.width, self.height)

    def with_intrinsics(self, focal_px: float, k1: float, k2: float) -> CameraModel:
        return replace(self, focal_px=focal_px, k1=k1, k2=k2)

    # ---------------------------------------------------------------- 畸变
    def _factor(self, r2: Float64Array) -> Float64Array:
        return 1.0 + self.k1 * r2 + self.k2 * r2 * r2

    @property
    def max_r2(self) -> float:
        """畸变多项式保持单调的最大 ``r²``（没有折返时为 inf）。

        径向映射 ``r·(1 + k1·r² + k2·r⁴)`` 的导数 ``1 + 3·k1·u + 5·k2·u²``（``u = r²``）
        第一次变为 0 处开始折返：例如桶形畸变（k1 < 0）下，远在视场外的方向会被映射回画面内。
        """
        a, b = 5.0 * self.k2, 3.0 * self.k1
        if a == 0.0:
            return -1.0 / b if b < 0.0 else math.inf
        disc = b * b - 4.0 * a
        if disc < 0.0:
            return math.inf
        sq = math.sqrt(disc)
        roots = [u for u in ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)) if u > 0.0]
        return min(roots) if roots else math.inf

    def distort(self, xn: Float64Array, yn: Float64Array) -> tuple[Float64Array, Float64Array]:
        s = self._factor(xn * xn + yn * yn)
        return xn * s, yn * s

    def undistort(self, xd: Float64Array, yd: Float64Array) -> tuple[Float64Array, Float64Array]:
        """畸变的逆（不动点迭代；对常见的小 k1 / k2 收敛很快）。"""
        if self.k1 == 0.0 and self.k2 == 0.0:
            return xd, yd
        xn, yn = xd.copy(), yd.copy()
        for _ in range(_UNDISTORT_ITERATIONS):
            s = self._factor(xn * xn + yn * yn)
            xn, yn = xd / s, yd / s
        return xn, yn

    # ---------------------------------------------------------------- 投影
    def pixel_to_ray(self, x: npt.ArrayLike, y: npt.ArrayLike) -> Float64Array:
        """像素 → 单位方向向量，形状 ``(N, 3)``。"""
        xd = (np.asarray(x, dtype=np.float64) - self.cx) / self.focal_px
        yd = (np.asarray(y, dtype=np.float64) - self.cy) / self.focal_px
        xn, yn = self.undistort(xd.ravel(), yd.ravel())
        rays = np.stack([xn, yn, np.ones_like(xn)], axis=1)
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        return rays

    def ray_to_pixel(self, rays: Float64Array) -> tuple[Float64Array, Float64Array]:
        """方向向量 ``(N, 3)`` → 像素。

        位于相机后方（z ≤ 0）或超出畸变模型单调范围（见 :attr:`max_r2`）的点返回 NaN。
        """
        z = rays[:, 2]
        safe = np.where(z > 1e-9, z, np.nan)
        xn, yn = rays[:, 0] / safe, rays[:, 1] / safe
        limit = self.max_r2
        if math.isfinite(limit):
            folded = xn * xn + yn * yn >= limit
            xn, yn = np.where(folded, np.nan, xn), np.where(folded, np.nan, yn)
        xd, yd = self.distort(xn, yn)
        return xd * self.focal_px + self.cx, yd * self.focal_px + self.cy


def rotation_matrix(axis: npt.ArrayLike, angle: float) -> Float64Array:
    """绕单位轴 ``axis`` 旋转 ``angle`` 弧度（右手定则）的 3×3 矩阵（Rodrigues 公式）。"""
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    r: Float64Array = np.eye(3) + math.sin(angle) * kx + (1.0 - math.cos(angle)) * (kx @ kx)
    return r
