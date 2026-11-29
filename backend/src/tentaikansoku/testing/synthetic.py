"""合成星场数据生成器（v0）。

为算法单元测试、性能基准与演示提供**带真值**的数据：随机星场 + 绕某点的整体旋转
+ 背景梯度 + 噪声。坐标约定：像素中心为整数，``(x, y)`` 顺序。

后续版本将加入镜头畸变、极轴旋转、地景、流星 / 飞机 / 卫星
（见 docs/design/algorithms.md §14）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

Float64Array = npt.NDArray[np.float64]
Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True)
class StarField:
    """参考坐标系下的星点。``flux`` 为总通量（渲染后该星所有像素值之和）。"""

    x: Float64Array
    y: Float64Array
    flux: Float64Array

    def __len__(self) -> int:
        return int(self.x.size)


@dataclass(frozen=True)
class RenderOptions:
    """单帧渲染参数（线性值，图像满量程为 1.0）。"""

    psf_sigma: float = 1.2
    background: float = 0.05
    gradient: float = 0.03
    read_noise: float = 0.01
    shot_noise: float = 0.002
    noiseless: bool = False


@dataclass(frozen=True)
class SequenceSpec:
    """一段合成序列的完整描述（可 pickle，便于在工作进程中按帧重建）。"""

    width: int
    height: int
    n_stars: int = 800
    rotation_deg_per_frame: float = 0.0
    center_x: float | None = None
    center_y: float | None = None
    seed: int = 0
    render: RenderOptions = RenderOptions()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SequenceSpec:
        """从 :func:`dataclasses.asdict` 的结果重建（不修改输入）。"""
        fields = {k: v for k, v in data.items() if k != "render"}
        return cls(**fields, render=RenderOptions(**data.get("render", {})))

    @property
    def center(self) -> tuple[float, float]:
        cx = self.center_x if self.center_x is not None else (self.width - 1) / 2.0
        cy = self.center_y if self.center_y is not None else (self.height - 1) / 2.0
        return cx, cy


@dataclass(frozen=True)
class FrameTruth:
    """单帧真值。``transform`` 为 2×3 仿射矩阵，把参考坐标映射到本帧坐标。"""

    index: int
    transform: Float64Array


def random_starfield(
    width: int,
    height: int,
    n_stars: int,
    *,
    rng: np.random.Generator,
    flux_min: float = 0.2,
    flux_max: float = 30.0,
    power: float = 1.8,
    cover_rotation: bool = True,
) -> StarField:
    """生成随机星场，通量服从幂律分布 ``p(f) ∝ f^-power``（暗星多、亮星少）。

    Args:
        cover_rotation: 为 True 时星点撒在以画面中心为圆心、半对角线为半径的外接正方形内，
            保证画面绕中心旋转后仍被星点覆盖。
    """
    a = 1.0 - power
    u = rng.random(n_stars)
    flux = (flux_min**a + u * (flux_max**a - flux_min**a)) ** (1.0 / a)

    if cover_rotation:
        half_diag = math.hypot(width, height) / 2.0
        cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
        x = rng.uniform(cx - half_diag, cx + half_diag, n_stars)
        y = rng.uniform(cy - half_diag, cy + half_diag, n_stars)
    else:
        x = rng.uniform(0, width - 1, n_stars)
        y = rng.uniform(0, height - 1, n_stars)
    return StarField(x=x, y=y, flux=flux)


def rotation_about(cx: float, cy: float, angle_rad: float) -> Float64Array:
    """绕 ``(cx, cy)`` 旋转 ``angle_rad`` 的 2×3 仿射矩阵（图像坐标系，y 向下）。"""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [[c, -s, cx - c * cx + s * cy], [s, c, cy - s * cx - c * cy]],
        dtype=np.float64,
    )


def apply_affine(
    matrix: Float64Array, x: Float64Array, y: Float64Array
) -> tuple[Float64Array, Float64Array]:
    """对坐标数组应用 2×3 仿射变换。"""
    xs = matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]
    ys = matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]
    return xs, ys


def render_frame(
    field: StarField,
    width: int,
    height: int,
    *,
    transform: Float64Array | None = None,
    options: RenderOptions = RenderOptions(),
    rng: np.random.Generator | None = None,
) -> Float32Array:
    """渲染单帧 ``(H, W)`` float32 线性图像，取值裁剪到 [0, 1]。

    星点先按亚像素位置双线性分配通量，再与高斯 PSF 卷积——两步都保持一阶矩，
    因此渲染后星点质心与真值位置一致。
    """
    x, y = (field.x, field.y) if transform is None else apply_affine(transform, field.x, field.y)
    inside = (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
    x, y, flux = x[inside], y[inside], field.flux[inside]

    img: Float64Array = np.zeros((height, width), dtype=np.float64)
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    fx, fy = x - x0, y - y0
    np.add.at(img, (y0, x0), flux * (1 - fx) * (1 - fy))
    np.add.at(img, (y0, x0 + 1), flux * fx * (1 - fy))
    np.add.at(img, (y0 + 1, x0), flux * (1 - fx) * fy)
    np.add.at(img, (y0 + 1, x0 + 1), flux * fx * fy)
    img = np.asarray(
        cv2.GaussianBlur(img, ksize=(0, 0), sigmaX=options.psf_sigma), dtype=np.float64
    )

    # 背景：底部（靠近地平线）更亮的线性梯度
    ramp = np.linspace(0.0, 1.0, height, dtype=np.float64)[:, None]
    img += options.background + options.gradient * ramp

    if not options.noiseless:
        rng = rng if rng is not None else np.random.default_rng()
        variance = options.read_noise**2 + options.shot_noise * np.clip(img, 0.0, None)
        img += rng.standard_normal(img.shape) * np.sqrt(variance)

    return np.clip(img, 0.0, 1.0).astype(np.float32)


def sequence_frame(index: int, spec: SequenceSpec) -> tuple[Float32Array, FrameTruth]:
    """按序列描述确定性地生成第 ``index`` 帧及其真值（同参数同结果）。"""
    field = random_starfield(
        spec.width, spec.height, spec.n_stars, rng=np.random.default_rng(spec.seed)
    )
    cx, cy = spec.center
    transform = rotation_about(cx, cy, math.radians(spec.rotation_deg_per_frame * index))
    noise_rng = np.random.default_rng([spec.seed, index + 1])
    frame = render_frame(
        field, spec.width, spec.height, transform=transform, options=spec.render, rng=noise_rng
    )
    return frame, FrameTruth(index=index, transform=transform)


def starfield_of(spec: SequenceSpec) -> StarField:
    """返回序列在参考坐标系下的星场真值。"""
    return random_starfield(
        spec.width, spec.height, spec.n_stars, rng=np.random.default_rng(spec.seed)
    )
