"""合成星场数据生成器。

为算法单元测试、性能基准与演示提供**带真值**的数据。坐标约定：像素中心为整数，``(x, y)`` 顺序。

- v0：平面随机星场 + 绕某点的整体旋转 + 背景梯度 + 噪声（:func:`sequence_frame`）。
- v1（M2）：天球星场 + 绕极轴的周日旋转 + 广角相机（焦距、径向畸变）+ 静止地景与地平线
  （:class:`SkySpec` / :func:`sky_frame`），真值为每帧的三维旋转。
- Bayer CFA 序列（M3）：移动的星 + 静止的点光源 + 热 / 暖 / 暗像素 + 散粒与读出噪声
  （:class:`CfaSpec` / :func:`cfa_sequence`），真值为坏点坐标，用于热像素检测。

后续加入流星 / 飞机 / 卫星、大气折射（见 docs/design/algorithms.md §14）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.align.camera import CameraModel, rotation_matrix

Float64Array = npt.NDArray[np.float64]
Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True)
class SharedBackgroundScene:
    """共享相机背景真值：共同天球点、各帧位置 / 观测与纯天空。"""

    world: Float64Array
    xy: tuple[Float32Array, ...]
    observed: tuple[Float32Array, ...]
    sky: Float32Array
    validation: npt.NDArray[np.bool_]


def shared_background_scene(seed: int = 219, samples: int = 1500) -> SharedBackgroundScene:
    """生成含弥漫银河、RGB背景、逐帧偏移与噪声的5帧共同天区样本。

    天球方向(N,3) float64；位置(N,2)、RGB观测 / 天空(N,3) float32。
    直接以多项式构造背景真值，不调用待验证的背景拟合 / 求值函数。
    """
    rng = np.random.default_rng(seed)
    camera = CameraModel.from_focal_35mm(640, 426, 14)
    uv = rng.uniform([90, 70], [550, 356], (samples, 2))
    world = camera.pixel_to_ray(uv[:, 0], uv[:, 1])
    positions = []
    for angle in np.linspace(-0.3, 0.3, 5):
        x, y = camera.ray_to_pixel(world @ rotation_matrix([-0.4, 0.8, 0.3], float(angle)))
        positions.append(np.column_stack((2 * (x + 0.5) / 640 - 1, 2 * (y + 0.5) / 426 - 1)))
    valid = np.logical_and.reduce([np.max(np.abs(xy), axis=1) < 0.98 for xy in positions])
    world = world[valid]
    longitude = np.arctan2(world[:, 0], world[:, 2])
    latitude = np.arctan2(-world[:, 1], np.hypot(world[:, 0], world[:, 2]))
    sky = 0.02 + 0.025 * np.exp(
        -(((longitude - 0.12) / 0.22) ** 2) - ((latitude + 0.08) / 0.45) ** 2
    )
    sky_rgb = np.column_stack((sky * 0.8, sky, sky * 1.2)).astype(np.float32)
    normalized = [xy[valid].astype(np.float32) for xy in positions]
    observed: list[Float32Array] = []
    for i, xy in enumerate(normalized):
        nx, ny = xy[:, 0], xy[:, 1]
        field = (
            0.001 * nx
            - 0.0015 * ny
            + 0.006 * nx * nx
            - 0.002 * nx * ny
            + 0.004 * ny * ny
            + 0.004 * ((nx * nx + ny * ny) / 2) ** 2
        )
        color = field[:, None] * np.array([1, 0.7, 1.2])
        drift = (i - 2) * np.array([0.0007, 0.0009, 0.0005])
        observed.append(
            (sky_rgb + color + drift + rng.normal(0, 1e-5, sky_rgb.shape)).astype(np.float32)
        )
    held = (np.floor(longitude / 0.18) + 2 * np.floor(latitude / 0.18)) % 5 == 0
    return SharedBackgroundScene(world, tuple(normalized), tuple(observed), sky_rgb, held)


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
    return render_points(x, y, field.flux, width, height, options=options, rng=rng)


def render_points(
    x: Float64Array,
    y: Float64Array,
    flux: Float64Array,
    width: int,
    height: int,
    *,
    options: RenderOptions = RenderOptions(),
    rng: np.random.Generator | None = None,
    ground: Float64Array | None = None,
) -> Float32Array:
    """把给定像素位置的点光源渲染成 ``(H, W)`` float32 线性图像。

    Args:
        ground: 可选的地景图（``(H, W)``，NaN 表示天空）。地景像素覆盖星点与天空背景。
    """
    inside = np.isfinite(x) & np.isfinite(y)
    inside &= (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
    x, y, flux = x[inside], y[inside], flux[inside]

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
    if ground is not None:
        img = np.where(np.isnan(ground), img, ground)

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


# ---------------------------------------------------------------- v1：天球 + 广角相机 + 地景

SIDEREAL_RATE = 2.0 * math.pi / 86164.0905
"""地球自转角速度（弧度 / 秒，恒星日）。"""


@dataclass(frozen=True)
class SkySpec:
    """固定机位星空序列：天球星点绕极轴旋转，经广角相机（含径向畸变）成像。

    世界坐标系为 (东, 北, 天顶)；相机朝向方位角 ``azimuth_deg``（北起向东）、高度角
    ``altitude_deg``；北天极高度角等于纬度 ``latitude_deg``。
    """

    width: int
    height: int
    focal_35mm: float = 14.0
    k1: float = 0.0
    k2: float = 0.0
    latitude_deg: float = 35.0
    azimuth_deg: float = 20.0
    altitude_deg: float = 25.0
    interval_s: float = 30.0
    n_stars: int = 2000
    horizon: bool = True
    trees: int = 3
    ground_level: float = 0.025
    ground_lights: int = 4
    seed: int = 0
    render: RenderOptions = RenderOptions(gradient=0.0)
    cloud_span: tuple[float, float] = (0.0, 0.0)
    """压在地平线上的低云所在的列范围（画面宽度的比例）；起止相同表示没有低云。"""
    cloud_height: float = 0.07
    """低云在地平线以上的厚度（画面高度的比例，沿列起伏 ±30%）。"""
    cloud_level: float = 0.75
    """低云亮度相对天空背景的倍数。低云静止、遮住星点，在序列里像地景一样不动，但它属于天空。"""

    @property
    def camera(self) -> CameraModel:
        return CameraModel.from_focal_35mm(
            self.width, self.height, self.focal_35mm, k1=self.k1, k2=self.k2
        )

    def world_to_camera(self) -> Float64Array:
        """世界 → 相机的旋转矩阵（行向量依次为相机 x 右、y 下、z 前）。"""
        a, e = math.radians(self.azimuth_deg), math.radians(self.altitude_deg)
        forward = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        right = np.array([math.cos(a), -math.sin(a), 0.0])
        up = np.cross(right, forward)
        return np.stack([right, -up, forward])

    @property
    def pole(self) -> Float64Array:
        lat = math.radians(self.latitude_deg)
        return np.array([0.0, math.cos(lat), math.sin(lat)])


@dataclass(frozen=True)
class SkyFrameTruth:
    index: int
    rotation: Float64Array
    """真值 ``R``：``v_ref = R · v``（本帧相机方向 → 基准帧相机方向）。"""


def _sky_stars(spec: SkySpec) -> tuple[Float64Array, Float64Array]:
    """世界坐标系中的星点方向 ``(N, 3)`` 与通量：在相机视场附近的天区均匀撒点。"""
    rng = np.random.default_rng(spec.seed)
    cam = spec.camera
    m = spec.world_to_camera()
    half_fov = math.atan(math.hypot(spec.width, spec.height) / 2.0 / cam.focal_px)
    cone = math.cos(min(half_fov * 1.6, math.pi * 0.49))
    dirs: list[Float64Array] = []
    while sum(len(d) for d in dirs) < spec.n_stars:
        v = rng.standard_normal((spec.n_stars * 4, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        dirs.append(v[(v @ m.T)[:, 2] > cone])
    world = np.concatenate(dirs)[: spec.n_stars]
    a = 1.0 - 1.8
    u = rng.random(spec.n_stars)
    flux = (2.0**a + u * (40.0**a - 2.0**a)) ** (1.0 / a)
    return world, flux


def _skyline_below(spec: SkySpec) -> npt.NDArray[np.bool_]:
    """地平线以下（地景）的像素。天际线随方位起伏，并带几棵「树」（窄而高的突起）。"""
    cam = spec.camera
    ys, xs = np.mgrid[0 : spec.height, 0 : spec.width]
    rays = cam.pixel_to_ray(xs.ravel(), ys.ravel()) @ spec.world_to_camera()
    alt = np.degrees(np.arcsin(np.clip(rays[:, 2], -1.0, 1.0)))
    az = np.arctan2(rays[:, 0], rays[:, 1])
    rng = np.random.default_rng(spec.seed + 1)
    phases = rng.uniform(0, 2 * math.pi, 3)
    skyline = (
        2.0
        + 1.5 * np.sin(3 * az + phases[0])
        + 0.8 * np.sin(7 * az + phases[1])
        + 0.4 * np.sin(17 * az + phases[2])
    )
    centre = math.radians(spec.azimuth_deg)
    for tree_az in centre + rng.uniform(-0.6, 0.6, spec.trees):
        width = math.radians(rng.uniform(0.4, 1.2))
        height = rng.uniform(3.0, 7.0)
        skyline = skyline + height * np.clip(1.0 - np.abs(az - tree_az) / width, 0.0, None) ** 0.5
    below: npt.NDArray[np.bool_] = (alt < skyline).reshape(spec.height, spec.width)
    return below


def sky_mask_truth(spec: SkySpec) -> npt.NDArray[np.bool_]:
    """真值天空蒙版（True = 天空）。无地平线时全为天空。"""
    if not spec.horizon:
        return np.ones((spec.height, spec.width), dtype=bool)
    return ~_skyline_below(spec)


def low_cloud_mask(spec: SkySpec) -> npt.NDArray[np.bool_]:
    """低云覆盖的像素（属于天空）：``cloud_span`` 内各列地平线以上 ``cloud_height`` 的一段。"""
    cloud = np.zeros((spec.height, spec.width), dtype=bool)
    lo, hi = (round(f * spec.width) for f in spec.cloud_span)
    if not spec.horizon or hi <= lo:
        return cloud
    below = _skyline_below(spec)
    first_ground = np.where(below.any(axis=0), np.argmax(below, axis=0), spec.height)
    cols = np.arange(spec.width)
    thickness = spec.cloud_height * spec.height * (1.0 + 0.3 * np.sin(cols / (spec.width / 24)))
    rows = np.arange(spec.height)[:, None]
    cloud = (rows < first_ground[None, :]) & (rows >= first_ground[None, :] - thickness[None, :])
    cloud[:, :lo] = False
    cloud[:, hi:] = False
    return cloud


def _ground(spec: SkySpec) -> Float64Array:
    """静止部分：暗而有起伏的地景纹理（大小斑块）+ 少量固定灯光 + 可选的低云，其余为 NaN。"""
    below = _skyline_below(spec)
    rng = np.random.default_rng(spec.seed + 2)
    coarse = cv2.GaussianBlur(rng.random((spec.height, spec.width)), (0, 0), 6.0)
    fine = rng.random((spec.height, spec.width))
    texture = spec.ground_level * (0.6 + 2.0 * (coarse - coarse.mean()) + 0.3 * fine)
    for _ in range(spec.ground_lights):
        y = int(rng.integers(spec.height // 2, spec.height))
        x = int(rng.integers(0, spec.width))
        cv2.circle(texture, (x, y), 2, float(rng.uniform(0.3, 0.9)), -1)
    static = np.where(below, np.clip(texture, 0.0, 1.0), np.nan)
    cloud = low_cloud_mask(spec)
    if cloud.any():
        puffs = cv2.GaussianBlur(
            np.random.default_rng(spec.seed + 3).random((spec.height, spec.width)), (0, 0), 8.0
        )
        value = spec.render.background * (spec.cloud_level + 0.6 * (puffs - puffs.mean()))
        static = np.where(cloud, value, static)
    return static


def ground_truth(spec: SkySpec) -> Float64Array:
    """各帧共有的静止部分（地景纹理、灯光、低云）的无噪声真值；天空为 NaN。"""
    return _ground(spec)


def _camera_rotation(spec: SkySpec, index: int) -> Float64Array:
    """第 ``index`` 帧时，参考时刻的相机方向 → 该帧相机方向的旋转（周日运动）。"""
    m = spec.world_to_camera()
    # 星点绕北天极逆时针转（北半球朝北看），对应世界坐标系中绕极轴的负角度旋转
    spin = rotation_matrix(spec.pole, -SIDEREAL_RATE * spec.interval_s * index)
    return m @ spin @ m.T


def sky_truth(spec: SkySpec, index: int, *, reference: int = 0) -> SkyFrameTruth:
    """第 ``index`` 帧相对 ``reference`` 帧的真值旋转（不渲染图像）。"""
    rotation = _camera_rotation(spec, reference) @ _camera_rotation(spec, index).T
    return SkyFrameTruth(index=index, rotation=rotation)


def sky_star_positions(index: int, spec: SkySpec) -> tuple[Float64Array, Float64Array]:
    """第 ``index`` 帧中星点的像素坐标 ``(N, 2)`` 与通量（只含落在画面内、地平线以上的星）。

    不渲染图像，供对齐算法的单元测试直接使用。
    """
    world, flux = _sky_stars(spec)
    cam_dirs = world @ spec.world_to_camera().T @ _camera_rotation(spec, index).T
    x, y = spec.camera.ray_to_pixel(cam_dirs)
    inside = (
        np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0) & (x < spec.width) & (y < spec.height)
    )
    if spec.horizon:
        below = _skyline_below(spec)
        idx = np.flatnonzero(inside)
        xi = np.clip(np.round(x[idx]), 0, spec.width - 1).astype(np.intp)
        yi = np.clip(np.round(y[idx]), 0, spec.height - 1).astype(np.intp)
        inside[idx[below[yi, xi]]] = False
    order = np.argsort(-flux[inside])
    xy = np.stack([x[inside], y[inside]], axis=1)[order]
    return xy, flux[inside][order]


def sky_frame(
    index: int, spec: SkySpec, *, reference: int = 0
) -> tuple[Float32Array, SkyFrameTruth]:
    """生成第 ``index`` 帧（拍摄时刻 ``index × interval_s``）及其相对 ``reference`` 帧的真值。

    地平线以下的星被地景覆盖；地景在各帧中静止不动。
    """
    world, flux = _sky_stars(spec)
    cam_dirs = world @ spec.world_to_camera().T @ _camera_rotation(spec, index).T
    x, y = spec.camera.ray_to_pixel(cam_dirs)
    ground = _ground(spec) if spec.horizon else None
    rng = np.random.default_rng([spec.seed, index + 1])
    image = render_points(
        x, y, flux, spec.width, spec.height, options=spec.render, rng=rng, ground=ground
    )
    return image, sky_truth(spec, index, reference=reference)


def tracked_frame(index: int, spec: SkySpec, *, start: int = 0) -> Float32Array:
    """赤道仪跟踪拍摄的第 ``index`` 帧：相机从第 ``start`` 帧起随天球转动。

    星点停在第 ``start`` 帧的位置；静止的地景在相机中反向转动（转角为两帧之间的周日运动）。
    第 ``start`` 帧就是未跟踪的地景帧（``sky_frame(start, spec)``）。
    """
    world, flux = _sky_stars(spec)
    cam_dirs = world @ spec.world_to_camera().T @ _camera_rotation(spec, start).T
    x, y = spec.camera.ray_to_pixel(cam_dirs)
    ground = _tracked_ground(spec, index, start) if spec.horizon else None
    rng = np.random.default_rng([spec.seed, index + 1])
    return render_points(
        x, y, flux, spec.width, spec.height, options=spec.render, rng=rng, ground=ground
    )


def tracked_ground_shift(spec: SkySpec, index: int, start: int = 0) -> Float64Array:
    """跟踪第 ``index`` 帧中静止地景的相机旋转 ``Q``：地景方向 ``g`` 在该帧中为 ``Q · g``。"""
    return _camera_rotation(spec, start) @ _camera_rotation(spec, index).T


def _tracked_ground(spec: SkySpec, index: int, start: int) -> Float64Array:
    """把静止地景按跟踪时的相机转动重采样（NaN 仍表示天空）。"""
    static = _ground(spec)
    q = tracked_ground_shift(spec, index, start)
    cam = spec.camera
    ys, xs = np.mgrid[0 : spec.height, 0 : spec.width].astype(np.float64)
    rays = cam.pixel_to_ray(xs.ravel(), ys.ravel()) @ q  # 该帧的视线 → 静止相机中的方向（Qᵀ）
    sx, sy = cam.ray_to_pixel(rays)
    map_x = np.nan_to_num(sx.reshape(spec.height, spec.width), nan=-1.0).astype(np.float32)
    map_y = np.nan_to_num(sy.reshape(spec.height, spec.width), nan=-1.0).astype(np.float32)
    filled = np.nan_to_num(static, nan=-1.0).astype(np.float32)
    warped = cv2.remap(
        filled, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0
    )
    # 画面下方移入的区域按地景处理（地面延伸到画外）
    out_below = (map_y >= spec.height - 1) & (map_x >= 0) & (map_x < spec.width)
    warped = np.where(out_below, float(np.nanmedian(static)), warped)
    return np.where(warped < -0.5, np.nan, warped).astype(np.float64)


@dataclass(frozen=True)
class CfaSpec:
    """Bayer（RGGB）原始数据序列，数值为 14 bit DN（含黑电平）。"""

    width: int = 384
    height: int = 288
    frames: int = 12
    black: int = 512
    background: float = 300.0
    """背景（DN，绿通道；红、蓝按 0.6 / 0.5 缩放），上方再加一层渐变。"""
    read_noise: float = 6.0
    """读出噪声 σ（DN）；散粒噪声按信号的泊松分布另加。"""
    hot: int = 120
    """强热像素个数：每帧高出 15–150 σ。"""
    warm: int = 120
    """暖像素个数：每帧高出 2–5 σ（单帧里埋在噪声中，要靠多帧平均才能检出）。"""
    warm_sigma_range: tuple[float, float] = (2.0, 5.0)
    """暖像素相对单帧噪声的强度范围，可用于验证弱暖像素。"""
    dead: int = 20
    """暗点个数：恒为黑电平。"""
    lights: int = 12
    """静止点光源（地面灯光），高斯 PSF σ = 1 px，各颜色同时发光。"""
    stars: int = 80
    star_step: float = 4.0
    """星每帧水平移动的像素数。"""
    seed: int = 0


@dataclass(frozen=True)
class CfaTruth:
    hot: npt.NDArray[np.int32]
    """``(K, 2)`` 热 / 暖像素 ``(y, x)``（含 ``warm``）。"""
    warm: npt.NDArray[np.int32]
    """``(K, 2)`` 暖像素 ``(y, x)``。"""
    dead: npt.NDArray[np.int32]
    lights: Float64Array
    """``(L, 2)`` 点光源中心 ``(x, y)``。"""
    clean: Float32Array
    """``(H, W)`` 第 0 帧不含噪声与坏点的期望值（DN，含黑电平），用于检查修复结果。"""


_BAYER_GAIN = np.array([[0.6, 1.0], [1.0, 0.5]], dtype=np.float64)  # RGGB


def _psf_layer(
    xs: Float64Array, ys: Float64Array, flux: Float64Array, width: int, height: int
) -> Float64Array:
    """在 ``(H, W)`` 上叠加高斯点源（σ = 1 px）。"""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    out = np.zeros((height, width), dtype=np.float64)
    for x, y, f in zip(xs, ys, flux, strict=True):
        x0, x1 = max(0, int(x) - 5), min(width, int(x) + 6)
        y0, y1 = max(0, int(y) - 5), min(height, int(y) + 6)
        d2 = (xx[y0:y1, x0:x1] - x) ** 2 + (yy[y0:y1, x0:x1] - y) ** 2
        out[y0:y1, x0:x1] += f / (2 * math.pi) * np.exp(-d2 / 2)
    return out


def _unique_cells(
    rng: np.random.Generator, count: int, width: int, height: int, taken: set[tuple[int, int]]
) -> npt.NDArray[np.int32]:
    """随机取 ``count`` 个互不相邻（含同色邻居）的像素 ``(y, x)``，避开边缘。"""
    cells: list[tuple[int, int]] = []
    while len(cells) < count:
        y, x = int(rng.integers(3, height - 3)), int(rng.integers(3, width - 3))
        if any((y + dy, x + dx) in taken for dy in range(-2, 3) for dx in range(-2, 3)):
            continue
        taken.add((y, x))
        cells.append((y, x))
    return np.array(cells, dtype=np.int32).reshape(-1, 2)


def cfa_sequence(spec: CfaSpec) -> tuple[list[npt.NDArray[np.uint16]], CfaTruth]:
    """生成 Bayer 原始数据序列及坏点真值。

    星每帧水平移动 ``star_step`` 像素；点光源与坏点位置固定。暖像素的超出量按该处噪声 σ 计算。
    """
    rng = np.random.default_rng(spec.seed)
    h, w = spec.height, spec.width
    gain = np.tile(_BAYER_GAIN, (h // 2 + 1, w // 2 + 1))[:h, :w]
    gradient = np.linspace(1.6, 1.0, h)[:, None] * np.ones((1, w))
    taken: set[tuple[int, int]] = set()
    light_xy = np.stack(
        [rng.uniform(10, w - 10, spec.lights), rng.uniform(h * 0.6, h - 10, spec.lights)], axis=1
    )
    for x, y in light_xy:  # 点光源附近不放坏点，避免真值互相干扰
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                taken.add((round(y) + dy, round(x) + dx))
    static = spec.background * gradient + _psf_layer(
        light_xy[:, 0], light_xy[:, 1], rng.uniform(3000, 30000, spec.lights), w, h
    )
    hot = _unique_cells(rng, spec.hot, w, h, taken)
    warm = _unique_cells(rng, spec.warm, w, h, taken)
    dead = _unique_cells(rng, spec.dead, w, h, taken)
    hot_sigma = rng.uniform(15, 150, spec.hot)
    warm_sigma = rng.uniform(*spec.warm_sigma_range, spec.warm)
    star_x = rng.uniform(0, w, spec.stars)
    star_y = rng.uniform(5, h * 0.6, spec.stars)
    star_flux = rng.uniform(1000, 20000, spec.stars)

    frames: list[npt.NDArray[np.uint16]] = []
    clean0: Float64Array | None = None
    for i in range(spec.frames):
        sx = (star_x + i * spec.star_step) % w
        signal = (static + _psf_layer(sx, star_y, star_flux, w, h)) * gain
        if clean0 is None:
            clean0 = signal + spec.black
        sigma = np.sqrt(spec.read_noise**2 + signal)
        value = rng.poisson(signal).astype(np.float64) + rng.normal(0, spec.read_noise, (h, w))
        for cells, strength in ((hot, hot_sigma), (warm, warm_sigma)):
            ys, xs = cells[:, 0], cells[:, 1]
            value[ys, xs] += strength * sigma[ys, xs]
        value += spec.black
        value[dead[:, 0], dead[:, 1]] = spec.black
        frames.append(np.clip(np.rint(value), 0, 16383).astype(np.uint16))
    assert clean0 is not None
    truth = CfaTruth(
        hot=np.concatenate([hot, warm]),
        warm=warm,
        dead=dead,
        lights=light_xy,
        clean=clean0.astype(np.float32),
    )
    return frames, truth


# ------------------------------------------------------------ 瞬态目标：流星、飞机、卫星（M4）
TransientKind = Literal["meteor", "plane", "satellite"]
Segment = tuple[float, float, float, float]
"""线段 ``(x0, y0, x1, y1)``，像素坐标（该帧的相机坐标系）。"""


@dataclass(frozen=True)
class Transient:
    """一个瞬态目标及其在各帧中的轨迹（真值）。"""

    kind: TransientKind
    frames: tuple[int, ...]
    segments: tuple[Segment, ...]
    """与 ``frames`` 一一对应。"""
    peak: float
    """线条中心的峰值亮度（线性，背景之上）。"""


@dataclass(frozen=True)
class TransientSpec:
    meteors: int = 8
    planes: int = 1
    satellites: int = 2
    seed: int = 0
    meteor_peak: tuple[float, float] = (0.04, 0.25)
    satellite_peak: tuple[float, float] = (0.03, 0.08)


def _sky_interior(spec: SkySpec, margin: int) -> npt.NDArray[np.bool_]:
    sky = sky_mask_truth(spec).astype(np.uint8)
    k = 2 * margin + 1
    inner = cv2.erode(sky, np.ones((k, k), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return inner.astype(bool)


def _inside(mask: npt.NDArray[np.bool_], x: float, y: float) -> bool:
    h, w = mask.shape
    xi, yi = round(x), round(y)
    return 0 <= xi < w and 0 <= yi < h and bool(mask[yi, xi])


def plan_transients(spec: SkySpec, n_frames: int, tspec: TransientSpec) -> list[Transient]:
    """在天空区域随机安排流星（单帧）、卫星与飞机（连续多帧、同一直线首尾相接）。"""
    rng = np.random.default_rng(tspec.seed)
    inner = _sky_interior(spec, margin=max(8, spec.width // 60))
    ys, xs = np.nonzero(inner)
    w = spec.width
    out: list[Transient] = []

    def random_line(length: float) -> Segment | None:
        for _ in range(200):
            i = int(rng.integers(len(xs)))
            x0, y0 = float(xs[i]), float(ys[i])
            a = rng.uniform(0, 2 * math.pi)
            x1, y1 = x0 + length * math.cos(a), y0 + length * math.sin(a)
            if _inside(inner, x1, y1) and _inside(inner, (x0 + x1) / 2, (y0 + y1) / 2):
                return (x0, y0, x1, y1)
        return None

    meteor_frames = rng.permutation(n_frames)
    for k in range(tspec.meteors):
        seg = random_line(rng.uniform(0.06, 0.22) * w)
        if seg is not None:
            frame = int(meteor_frames[k % n_frames])
            out.append(
                Transient("meteor", (frame,), (seg,), float(rng.uniform(*tspec.meteor_peak)))
            )

    def track(kind: TransientKind, count: int, peak: float) -> Transient | None:
        for _ in range(200):
            seg_len = rng.uniform(0.10, 0.18) * w
            gap = 0.08 * seg_len  # 两帧之间的间隔（曝光间隙）
            start = int(rng.integers(0, max(1, n_frames - count + 1)))
            first = random_line(seg_len)
            if first is None:
                continue
            x0, y0, x1, y1 = first
            dx, dy = (x1 - x0) / seg_len, (y1 - y0) / seg_len
            frames, segs = [], []
            for j in range(count):
                s0 = j * (seg_len + gap)
                a = (x0 + dx * s0, y0 + dy * s0)
                b = (a[0] + dx * seg_len, a[1] + dy * seg_len)
                if not (_inside(inner, *a) and _inside(inner, *b)) or start + j >= n_frames:
                    break
                frames.append(start + j)
                segs.append((a[0], a[1], b[0], b[1]))
            if len(frames) >= 2:
                return Transient(kind, tuple(frames), tuple(segs), peak)
        return None

    for _ in range(tspec.satellites):
        sat = track("satellite", int(rng.integers(3, 6)), float(rng.uniform(*tspec.satellite_peak)))
        if sat is not None:
            out.append(sat)
    for _ in range(tspec.planes):
        plane = track("plane", int(rng.integers(3, 5)), 0.3)
        if plane is not None:
            out.append(plane)
    return out


def _splat_line(
    canvas: Float64Array, seg: Segment, weights_fn: Any, density: float, offset: float = 0.0
) -> None:
    """沿线段按 0.5 像素间距撒点（双线性），``weights_fn(s)``（s ∈ [0, 1]）给出沿线的相对亮度。"""
    x0, y0, x1, y1 = seg
    length = math.hypot(x1 - x0, y1 - y0)
    n = max(2, int(length * 2))
    s = np.linspace(0.0, 1.0, n)
    nx, ny = -(y1 - y0) / max(length, 1e-9), (x1 - x0) / max(length, 1e-9)
    x = x0 + (x1 - x0) * s + nx * offset
    y = y0 + (y1 - y0) * s + ny * offset
    flux = np.asarray(weights_fn(s), dtype=np.float64) * density * (length / n)
    h, w = canvas.shape
    ok = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
    x, y, flux = x[ok], y[ok], flux[ok]
    xi, yi = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    fx, fy = x - xi, y - yi
    np.add.at(canvas, (yi, xi), flux * (1 - fx) * (1 - fy))
    np.add.at(canvas, (yi, xi + 1), flux * fx * (1 - fy))
    np.add.at(canvas, (yi + 1, xi), flux * (1 - fx) * fy)
    np.add.at(canvas, (yi + 1, xi + 1), flux * fx * fy)


def transient_layer(spec: SkySpec, index: int, transients: list[Transient]) -> Float32Array:
    """第 ``index`` 帧中所有瞬态目标的亮度（无噪声），被地景遮挡的部分为 0。"""
    canvas = np.zeros((spec.height, spec.width), dtype=np.float64)
    sigma = spec.render.psf_sigma
    line_norm = math.sqrt(2 * math.pi) * sigma  # 线密度 → 截面峰值
    for t in transients:
        if index not in t.frames:
            continue
        seg = t.segments[t.frames.index(index)]
        if t.kind == "meteor":  # 中段亮、两端渐暗，末段常有爆闪

            def hump(s: Float64Array) -> Float64Array:
                return np.sin(np.pi * s) ** 1.5 + 0.6 * np.exp(-((s - 0.8) ** 2) / 0.004)

            _splat_line(canvas, seg, hump, t.peak * line_norm)
        elif t.kind == "satellite":  # 亮度均匀
            _splat_line(canvas, seg, lambda s: np.ones_like(s), t.peak * line_norm)
        else:  # 飞机：两条暗的航行灯线 + 周期性频闪亮点
            for side in (-1.5, 1.5):
                _splat_line(canvas, seg, lambda s: np.ones_like(s), 0.02 * line_norm, side)
            x0, y0, x1, y1 = seg
            length = math.hypot(x1 - x0, y1 - y0)
            period = max(8.0, spec.width / 30)
            for d in np.arange(period / 2, length, period):
                f = d / length
                cv2.circle(
                    canvas,
                    (round(x0 + (x1 - x0) * f), round(y0 + (y1 - y0) * f)),
                    0,
                    t.peak * 2 * math.pi * sigma * sigma,
                    -1,
                )
    layer = cv2.GaussianBlur(canvas, (0, 0), sigma)
    layer[~sky_mask_truth(spec)] = 0.0
    return layer.astype(np.float32)
