"""输出视角：投影、朝向与「视角像素 ↔ 各帧像素」的变换（algorithms.md §12.6）。

固定机位下，全部帧共用同一台静止相机。基准（锚点）帧的相机坐标系同时充当天球坐标：
某帧像素的方向 ``v`` 经该帧旋转 ``R_f`` 得到锚点坐标中的天球方向 ``s = R_f · v``。

输出视角描述「在显示时刻 t，用某种投影看静止相机周围的哪一片方向」：

``视角像素 q ──投影⁻¹──▶ 视角局部方向 ──Q──▶ 相机方向 v ──R(t)──▶ 天球方向 s ──R_fᵀ──▶ 帧 f``

- 天空：天球方向 ``s`` 在各帧中的位置由各帧对齐结果给出（:class:`SkyViewTransform`）；
- 地景：相机静止，地景方向不随时间变化，直接用相机模型（:class:`GroundViewTransform`）。

坐标约定与 :mod:`tentaikansoku.core.align.camera` 相同：x 向右、y 向下、z 朝前。
投影平面坐标 ``(X, Y) = ((u − cx) / f, (v − cy) / f)``；角度类投影的单位为弧度。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation, Slerp

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.align.transform import (
    HomographyTransform,
    ResidualTransform,
    RotationTransform,
    Transform,
)
from tentaikansoku.core.errors import InvalidInputError

Float64Array = npt.NDArray[np.float64]
Projection = Literal[
    "camera",
    "rectilinear",
    "equirectangular",
    "cylindrical",
    "mercator",
    "stereographic",
    "fisheye",
]
PROJECTIONS: tuple[Projection, ...] = (
    "camera",
    "rectilinear",
    "equirectangular",
    "cylindrical",
    "mercator",
    "stereographic",
    "fisheye",
)
_MAX_CYLINDER_LAT = math.radians(85.0)  # 柱面 / 墨卡托在极点发散，超出部分视为无效
_MAX_STEREO_THETA = math.radians(170.0)  # 立体投影在反向点发散
_MIN_Z = 1e-6  # 直线投影只表示前半球


def orientation(yaw: float, pitch: float, roll: float) -> Float64Array:
    """视角局部方向 → 相机方向的旋转 ``Q = R_yaw · R_pitch · R_roll``（弧度）。

    ``yaw`` > 0 视角中心向右转；``pitch`` > 0 向上抬；``roll`` > 0 输出内容逆时针转
    （原画面中水平的线右端抬高），用于校平向右下倾斜的地平线。
    """
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    r_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    r_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    r_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
    out: Float64Array = r_yaw @ r_pitch @ r_roll
    return out


def level_rotation(elevation: float, tilt: float) -> Float64Array:
    """水平参考系局部方向 → 相机方向的旋转 ``L``（弧度）。

    水平参考系与相机约定相同（x 向右、y 向下、z 朝前），但 y 轴竖直指向天底、z 轴是相机光轴
    在地平面上的投影。``elevation`` 是相机光轴高出地平线的角度，``tilt`` 是相机绕光轴的倾斜
    （> 0 时原画面中的地平线右端偏高）。``L = R_roll(−tilt) · R_pitch(−elevation)``，
    两者为 0 时是单位阵。天顶在相机坐标中为 ``L · (0, −1, 0)``。
    """
    return orientation(0.0, 0.0, -tilt) @ orientation(0.0, -elevation, 0.0)


@dataclass(frozen=True)
class HorizonFit:
    """由地平线上的点求得的水平参考（弧度），见 :func:`fit_horizon`。"""

    elevation: float
    """相机光轴高出地平线的角度。"""
    tilt: float
    """相机绕光轴的倾斜（> 0 时原画面中的地平线右端偏高）。"""
    yaw: float
    """水平参考系中、让视角中心保持原方位的转向角。"""


_MIN_HORIZON_SPREAD = math.sqrt(1.0 - math.cos(math.radians(5.0)))


def fit_horizon(view: ViewGeometry, x: npt.ArrayLike, y: npt.ArrayLike) -> HorizonFit:
    """用户在视角中点出的地平线点（至少两个）→ 相机相对真实地平线的姿态。

    各点经视角投影回到相机方向后，拟合过原点的平面（地平线大圆）：法向量为点方向矩阵最小
    奇异值对应的右奇异向量，取朝当前视角「上方」的一侧为天顶。两点时即两方向的叉积。
    返回的 ``yaw`` 让视角中心保持原来的方位：校平后俯仰与旋转为 0，地平线水平地穿过画面中心。

    Raises:
        InvalidInputError: 点不在投影范围内、不足两个，或彼此太近 / 近乎相对（相隔 < 5°）。
    """
    rays = view.pixel_to_ray(x, y)
    if len(rays) < 2:
        raise InvalidInputError("至少需要地平线上的两个点")
    if not np.isfinite(rays).all():
        raise InvalidInputError("所点位置不在投影范围内")
    singular, vectors = np.linalg.svd(rays, full_matrices=True)[1:]
    if len(singular) < 2 or float(singular[1]) < _MIN_HORIZON_SPREAD:
        raise InvalidInputError("地平线上的点需相隔 5° 以上，且不能在相对的两侧")
    zenith = vectors[-1]
    up = view.rotation @ np.array([0.0, -1.0, 0.0])
    if float(zenith @ up) < 0:
        zenith = -zenith
    elevation = math.asin(float(np.clip(zenith[2], -1.0, 1.0)))
    tilt = math.atan2(-float(zenith[0]), -float(zenith[1]))
    forward = level_rotation(elevation, tilt).T @ (view.rotation @ np.array([0.0, 0.0, 1.0]))
    yaw = (
        math.atan2(float(forward[0]), float(forward[2]))
        if math.hypot(float(forward[0]), float(forward[2])) > 1e-9
        else 0.0
    )
    return HorizonFit(elevation, tilt, yaw)


@dataclass(frozen=True)
class ViewGeometry:
    """一个输出视角：投影、尺寸、焦距（像素 / 投影平面单位）、主点与朝向。

    ``camera`` 提供 ``camera`` 投影的径向畸变（原相机成像方式）；其余投影不使用畸变。
    """

    projection: Projection
    width: int
    height: int
    focal: float
    cx: float
    cy: float
    camera: CameraModel
    rotation: Float64Array = field(default_factory=lambda: np.eye(3))
    """``Q``：视角局部方向 → 相机方向（``v_cam = Q · v_local``）。"""

    @classmethod
    def native(cls, camera: CameraModel) -> ViewGeometry:
        """与原相机完全相同的视角：同尺寸、同焦距、同畸变、同朝向。"""
        return cls(
            "camera", camera.width, camera.height, camera.focal_px, camera.cx, camera.cy, camera
        )

    @property
    def is_native(self) -> bool:
        c = self.camera
        return (
            self.projection == "camera"
            and (self.width, self.height) == (c.width, c.height)
            and math.isclose(self.focal, c.focal_px, rel_tol=1e-12)
            and math.isclose(self.cx, c.cx, abs_tol=1e-9)
            and math.isclose(self.cy, c.cy, abs_tol=1e-9)
            and bool(np.allclose(self.rotation, np.eye(3), atol=1e-12))
        )

    def scaled(self, factor: float) -> ViewGeometry:
        """按像素中心换算到另一分辨率（预览用）：``u' = (u + 0.5)·k − 0.5``。"""
        w = max(1, round(self.width * factor))
        h = max(1, round(self.height * factor))
        kx, ky = w / self.width, h / self.height
        return replace(
            self,
            width=w,
            height=h,
            focal=self.focal * kx,
            cx=(self.cx + 0.5) * kx - 0.5,
            cy=(self.cy + 0.5) * ky - 0.5,
        )

    # ------------------------------------------------------------------ 投影
    def _plane(self, x: npt.ArrayLike, y: npt.ArrayLike) -> tuple[Float64Array, Float64Array]:
        px = (np.asarray(x, dtype=np.float64).ravel() - self.cx) / self.focal
        py = (np.asarray(y, dtype=np.float64).ravel() - self.cy) / self.focal
        return px, py

    def local_rays(self, x: npt.ArrayLike, y: npt.ArrayLike) -> Float64Array:
        """视角像素 → 视角局部单位方向 ``(N, 3)``；投影定义域外为 NaN。"""
        px, py = self._plane(x, y)
        p = self.projection
        if p == "camera":
            cam = replace(self.camera, focal_px=self.focal, cx=self.cx, cy=self.cy)
            xn, yn = cam.undistort(px, py)
            rays = np.stack([xn, yn, np.ones_like(xn)], axis=1)
            # 畸变多项式只在单调范围内可逆：超出时迭代不收敛，视为无效
            back_x, back_y = cam.distort(xn, yn)
            bad = (np.hypot(back_x - px, back_y - py) > 1e-6) | (xn * xn + yn * yn >= cam.max_r2)
            rays[bad] = np.nan
        elif p == "rectilinear":
            rays = np.stack([px, py, np.ones_like(px)], axis=1)
        elif p in ("equirectangular", "cylindrical", "mercator"):
            lon = px
            if p == "equirectangular":
                lat = py
                bad = (np.abs(lon) > math.pi) | (np.abs(lat) > math.pi / 2)
            elif p == "cylindrical":
                lat = np.arctan(py)
                bad = (np.abs(lon) > math.pi) | (np.abs(lat) > _MAX_CYLINDER_LAT)
            else:
                lat = np.arctan(np.sinh(py))
                bad = (np.abs(lon) > math.pi) | (np.abs(lat) > _MAX_CYLINDER_LAT)
            cl = np.cos(lat)
            rays = np.stack([np.sin(lon) * cl, np.sin(lat), np.cos(lon) * cl], axis=1)
            rays[bad] = np.nan
        else:
            r = np.hypot(px, py)
            if p == "stereographic":
                theta = 2.0 * np.arctan(r / 2.0)
                bad = theta > _MAX_STEREO_THETA
            else:  # fisheye：等距
                theta = r
                bad = theta > math.pi
            safe = np.where(r > 1e-15, r, 1.0)
            s = np.sin(theta) / safe
            rays = np.stack([px * s, py * s, np.cos(theta)], axis=1)
            rays[r <= 1e-15] = (0.0, 0.0, 1.0)
            rays[bad] = np.nan
        norm = np.linalg.norm(rays, axis=1, keepdims=True)
        out: Float64Array = rays / norm
        return out

    def local_to_pixel(self, rays: Float64Array) -> tuple[Float64Array, Float64Array]:
        """视角局部方向 ``(N, 3)`` → 视角像素；投影定义域外为 NaN。"""
        x, y, z = rays[:, 0], rays[:, 1], rays[:, 2]
        p = self.projection
        with np.errstate(invalid="ignore", divide="ignore"):
            if p == "camera":
                cam = replace(self.camera, focal_px=self.focal, cx=self.cx, cy=self.cy)
                return cam.ray_to_pixel(rays)
            if p == "rectilinear":
                safe = np.where(z > _MIN_Z, z, np.nan)
                px, py = x / safe, y / safe
            elif p in ("equirectangular", "cylindrical", "mercator"):
                lon = np.arctan2(x, z)
                lat = np.arcsin(np.clip(y, -1.0, 1.0))
                px = lon
                if p == "equirectangular":
                    py = lat
                else:
                    lat = np.where(np.abs(lat) <= _MAX_CYLINDER_LAT, lat, np.nan)
                    py = np.tan(lat) if p == "cylindrical" else np.arcsinh(np.tan(lat))
            else:
                theta = np.arccos(np.clip(z, -1.0, 1.0))
                if p == "stereographic":
                    theta = np.where(theta <= _MAX_STEREO_THETA, theta, np.nan)
                    r = 2.0 * np.tan(theta / 2.0)
                else:
                    r = theta
                planar = np.hypot(x, y)
                scale = np.where(planar > 1e-15, r / np.where(planar > 1e-15, planar, 1.0), 0.0)
                px, py = x * scale, y * scale
        return px * self.focal + self.cx, py * self.focal + self.cy

    def pixel_to_ray(self, x: npt.ArrayLike, y: npt.ArrayLike) -> Float64Array:
        """视角像素 → 相机坐标系中的单位方向 ``(N, 3)``（已乘朝向 ``Q``）。"""
        out: Float64Array = self.local_rays(x, y) @ self.rotation.T
        return out

    def ray_to_pixel(self, rays: Float64Array) -> tuple[Float64Array, Float64Array]:
        """相机坐标系方向 ``(N, 3)`` → 视角像素；不可见时为 NaN。"""
        return self.local_to_pixel(rays @ self.rotation)

    def plane_bounds(self, rays: Float64Array) -> tuple[float, float, float, float] | None:
        """一组相机方向在投影平面上的外接框 ``(X0, Y0, X1, Y1)``；全部不可见时为 None。"""
        x, y = self.ray_to_pixel(rays)
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.any():
            return None
        px = (x[ok] - self.cx) / self.focal
        py = (y[ok] - self.cy) / self.focal
        return float(px.min()), float(py.min()), float(px.max()), float(py.max())


def frame_outline_rays(camera: CameraModel, samples: int = 24) -> Float64Array:
    """相机画幅边框上等间隔的方向 ``(4·samples, 3)``，用于在其他投影中求画幅范围。"""
    t = np.linspace(0.0, 1.0, samples, endpoint=False)
    w, h = camera.width - 1, camera.height - 1
    xs = np.concatenate([t * w, np.full_like(t, w), (1 - t) * w, np.zeros_like(t)])
    ys = np.concatenate([np.zeros_like(t), t * h, np.full_like(t, h), (1 - t) * h])
    return camera.pixel_to_ray(xs, ys)


def _rotation_of(transform: Transform) -> Float64Array | None:
    if isinstance(transform, RotationTransform):
        return transform.r
    if isinstance(transform, ResidualTransform) and isinstance(transform.base, RotationTransform):
        return transform.base.r
    return None


def _camera_of(transform: Transform) -> CameraModel | None:
    if isinstance(transform, RotationTransform):
        return transform.camera
    if isinstance(transform, ResidualTransform) and isinstance(transform.base, RotationTransform):
        return transform.base.camera
    return None


@dataclass(frozen=True)
class SkyViewTransform:
    """视角像素 ↔ 某帧像素（天空）：``reference`` 指视角坐标，与 :class:`Transform` 约定一致。

    ``frame`` 是该帧到锚点帧的变换；``sky`` 为 ``R(t)``：显示时刻相机方向 → 锚点天球方向。
    帧带有局部残差网格时，锚点画面内（外扩一格）经锚点像素坐标使用网格，其余方向只用全局旋转；
    网格在画面外一格内淡出，两条路径在边界连续。
    """

    view: ViewGeometry
    frame: Transform
    sky: Float64Array = field(default_factory=lambda: np.eye(3))

    def __post_init__(self) -> None:
        if _rotation_of(self.frame) is None and not self._direct:
            raise ValueError("单应变换只支持原相机视角与基准时刻")

    @property
    def _direct(self) -> bool:
        return self.view.is_native and bool(np.allclose(self.sky, np.eye(3), atol=1e-15))

    def _anchor_window(self, ax: Float64Array, ay: Float64Array) -> npt.NDArray[np.bool_]:
        if not isinstance(self.frame, ResidualTransform):
            return np.zeros(ax.shape, dtype=bool)
        grid = self.frame.grid
        ny, nx = grid.offsets.shape[:2]
        mx = grid.width / max(1, nx - 1)
        my = grid.height / max(1, ny - 1)
        inside: npt.NDArray[np.bool_] = (
            np.isfinite(ax)
            & np.isfinite(ay)
            & (ax >= -mx)
            & (ax <= grid.width - 1 + mx)
            & (ay >= -my)
            & (ay <= grid.height - 1 + my)
        )
        return inside

    def from_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[Float64Array, Float64Array]:
        if self._direct:
            return self.frame.from_reference(x, y)
        shape = np.shape(x)
        rotation = _rotation_of(self.frame)
        camera = _camera_of(self.frame)
        assert rotation is not None
        assert camera is not None
        s = self.view.pixel_to_ray(x, y) @ self.sky.T
        fx, fy = camera.ray_to_pixel(s @ rotation)
        if isinstance(self.frame, ResidualTransform):
            ax, ay = camera.ray_to_pixel(s)
            use = self._anchor_window(ax, ay)
            if use.any():
                gx, gy = self.frame.from_reference(ax[use], ay[use])
                fx, fy = fx.copy(), fy.copy()
                fx[use], fy[use] = gx, gy
        return fx.reshape(shape), fy.reshape(shape)

    def to_reference(self, x: npt.ArrayLike, y: npt.ArrayLike) -> tuple[Float64Array, Float64Array]:
        if self._direct:
            return self.frame.to_reference(x, y)
        shape = np.shape(x)
        rotation = _rotation_of(self.frame)
        camera = _camera_of(self.frame)
        assert rotation is not None
        assert camera is not None
        s = camera.pixel_to_ray(x, y) @ rotation.T
        if isinstance(self.frame, ResidualTransform):
            ax, ay = self.frame.to_reference(x, y)
            ax, ay = (
                np.asarray(ax, dtype=np.float64).ravel(),
                np.asarray(ay, dtype=np.float64).ravel(),
            )
            use = self._anchor_window(ax, ay)
            if use.any():
                s = s.copy()
                s[use] = camera.pixel_to_ray(ax[use], ay[use])
        qx, qy = self.view.ray_to_pixel(s @ self.sky)
        return qx.reshape(shape), qy.reshape(shape)


@dataclass(frozen=True)
class GroundViewTransform:
    """视角像素 ↔ 静止相机像素（地景、天空蒙版）：不随显示时刻变化。"""

    view: ViewGeometry

    def from_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[Float64Array, Float64Array]:
        shape = np.shape(x)
        if self.view.is_native:
            return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        px, py = self.view.camera.ray_to_pixel(self.view.pixel_to_ray(x, y))
        return px.reshape(shape), py.reshape(shape)

    def to_reference(self, x: npt.ArrayLike, y: npt.ArrayLike) -> tuple[Float64Array, Float64Array]:
        shape = np.shape(x)
        if self.view.is_native:
            return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        qx, qy = self.view.ray_to_pixel(self.view.camera.pixel_to_ray(x, y))
        return qx.reshape(shape), qy.reshape(shape)


@dataclass(frozen=True)
class ComposedTransform:
    """先 ``inner`` 后 ``outer``：``源 ──inner──▶ 中间 ──outer──▶ 参考``。"""

    outer: Transform
    inner: Transform

    def to_reference(self, x: npt.ArrayLike, y: npt.ArrayLike) -> tuple[Float64Array, Float64Array]:
        mx, my = self.inner.to_reference(x, y)
        return self.outer.to_reference(mx, my)

    def from_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[Float64Array, Float64Array]:
        mx, my = self.outer.from_reference(x, y)
        return self.inner.from_reference(mx, my)


def sky_view_transform(
    view: ViewGeometry, frame: Transform, sky: Float64Array | None = None
) -> Transform:
    """原相机视角且显示时刻为锚点时退化为原变换（保持旧结果逐位一致）。"""
    rotation = np.eye(3) if sky is None else np.asarray(sky, dtype=np.float64)
    if view.is_native and np.allclose(rotation, np.eye(3), atol=1e-15):
        return frame
    if isinstance(frame, HomographyTransform):
        raise ValueError("单应变换只支持原相机视角与基准时刻")
    return SkyViewTransform(view, frame, rotation)


@dataclass(frozen=True)
class SkyClock:
    """显示时刻 → 天空旋转 ``R(t)``：该时刻相机方向 → 锚点帧（天球）方向。

    序列时间范围内在相邻帧的对齐旋转之间球面插值；范围外按拟合的周日转动 ``ω``（锚点坐标中的
    角速度向量，弧度 / 秒）外推。``R(t_anchor) = I``。
    """

    times: Float64Array
    rotations: Float64Array
    omega: Float64Array
    anchor_time: float

    @classmethod
    def fit(cls, times: npt.ArrayLike, rotations: npt.ArrayLike, anchor_time: float) -> SkyClock:
        t = np.asarray(times, dtype=np.float64).ravel()
        r = np.asarray(rotations, dtype=np.float64).reshape(-1, 3, 3)
        order = np.argsort(t, kind="stable")
        t, r = t[order], r[order]
        keep = np.concatenate([[True], np.diff(t) > 1e-6]) if len(t) else np.zeros(0, bool)
        t, r = t[keep], r[keep]
        dt = t - anchor_time
        omega = np.zeros(3)
        if len(t) and float(np.sum(dt * dt)) > 0:
            vecs = Rotation.from_matrix(r).as_rotvec()
            omega = (vecs * dt[:, None]).sum(axis=0) / float(np.sum(dt * dt))
        return cls(t, r, omega, float(anchor_time))

    @property
    def span(self) -> tuple[float, float]:
        if not len(self.times):
            return (self.anchor_time, self.anchor_time)
        return float(self.times[0]), float(self.times[-1])

    @property
    def rate(self) -> float:
        """周日转动角速度（弧度 / 秒）。"""
        return float(np.linalg.norm(self.omega))

    def rotation_at(self, t: float) -> Float64Array:
        n = len(self.times)
        if n == 0:
            out0: Float64Array = Rotation.from_rotvec(
                self.omega * (t - self.anchor_time)
            ).as_matrix()
            return out0
        t0, t1 = self.span
        if n >= 2 and t0 <= t <= t1:
            slerp = Slerp(self.times, Rotation.from_matrix(self.rotations))
            inside: Float64Array = slerp([t]).as_matrix()[0]
            return inside
        edge = 0 if t < t0 else n - 1
        step = Rotation.from_rotvec(self.omega * (t - self.times[edge])).as_matrix()
        out: Float64Array = step @ self.rotations[edge]
        return out


@dataclass(frozen=True)
class SourceScaledTransform:
    """参考（视角）坐标不变，源坐标按像素中心缩放到另一分辨率（如代理图）。"""

    transform: Transform
    scale: float

    def to_reference(self, x: npt.ArrayLike, y: npt.ArrayLike) -> tuple[Float64Array, Float64Array]:
        fx = (np.asarray(x, dtype=np.float64) + 0.5) / self.scale - 0.5
        fy = (np.asarray(y, dtype=np.float64) + 0.5) / self.scale - 0.5
        return self.transform.to_reference(fx, fy)

    def from_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[Float64Array, Float64Array]:
        fx, fy = self.transform.from_reference(x, y)
        return (fx + 0.5) * self.scale - 0.5, (fy + 0.5) * self.scale - 0.5
