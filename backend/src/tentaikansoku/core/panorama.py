"""固定机位天空全景：天球配准、投影与有界区域采样。"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.align.match import match_stars
from tentaikansoku.core.align.models import PointPairs, fit_rotation, residuals
from tentaikansoku.core.align.pole import SIDEREAL_RATE, fit_pole
from tentaikansoku.core.errors import InvalidInputError

F64 = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]
Projection = Literal["rectilinear", "cylindrical", "equirectangular"]


@dataclass(frozen=True)
class SkyEdge:
    """两个源帧之间经验证的星点对应，坐标为全尺寸像素。"""

    source: int
    target: int
    pairs: PointPairs


@dataclass(frozen=True)
class SkyFit:
    """固定机位模型；旋转把各源相机射线转换到内部锚点天球坐标。"""

    camera: CameraModel
    axis_rate: F64
    rotations: tuple[F64, ...]
    connected: tuple[int, ...]
    rms_px: float
    edges: int


def fit_sky_sequence(
    camera: CameraModel,
    catalogs: Sequence[F64],
    seconds: Sequence[float],
    anchor: int,
    *,
    check: Callable[[], None],
    progress: Callable[[int, int], None],
) -> SkyFit:
    """由重叠匹配图拟合天极与镜头，允许首尾没有共同天区。

    Args:
        catalogs: 各帧 ``(N, 2)`` float64 星点，按亮度降序。
        seconds: 与星表对应的拍摄时间（秒）。
        anchor: 内部锚点下标，不限制输出覆盖范围。
        check: 取消检查回调，优化迭代中也会调用。
        progress: 匹配阶段进度回调。
    """
    n = len(catalogs)
    if n == 0 or len(seconds) != n or not 0 <= anchor < n:
        raise InvalidInputError("天空全景没有可用星表")
    if n == 1:
        return SkyFit(camera, np.zeros(3), (np.eye(3),), (0,), 0.0, 0)
    # 相邻图建立连通性，较远的边约束镜头与长跨度误差；不串乘旋转。
    candidates = sorted(
        {(j, i) for gap in (1, 2, 4, 8, 16, 32) for i in range(n - gap) if (j := i + gap)}
    )
    edges: list[SkyEdge] = []
    rotations: list[F64] = []
    intervals: list[float] = []
    for k, (j, i) in enumerate(candidates):
        check()
        dt = seconds[j] - seconds[i]
        if abs(dt) < 1 or len(catalogs[j]) < 12 or len(catalogs[i]) < 12:
            continue
        matched = match_stars(catalogs[j], catalogs[i], max_points=1000)
        if matched is not None and len(matched) >= 12:
            pairs = PointPairs(catalogs[j][matched.src_idx], catalogs[i][matched.dst_idx])
            fitted = fit_rotation(camera, pairs)
            keep = residuals(fitted, pairs) < 4.0
            if int(keep.sum()) >= 12:
                pairs = PointPairs(pairs.frame[keep], pairs.ref[keep])
                fitted = fit_rotation(camera, pairs)
                # 角速度先验拒绝整体错误对应与非固定机位。
                rate = float(np.linalg.norm(Rotation.from_matrix(fitted.r).as_rotvec())) / abs(dt)
                if 0.5 * SIDEREAL_RATE < rate < 1.5 * SIDEREAL_RATE:
                    edges.append(SkyEdge(j, i, pairs))
                    rotations.append(fitted.r)
                    intervals.append(dt)
        progress(k + 1, len(candidates))
    pole = fit_pole(rotations, intervals)
    if pole is None:
        raise InvalidInputError("无法验证固定机位天球运动；请检查拍摄时间、星点和相机是否移动")
    # 先移除不符合共同天极的边，避免错误边把独立拍摄段连接起来。
    selected = [
        e
        for e, r, dt in zip(edges, rotations, intervals, strict=True)
        if np.linalg.norm(Rotation.from_matrix(r @ pole.rotation(dt).T).as_rotvec())
        < max(0.003, abs(dt) * SIDEREAL_RATE * 0.05)
    ]
    # 均匀抽样边与对应点，让优化内存不随整夜星点总数增长。
    indices = np.unique(np.linspace(0, len(selected) - 1, min(200, len(selected))).astype(int))
    sampled = [selected[int(i)] for i in indices]

    def unpack(p: F64) -> tuple[CameraModel, F64]:
        return camera.with_intrinsics(camera.focal_px * p[3], p[4], p[5]), p[:3] * SIDEREAL_RATE

    def objective(p: F64) -> F64:
        check()
        cam, a = unpack(p)
        result = []
        for edge in sampled:
            take = np.linspace(
                0, len(edge.pairs.frame) - 1, min(120, len(edge.pairs.frame))
            ).astype(int)
            src, dst = edge.pairs.frame[take], edge.pairs.ref[take]
            rays = cam.pixel_to_ray(src[:, 0], src[:, 1])
            rot = Rotation.from_rotvec(
                a * (seconds[edge.source] - seconds[edge.target])
            ).as_matrix()
            x, y = cam.ray_to_pixel(rays @ rot.T)
            result.append(np.nan_to_num(np.column_stack([x, y]) - dst, nan=1000).ravel())
        result.append(np.array([(p[3] - 1) / 0.05, p[4] / 0.3, p[5] / 0.3]))
        return np.concatenate(result)

    initial = np.r_[pole.a / SIDEREAL_RATE, 1.0, camera.k1, camera.k2]
    optimized = least_squares(
        objective,
        initial,
        loss="soft_l1",
        max_nfev=60,
        bounds=([-2, -2, -2, 0.7, -0.5, -0.3], [2, 2, 2, 1.3, 0.5, 0.3]),
    )
    cam, a = unpack(optimized.x)
    rate = float(np.linalg.norm(a)) / SIDEREAL_RATE
    if not 0.97 <= rate <= 1.03:
        raise InvalidInputError("星空运动与固定机位恒星日速率不符；不外推生成全景")
    adjacency: dict[int, set[int]] = {}
    errors = []
    for edge in selected:
        rot = Rotation.from_rotvec(a * (seconds[edge.source] - seconds[edge.target])).as_matrix()
        rays = cam.pixel_to_ray(edge.pairs.frame[:, 0], edge.pairs.frame[:, 1]) @ rot.T
        x, y = cam.ray_to_pixel(rays)
        distance = np.hypot(x - edge.pairs.ref[:, 0], y - edge.pairs.ref[:, 1])
        valid = np.isfinite(distance) & (distance < 2.0)
        if int(valid.sum()) >= 12 and float(np.median(distance[valid])) < 1.0:
            adjacency.setdefault(edge.source, set()).add(edge.target)
            adjacency.setdefault(edge.target, set()).add(edge.source)
            errors.extend(distance[valid].tolist())
    connected = {anchor}
    pending = [anchor]
    while pending:
        for i in adjacency.get(pending.pop(), set()) - connected:
            connected.add(i)
            pending.append(i)
    if len(connected) < 2:
        raise InvalidInputError("全景星点匹配图不连通；请增加有共同天区的照片")
    all_rotations = tuple(
        Rotation.from_rotvec(a * (t - seconds[anchor])).as_matrix() for t in seconds
    )
    return SkyFit(
        cam,
        a,
        all_rotations,
        tuple(sorted(connected)),
        float(np.sqrt(np.mean(np.square(errors)))),
        len(selected),
    )


@dataclass(frozen=True)
class SphereBounds:
    """天球范围（弧度）；经度允许跨越 ±π，纬度向上为正。"""

    longitude: float
    latitude: float
    longitude_span: float
    latitude_span: float

    def rays(self, x: npt.ArrayLike, y: npt.ArrayLike, width: int, height: int) -> F64:
        """输出像素中心 → ``(..., 3)`` float64 单位射线。"""
        lon = self.longitude + (np.asarray(x) + 0.5) * self.longitude_span / width
        lat = self.latitude - (np.asarray(y) + 0.5) * self.latitude_span / height
        return np.stack(
            [np.sin(lon) * np.cos(lat), -np.sin(lat), np.cos(lon) * np.cos(lat)], axis=-1
        )

    def pixels(self, rays: F64, width: int, height: int) -> tuple[F32, F32]:
        """单位射线 → 浮点像素，保留跨经度接缝的连续性。"""
        center = self.longitude + self.longitude_span / 2
        lon = (
            center
            + (np.arctan2(rays[..., 0], rays[..., 2]) - center + math.pi) % (2 * math.pi)
            - math.pi
        )
        lat = np.arctan2(-rays[..., 1], np.hypot(rays[..., 0], rays[..., 2]))
        x = (lon - self.longitude) / self.longitude_span * width - 0.5
        y = (self.latitude - lat) / self.latitude_span * height - 0.5
        return x.astype(np.float32), y.astype(np.float32)


def sky_bounds(rays: F64, *, margin: float = 0.01) -> SphereBounds:
    """实际天空足迹 ``(N, 3)`` 的球面包围范围，未观测区另由覆盖蒙版标记。"""
    if len(rays) == 0:
        raise InvalidInputError("没有有效天空覆盖")
    lon = np.sort(np.arctan2(rays[:, 0], rays[:, 2]) % (2 * math.pi))
    gaps = np.diff(np.r_[lon, lon[0] + 2 * math.pi])
    gap = int(np.argmax(gaps))
    start = float(lon[(gap + 1) % len(lon)]) - margin
    span = min(2 * math.pi, 2 * math.pi - float(gaps[gap]) + 2 * margin)
    lat = np.arctan2(-rays[:, 1], np.hypot(rays[:, 0], rays[:, 2]))
    top, bottom = (
        min(math.pi / 2, float(lat.max()) + margin),
        max(-math.pi / 2, float(lat.min()) - margin),
    )
    return SphereBounds(start, top, max(span, margin), max(top - bottom, margin))


def view_rays(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    width: int,
    height: int,
    projection: Projection,
    fov: float,
    yaw: float = 0,
    pitch: float = 0,
    roll: float = 0,
) -> F64:
    """取景像素 → 相机方向，角度均为弧度，支持三种投影。"""
    xx, yy = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    xx, yy = xx - (width - 1) / 2, yy - (height - 1) / 2
    if not 0 < fov <= 2 * math.pi or (projection == "rectilinear" and fov >= math.pi):
        raise InvalidInputError("所选投影不支持此水平视场")
    if projection == "rectilinear":
        focal = width / (2 * math.tan(fov / 2))
        rays = np.stack([xx / focal, yy / focal, np.ones_like(xx)], axis=-1)
    elif projection == "cylindrical":
        theta = xx * fov / width
        rays = np.stack([np.sin(theta), yy * fov / width, np.cos(theta)], axis=-1)
    else:
        if fov * height / width > math.pi:
            raise InvalidInputError("等距柱状投影的垂直视场不能超过180度")
        theta, phi = xx * fov / width, -yy * fov / width
        rays = np.stack(
            [np.sin(theta) * np.cos(phi), -np.sin(phi), np.cos(theta) * np.cos(phi)], axis=-1
        )
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    rotation = Rotation.from_euler("yxz", [yaw, pitch, roll]).as_matrix()
    return np.asarray(rays @ rotation.T, dtype=np.float64)


def sample_region(
    image: npt.NDArray[np.generic], x: F32, y: F32, *, nearest: bool = False, binary: bool = False
) -> F32:
    """有界采样memmap，返回float32；binary在插值前将覆盖次数转为0/1。"""
    h, w = image.shape[:2]
    valid = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)
    shape = (*x.shape, *image.shape[2:])
    if not valid.any():
        return np.zeros(shape, np.float32)
    xa, xb = max(0, int(x[valid].min()) - 2), min(w, math.ceil(float(x[valid].max())) + 3)
    ya, yb = max(0, int(y[valid].min()) - 2), min(h, math.ceil(float(y[valid].max())) + 3)
    # OpenCV remap 的输入和输出边长须小于32767；巨大跨缝范围用有界邻域求值。
    if xb - xa >= 32767 or yb - ya >= 32767 or (xb - xa) * (yb - ya) > x.size * 16:
        safe_x = np.clip(np.nan_to_num(x), 0, w - 1)
        safe_y = np.clip(np.nan_to_num(y), 0, h - 1)
        if nearest:
            result = np.asarray(
                image[np.rint(safe_y).astype(int), np.rint(safe_x).astype(int)], dtype=np.float32
            )
            if binary:
                result = (result > 0).astype(np.float32)
        else:
            ix, iy = np.floor(safe_x).astype(int), np.floor(safe_y).astype(int)
            jx, jy = np.minimum(ix + 1, w - 1), np.minimum(iy + 1, h - 1)
            dx, dy = safe_x - ix, safe_y - iy
            if image.ndim == 3:
                dx, dy = dx[..., None], dy[..., None]
            a, b, c, d = (
                np.asarray(image[v, u], dtype=np.float32)
                for v, u in ((iy, ix), (iy, jx), (jy, ix), (jy, jx))
            )
            if binary:
                a, b, c, d = ((value > 0).astype(np.float32) for value in (a, b, c, d))
            result = np.asarray(
                a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) + c * (1 - dx) * dy + d * dx * dy,
                dtype=np.float32,
            )
    else:
        region = np.asarray(image[ya:yb, xa:xb], dtype=np.float32)
        if binary:
            region = (region > 0).astype(np.float32)
        result = np.asarray(
            cv2.remap(
                region,
                np.where(valid, x - xa, -10).astype(np.float32),
                np.where(valid, y - ya, -10).astype(np.float32),
                cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            ),
            dtype=np.float32,
        ).reshape(shape)
    result[~valid] = 0
    return result
