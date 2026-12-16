"""外部 Hα 原型：绝对天球拟合、全天 CAR 采样与线性融合（POST-11）。"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
from scipy.ndimage import maximum_filter, white_tophat
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.errors import InvalidInputError

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
# ICRS → Galactic，IAU J2000；与 Astropy 的坐标转换在测试中独立核对。
_EQ_GAL = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [0.4941094278755837, -0.4448296299600112, 0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, 0.4559837761750669],
    ]
)


@dataclass(frozen=True)
class SkyFit:
    """相机射线的行向量右乘 rotation，得到 ICRS 单位向量。"""

    camera: CameraModel
    rotation: F64
    residual_px: F64


def radec_vectors(radec: F64) -> F64:
    """赤经赤纬 ``(N, 2)`` 度 → ICRS ``(N, 3)`` float64 单位向量。"""
    ra, dec = np.deg2rad(radec).T
    return np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))


def fit_sky(xy: F64, sky: F64, camera: CameraModel) -> SkyFit:
    """用已识别恒星拟合姿态、焦距、径向畸变与主点。

    Args:
        xy: (N, 2) float64，照片上的像素中心 (x, y)。
        sky: (N, 3) float64，已匹配的 ICRS 单位向量。
        camera: 初始相机，至少需要 12 颗分布在视场内的恒星。
    """
    if xy.ndim != 2 or xy.shape[1] != 2 or sky.shape != (len(xy), 3) or len(xy) < 12:
        raise InvalidInputError("天球拟合至少需要 12 组匹配恒星")
    if not np.isfinite(xy).all() or not np.isfinite(sky).all():
        raise InvalidInputError("天球拟合输入包含非有限数")
    rays = camera.pixel_to_ray(xy[:, 0], xy[:, 1])
    u, _, vt = np.linalg.svd(rays.T @ sky)
    r = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    initial = np.r_[
        Rotation.from_matrix(r).as_rotvec(),
        np.log(camera.focal_px),
        camera.k1,
        camera.k2,
        camera.cx,
        camera.cy,
    ]

    def unpack(p: F64) -> tuple[CameraModel, F64]:
        c = replace(
            camera,
            focal_px=float(np.exp(p[3])),
            k1=float(p[4]),
            k2=float(p[5]),
            cx=float(p[6]),
            cy=float(p[7]),
        )
        return c, Rotation.from_rotvec(p[:3]).as_matrix()

    def residual(p: F64) -> F64:
        c, rotation = unpack(p)
        x, y = c.ray_to_pixel(sky @ rotation.T)
        return np.nan_to_num(np.column_stack((x, y)) - xy, nan=1e6).ravel()

    lower = [-np.inf] * 3 + [
        np.log(camera.focal_px * 0.7),
        -0.2,
        -0.05,
        camera.cx - camera.width * 0.05,
        camera.cy - camera.height * 0.05,
    ]
    upper = [np.inf] * 3 + [
        np.log(camera.focal_px * 1.3),
        0.2,
        0.05,
        camera.cx + camera.width * 0.05,
        camera.cy + camera.height * 0.05,
    ]
    fitted = least_squares(
        residual, initial, bounds=(lower, upper), loss="soft_l1", f_scale=1.0, max_nfev=200
    )
    c, rotation = unpack(fitted.x)
    errors = np.linalg.norm(residual(fitted.x).reshape(-1, 2), axis=1)
    if not fitted.success or not np.isfinite(errors).all():
        raise InvalidInputError("天球拟合未收敛")
    return SkyFit(c, rotation, errors)


def galactic_pixels(camera: CameraModel, rotation: F64, xy: F64) -> F64:
    """像素 ``(N, 2)`` → 银河经纬度 ``(N, 2)``（度，l∈[-180,180]）。"""
    return galactic_rays(camera.pixel_to_ray(xy[:, 0], xy[:, 1]), rotation)


def galactic_rays(rays: F64, rotation: F64) -> F64:
    """基准相机坐标的单位射线 ``(N, 3)`` → 银河经纬度 ``(N, 2)``（度）；无效射线为 NaN。"""
    gal = rays @ rotation @ _EQ_GAL.T
    return np.column_stack(
        (
            np.rad2deg(np.arctan2(gal[:, 1], gal[:, 0])),
            np.rad2deg(np.arcsin(np.clip(gal[:, 2], -1, 1))),
        )
    )


def sample_car(
    values: F32, errors: F32, flags: npt.NDArray[np.uint8], pixels: F64
) -> tuple[F32, F32, F32]:
    """双线性采样全天 CAR；经度环绕，任一邻点无效则权重为零。

    Args:
        values: (H, W) float32 Rayleigh，不归一化、不翻转 FITS 行。
        errors: 同形状 float32 Rayleigh。
        flags: 同形状 uint8，Finkbeiner 位掩码；排除饱和 / 亮源 / 大目标位 4–6。
        pixels: (N, 2) float64，0 起始的源 FITS (x, y)。
    """
    if values.shape != errors.shape or values.shape != flags.shape or values.ndim != 2:
        raise InvalidInputError("巡天强度、误差和标志图尺寸必须相同")
    h, w = values.shape
    finite = np.isfinite(pixels).all(axis=1)
    p = np.where(finite[:, None], pixels, 0)
    x, y = p.T
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    valid = finite & (y >= 0) & (y <= h - 1)
    signal = np.zeros(len(pixels), np.float64)
    uncertainty = np.zeros(len(pixels), np.float64)
    for dx, dy, weight in [
        (0, 0, (1 - fx) * (1 - fy)),
        (1, 0, fx * (1 - fy)),
        (0, 1, (1 - fx) * fy),
        (1, 1, fx * fy),
    ]:
        xx, yy = (x0 + dx) % w, np.clip(y0 + dy, 0, h - 1)
        v, e, f = values[yy, xx], errors[yy, xx], flags[yy, xx]
        good = np.isfinite(v) & np.isfinite(e) & (e >= 0) & ((f & 0b1110000) == 0) & ((f & 7) != 0)
        valid &= good | (weight < 1e-12)
        signal += np.where(good, v, 0) * weight
        # 误差图视为局部上界；巡天像素相关，不用独立噪声的 sqrt(sum(w²e²))。
        uncertainty += np.where(good, e, 0) * weight
    return (
        np.where(valid, signal, 0).astype(np.float32),
        np.where(valid, uncertainty, 0).astype(np.float32),
        valid.astype(np.float32),
    )


def star_transmission(image: F32, *, size: int = 13, threshold: float) -> F32:
    """小尺度亮结构保护：RGB (H,W,3) float32 → (H,W) float32，星核为零。

    分条时调用方须带至少 size 像素的上下文；结果不依赖整幅图统计。
    """
    lum = image.mean(axis=2)
    points = white_tophat(lum, size=size) > max(threshold, 1e-8)
    return np.asarray(1.0 - maximum_filter(points.astype(np.float32), size=5), dtype=np.float32)


def fuse_halpha(image: F32, signal: F32, weight: F32, *, strength: float, scale: float) -> F32:
    """RGB 线性图 (H,W,3) + 无量纲 Hα / 权重 (H,W) → float32 RGB。

    只加可见发射；以洋红偏红的显示配色表达窄带层，不声称光度标定。
    无效区域显式归零，强度 0 位精确恢复，地景权重 0 保持原像素。
    """
    if not 0 <= strength <= 1 or not np.isfinite(scale) or scale < 0:
        raise InvalidInputError("Hα 强度须为 0–1，尺度须为非负有限数")
    if signal.shape != image.shape[:2] or weight.shape != signal.shape:
        raise InvalidInputError("Hα 图层与权重必须与 RGB 尺寸相同")
    if strength == 0:
        return image.copy()
    valid = np.isfinite(signal) & np.isfinite(weight) & (weight > 0)
    addition = np.where(valid, np.maximum(signal, 0) * np.clip(weight, 0, 1), 0)
    color = np.array([1.0, 0.12, 0.28], np.float32)
    return (image + addition[..., None] * np.float32(strength * scale) * color).astype(np.float32)


def apply_enhancement(image: F32, enhancement: F32, strength: float) -> F32:
    """将无强度增强层加到 RGB，局部草稿与最终成片共用相同加法顺序。

    Args:
        image: (H,W,3) float32 linear RGB。
        enhancement: (H,W) float32 linear 单通道，已含保护 / 来源有效性。
        strength: 0–1 的图层强度。
    """
    return fuse_halpha(image, enhancement, np.ones_like(enhancement), strength=strength, scale=1)


def coverage_weight(
    support: F64, width: int, height: int, full_width: int, full_height: int
) -> F32:
    """匹配星的凸包内渐隐权重，(H,W) float32；无空间支持时不外推。"""
    import cv2
    from scipy.ndimage import distance_transform_edt

    mask = np.zeros((height, width), np.uint8)
    if len(support) >= 3:
        vertices = (support + 0.5) * np.array([width / full_width, height / full_height]) - 0.5
        cv2.fillConvexPoly(mask, np.rint(vertices).astype(np.int32), 1)
    distance = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    return np.asarray(np.clip((distance - 1) / max(3, width * 0.007), 0, 1), dtype=np.float32)


def validity_weight(valid: F32, *, feather: float = 3) -> F32:
    """在有效数据内部渐隐，坏区内部严格零，不修补或生成巡天信号。"""
    from scipy.ndimage import distance_transform_edt

    good = np.isfinite(valid) & (valid > 0.999)
    distance = distance_transform_edt(np.pad(good, 1))[1:-1, 1:-1]
    return np.asarray(np.clip((distance - 1) / feather, 0, 1), dtype=np.float32)
