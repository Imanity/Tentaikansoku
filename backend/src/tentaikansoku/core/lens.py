"""镜头校正（IMP-08，algorithms.md §2.3）：按 EXIF 在 lensfun 数据库中找镜头，
给出暗角增益图与换算到对齐相机模型的径向畸变系数。

- **查找**：先按相机型号；数据库里没有该机身（新机型）时，退回到同一厂商、画幅（裁切系数）相同的
  其他机身——镜头的标定与机身无关，只与画幅有关；
- **暗角**：lensfun 的模型 ``1 + k1·r² + k2·r⁴ + k3·r⁶``（``r`` 按半对角线归一化），
  按焦距与光圈插值。
  用 lensfun 自己的插值在低分辨率上算出校正增益图（中心为 1），使用时双线性放大；
- **畸变**：在低分辨率网格上取 lensfun 的校正映射，换算到对齐使用的
  ``(xd, yd) = (xn, yn)·(1 + k1·r² + k2·r⁴)``（``r`` 按焦距归一化），在画面范围内最小二乘拟合。
"""

from __future__ import annotations

from dataclasses import dataclass

import lensfunpy
import numpy as np
import numpy.typing as npt

Float32Array = npt.NDArray[np.float32]
_DISTANCE_M = 1000.0  # 星空：对焦在无穷远
_GAIN_LONG_EDGE = 512
_DEFAULT_APERTURE = 2.8  # 畸变与光圈无关，只为初始化 lensfun


@dataclass(frozen=True)
class LensMatch:
    camera: lensfunpy.Camera
    lens: lensfunpy.Lens
    exact_camera: bool

    @property
    def camera_name(self) -> str:
        return f"{self.camera.maker} {self.camera.model}"

    @property
    def lens_name(self) -> str:
        return f"{self.lens.maker} {self.lens.model}"


_DB: lensfunpy.Database | None = None


def _database() -> lensfunpy.Database:
    global _DB
    if _DB is None:
        _DB = lensfunpy.Database()
    return _DB


def find_lens(
    maker: str | None,
    model: str | None,
    lens_model: str | None,
    *,
    crop_factor: float | None,
) -> LensMatch | None:
    """按 EXIF 找相机与镜头；找不到时返回 ``None``。"""
    if not maker or not lens_model:
        return None
    db = _database()
    cameras = db.find_cameras(maker, model) if model else []
    exact = bool(cameras)
    if not cameras:  # 新机身：同厂商、同画幅的其他机身（镜头标定只与画幅有关）
        crop = crop_factor or 1.0
        cameras = [
            c
            for c in db.cameras
            if c.maker.lower() == maker.lower() and abs(c.crop_factor - crop) < 0.05
        ]
    for camera in cameras:
        lenses = db.find_lenses(camera, None, lens_model)
        if lenses and lenses[0].score > 0:
            return LensMatch(camera=camera, lens=lenses[0], exact_camera=exact)
    return None


def vignetting_gain(
    match: LensMatch, *, focal_mm: float, aperture: float, width: int, height: int
) -> Float32Array | None:
    """暗角校正增益图（中心为 1，四角大于 1），长边约 512；镜头没有暗角标定时返回 ``None``。

    ``width`` / ``height`` 只决定长宽比（模型按归一化半径计算，与分辨率无关）。
    """
    if not match.lens.calib_vignetting:
        return None
    scale = min(1.0, _GAIN_LONG_EDGE / max(width, height))
    w, h = max(8, round(width * scale)), max(8, round(height * scale))
    modifier = lensfunpy.Modifier(match.lens, match.camera.crop_factor, w, h)
    modifier.initialize(
        focal_mm,
        aperture,
        _DISTANCE_M,
        scale=1.0,
        pixel_format=np.float32,
        flags=lensfunpy.ModifyFlags.VIGNETTING,
    )
    gain = np.ones((h, w, 3), np.float32)
    if not modifier.apply_color_modification(gain):
        return None
    mono = gain.mean(axis=2)
    out: Float32Array = (mono / mono[h // 2, w // 2]).astype(np.float32)
    return out


def distortion_coefficients(
    match: LensMatch, *, focal_mm: float, width: int, height: int, focal_px: float
) -> tuple[float, float] | None:
    """把 lensfun 的径向畸变换算到对齐相机模型的 ``(k1, k2)``；没有畸变标定时返回 ``None``。

    直接用 lensfun 的校正映射（校正后像素 → 原图像素）在低分辨率网格上取样，避免各畸变模型
    与归一化约定的差异：``r_d / r_u ≈ m·(1 + k1·r_u² + k2·r_u⁴)``（``r`` 按焦距归一化），
    放大率 ``m`` 由对齐的焦距优化吸收。
    """
    if not match.lens.calib_distortion:
        return None
    scale = min(1.0, _GAIN_LONG_EDGE / max(width, height))
    w, h = max(16, round(width * scale)), max(16, round(height * scale))
    modifier = lensfunpy.Modifier(match.lens, match.camera.crop_factor, w, h)
    modifier.initialize(
        focal_mm,
        _DEFAULT_APERTURE,
        _DISTANCE_M,
        scale=1.0,
        flags=lensfunpy.ModifyFlags.DISTORTION,
    )
    coords = modifier.apply_geometry_distortion()
    if coords is None:
        return None
    f = focal_px * w / width
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    ys, xs = np.mgrid[0:h:4, 0:w:4].astype(np.float64)
    src = np.asarray(coords, np.float64)[::4, ::4]
    ru = np.hypot(xs - cx, ys - cy).ravel() / f
    rd = np.hypot(src[..., 0] - cx, src[..., 1] - cy).ravel() / f
    keep = ru > 0.05 * ru.max()
    ru, ratio = ru[keep], rd[keep] / ru[keep]
    design = np.stack([np.ones_like(ru), ru**2, ru**4], axis=1)
    coef, *_ = np.linalg.lstsq(design, ratio, rcond=None)
    if not np.isfinite(coef).all() or coef[0] <= 0:
        return None
    return float(coef[1] / coef[0]), float(coef[2] / coef[0])
