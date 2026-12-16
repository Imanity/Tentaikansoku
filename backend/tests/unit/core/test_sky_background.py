"""全序列天空：天空自平场暗角、相机静止残差与辅助函数（合成数据，断言精度指标）。"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from tentaikansoku.core.align.camera import CameraModel, rotation_matrix
from tentaikansoku.core.align.view import ViewGeometry, frame_outline_rays
from tentaikansoku.core.sky_background import (
    Vignetting,
    edge_weight,
    fill_missing,
    fit_static_vignetting,
    static_residual,
    warp_to_view,
)

CAMERA = CameraModel(160, 120, 110.0, 79.5, 59.5)


def _sky_view(camera: CameraModel, rotations: list[npt.NDArray[np.float64]]) -> ViewGeometry:
    """覆盖全部帧的等距柱状视角（与 sky_atlas 相同的构造）。"""
    focal = camera.focal_px
    base = ViewGeometry("equirectangular", 2, 2, focal, 0.0, 0.0, camera)
    rays = np.concatenate([frame_outline_rays(camera) @ r.T for r in rotations])
    bounds = base.plane_bounds(rays)
    assert bounds is not None
    x0, y0, x1, y1 = bounds
    width = math.ceil((x1 - x0) * focal) + 5
    height = math.ceil((y1 - y0) * focal) + 5
    return ViewGeometry(
        "equirectangular", width, height, focal, 2 - x0 * focal, 2 - y0 * focal, camera
    )


def _sky(rays: npt.NDArray[np.float64]) -> npt.NDArray[np.float32]:
    """天球上的平滑结构（几团「银河」）+ 稀疏星点，单位方向 ``(N, 3)`` → ``(N,)``。"""
    rng = np.random.default_rng(3)
    centers = rng.normal(size=(6, 3)) * [0.4, 0.4, 0.1] + [0, 0, 1]
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    value = np.full(len(rays), 0.02)
    for c, a in zip(centers, rng.uniform(0.004, 0.012, 6), strict=True):
        value += a * np.exp(-np.sum((rays - c) ** 2, axis=1) / 0.02)
    stars = rng.normal(size=(400, 3)) * [0.5, 0.5, 0.1] + [0, 0, 1]
    stars /= np.linalg.norm(stars, axis=1, keepdims=True)
    for s in stars[::4]:
        value += 0.05 * np.exp(-np.sum((rays - s) ** 2, axis=1) / 2e-5)
    return value.astype(np.float32)


def test_static_residual_reduces_horizon_halo() -> None:
    """地平线上方的静止光晕被星空对齐抹开：低覆盖带（曾被地景遮挡）比高覆盖区偏亮。

    只随转动不变的分量本来分不清，也不会被抹开；这里直接比较光晕偏差（低覆盖带 − 高覆盖区）。
    """
    axis = np.array([0.6, -0.6, -0.53])  # 天极斜在一侧：地平线附近的星有上下运动（升落）
    rotations = [rotation_matrix(axis, math.radians(a)) for a in np.linspace(-9, 9, 41)]
    h, w = CAMERA.height, CAMERA.width
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    rays = CAMERA.pixel_to_ray(xs.ravel(), ys.ravel())
    skyline = 90
    glow = 0.03 * np.exp(-np.clip(skyline - ys, 0, None) / 12.0)
    glow3 = np.repeat(glow[..., None], 3, axis=2).astype(np.float32)
    frames = []
    for r in rotations:
        f = _sky(rays @ r.T).reshape(h, w)[..., None] + glow3
        f[skyline:] = np.nan  # 地景
        frames.append(f.astype(np.float32))
    view = _sky_view(CAMERA, rotations)
    vy, vx = np.mgrid[0 : view.height, 0 : view.width].astype(np.float64)
    truth = _sky(view.pixel_to_ray(vx.ravel(), vy.ravel())).reshape(view.height, view.width)

    def halo(static: npt.NDArray[np.float32]) -> float:
        layers = np.stack(
            [
                warp_to_view(f - static, CAMERA, r, view)[..., 1]
                for f, r in zip(frames, rotations, strict=True)
            ]
        )
        count = np.isfinite(layers).sum(axis=0)
        with np.errstate(invalid="ignore"):
            err = np.nanmean(layers, axis=0) - truth
        low = (count >= 3) & (count < 0.8 * len(frames))
        high = count >= 0.95 * len(frames)
        return float(np.nanmean(err[low]) - np.nanmean(err[high]))

    static = static_residual(lambda i: frames[i], rotations, CAMERA, view)
    before = halo(np.zeros_like(glow3))
    assert before > 0.003
    assert halo(static) < 0.6 * before
    assert np.isfinite(static).all()


def test_static_residual_is_near_zero_without_static_light() -> None:
    """没有静止光（只有噪声、地景遮挡和一颗流星）时接近 0，地景内也有定义。"""
    rotations = [rotation_matrix([0, 1, 0], math.radians(a)) for a in np.linspace(-6, 6, 9)]
    ys, xs = np.mgrid[0 : CAMERA.height, 0 : CAMERA.width].astype(np.float64)
    rays = CAMERA.pixel_to_ray(xs.ravel(), ys.ravel())
    rng = np.random.default_rng(5)
    frames = []
    for k, r in enumerate(rotations):
        f = np.repeat(_sky(rays @ r.T).reshape(CAMERA.height, CAMERA.width, 1), 3, axis=2)
        f = f + rng.normal(0.0, 0.002, f.shape)
        if k == 4:
            f[40:42, 20:120] += 0.2  # 流星：只在一帧里，按离群剔除
        f[90:] = np.nan  # 地景
        frames.append(f.astype(np.float32))
    view = _sky_view(CAMERA, rotations)
    static = static_residual(lambda i: frames[i], rotations, CAMERA, view)
    assert np.isfinite(static).all()  # 地景内由附近值补齐
    sky = np.abs(static[2:85, 2:-2])
    assert float(np.percentile(sky, 99)) < 0.002
    assert float(np.abs(static[38:44, 20:120]).max()) < 0.004  # 流星没有留在静止残差里


def test_static_residual_skips_tiny_rotation() -> None:
    rotations = [rotation_matrix([0, 1, 0], math.radians(a)) for a in np.linspace(0, 0.5, 5)]
    frames = [np.full((CAMERA.height, CAMERA.width, 3), 0.02, dtype=np.float32)] * 5
    view = _sky_view(CAMERA, rotations)
    static = static_residual(lambda i: frames[i], rotations, CAMERA, view)
    assert not static.any()


def test_fill_missing_keeps_valid_values_and_fills_gaps() -> None:
    field = np.zeros((40, 50, 3), dtype=np.float32)
    field[..., 0] = np.linspace(0, 1, 50)[None, :]
    valid = np.ones((40, 50), dtype=bool)
    valid[25:] = False
    out = fill_missing(np.where(valid[..., None], field, np.nan).astype(np.float32), valid)
    assert np.array_equal(out[valid], field[valid])
    assert np.isfinite(out).all()
    # 缺失区按附近的水平梯度延伸
    assert abs(float(out[30, 10, 0]) - float(field[30, 10, 0])) < 0.05


def test_edge_weight_fades_to_zero_at_border() -> None:
    w = edge_weight([-1.0, -0.5, 5.0, 10.0, 50.0, np.nan], [50.0] * 6, 100, 100, margin=10.0)
    assert w[0] == 0.0
    assert w[1] == 0.0
    assert w[5] == 0.0
    assert 0.0 < w[2] < 1.0
    assert w[3] == 1.0
    assert w[4] == 1.0


def test_static_vignetting_recovers_corner_falloff() -> None:
    full = CameraModel.from_focal_35mm(7008, 4672, 14.0)
    small = CameraModel(700, 467, full.focal_px / 10.0, 349.5, 233.0)
    truth = Vignetting(-0.55, -0.15, full.cx, full.cy, math.hypot(full.width, full.height) / 2)
    ys, xs = np.mgrid[0 : small.height, 0 : small.width].astype(np.float64)
    fx, fy = (xs + 0.5) * 10 - 0.5, (ys + 0.5) * 10 - 0.5
    sky = 0.03 * (1.0 + 0.3 * (ys / small.height))  # 竖直梯度（光害）
    background = (sky / truth.gain(fx, fy)).astype(np.float32)
    use = np.ones_like(background, dtype=bool)
    use[:3], use[-3:], use[:, :3], use[:, -3:] = False, False, False, False
    fit = fit_static_vignetting(background, use, small, full)
    assert fit is not None
    assert abs(fit.corner_stops - truth.corner_stops) < 0.08


def test_static_vignetting_rejects_brightening_corners() -> None:
    full = CameraModel.from_focal_35mm(7008, 4672, 24.0)
    small = CameraModel(700, 467, full.focal_px / 10.0, 349.5, 233.0)
    ys, xs = np.mgrid[0 : small.height, 0 : small.width].astype(np.float64)
    r2 = ((xs - 349.5) ** 2 + (ys - 233.0) ** 2) / (349.5**2 + 233.0**2)
    background = (0.03 * (1.0 + 0.5 * r2)).astype(np.float32)  # 四角反而更亮：不是暗角
    use = np.ones_like(background, dtype=bool)
    assert fit_static_vignetting(background, use, small, full) is None
