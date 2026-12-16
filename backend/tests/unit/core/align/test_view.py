"""输出视角：投影往返、原相机视角退化、天空随时间转动、地景静止、地平线校平。"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from tentaikansoku.core.align.camera import CameraModel, rotation_matrix
from tentaikansoku.core.align.residual import ResidualGrid
from tentaikansoku.core.align.transform import ResidualTransform, RotationTransform
from tentaikansoku.core.align.view import (
    PROJECTIONS,
    ComposedTransform,
    GroundViewTransform,
    SkyViewTransform,
    ViewGeometry,
    fit_horizon,
    frame_outline_rays,
    level_rotation,
    orientation,
    sky_view_transform,
)
from tentaikansoku.core.errors import InvalidInputError

CAMERA = CameraModel.from_focal_35mm(1200, 800, 14.0, k1=-0.03, k2=0.004)


def _view(projection: str, **kw: float) -> ViewGeometry:
    base = ViewGeometry.native(CAMERA)
    return replace(base, projection=projection, width=1600, height=1000, cx=800, cy=500, **kw)  # type: ignore[arg-type]


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_projection_round_trip(projection: str) -> None:
    view = _view(projection, rotation=orientation(0.2, 0.1, -0.05))
    ys, xs = np.mgrid[100:900:37, 100:1500:41]
    rays = view.pixel_to_ray(xs.ravel(), ys.ravel())
    ok = np.isfinite(rays).all(axis=1)
    assert ok.mean() > 0.9
    x, y = view.ray_to_pixel(rays[ok])
    assert np.nanmax(np.hypot(x - xs.ravel()[ok], y - ys.ravel()[ok])) < 1e-6


def test_orientation_signs() -> None:
    forward = np.array([0.0, 0.0, 1.0])
    assert (orientation(0.3, 0, 0) @ forward)[0] > 0  # yaw → 右
    assert (orientation(0, 0.3, 0) @ forward)[1] < 0  # pitch → 上（y 向下）
    right = np.array([1.0, 0.0, 0.0])
    assert (orientation(0, 0, 0.2) @ right)[1] > 0


def test_native_view_is_identity_for_frame_transform() -> None:
    r = rotation_matrix([0.1, 0.9, 0.3], math.radians(3.0))
    frame = RotationTransform(CAMERA, r)
    view = ViewGeometry.native(CAMERA)
    assert view.is_native
    assert sky_view_transform(view, frame) is frame
    ground = GroundViewTransform(view)
    x, y = ground.from_reference(np.array([3.0, 500.0]), np.array([7.0, 400.0]))
    assert np.allclose(x, [3, 500])
    assert np.allclose(y, [7, 400])


def test_sky_rotation_at_view_time_matches_frame_rotation() -> None:
    """显示时刻等于某帧拍摄时刻时，视角中的天空与该帧原片逐点一致（原相机投影）。"""
    r_f = rotation_matrix([0.1, 0.9, 0.3], math.radians(4.0))
    frame = RotationTransform(CAMERA, r_f)
    view = ViewGeometry.native(CAMERA)
    t = SkyViewTransform(view, frame, sky=r_f)
    ys, xs = np.mgrid[50:750:50, 50:1150:50].astype(np.float64)
    fx, fy = t.from_reference(xs.ravel(), ys.ravel())
    assert np.max(np.hypot(fx - xs.ravel(), fy - ys.ravel())) < 1e-6
    qx, qy = t.to_reference(fx, fy)
    assert np.max(np.hypot(qx - xs.ravel(), qy - ys.ravel())) < 1e-6


def test_residual_grid_path_is_continuous_at_anchor_border() -> None:
    offsets = np.zeros((9, 13, 2))
    offsets[..., 0] = 0.8
    grid = ResidualGrid(CAMERA.width, CAMERA.height, offsets)
    r_f = rotation_matrix([0.0, 1.0, 0.0], math.radians(2.0))
    frame = ResidualTransform(RotationTransform(CAMERA, r_f), grid)
    view = _view("equirectangular", focal=CAMERA.focal_px)
    t = SkyViewTransform(view, frame)
    xs = np.linspace(0, 1599, 4000)
    ys = np.full_like(xs, 500.0)
    fx, _ = t.from_reference(xs, ys)
    ok = np.isfinite(fx) & (fx > -400) & (fx < CAMERA.width + 400)
    assert ok.sum() > 1000
    assert np.max(np.abs(np.diff(fx[ok]))) < 3.0  # 相邻采样点 0.4px，无跳变
    # 往返
    qx, _ = t.to_reference(fx[ok], np.full(ok.sum(), 400.0))
    assert np.isfinite(qx).mean() > 0.9


def test_ground_view_round_trip_and_outline() -> None:
    view = _view("cylindrical", rotation=orientation(0.0, 0.2, 0.0))
    g = GroundViewTransform(view)
    px, py = g.from_reference(np.array([800.0, 900.0]), np.array([500.0, 650.0]))
    qx, qy = g.to_reference(px, py)
    assert np.allclose(qx, [800, 900], atol=1e-6)
    assert np.allclose(qy, [500, 650], atol=1e-6)
    bounds = view.plane_bounds(frame_outline_rays(CAMERA))
    assert bounds is not None
    x0, _, x1, _ = bounds
    # 14mm 全画幅水平视场约 104°；柱面投影横向单位是弧度
    assert 1.7 < x1 - x0 < 2.3


def test_composed_transform() -> None:
    view = _view("stereographic")
    inner = RotationTransform(CAMERA, rotation_matrix([0, 1, 0], 0.05))
    composed = ComposedTransform(GroundViewTransform(view), inner)
    x, y = composed.to_reference(np.array([600.0]), np.array([400.0]))
    bx, by = composed.from_reference(x, y)
    assert abs(bx[0] - 600) < 1e-6
    assert abs(by[0] - 400) < 1e-6


def test_sky_clock_interpolates_and_extrapolates() -> None:
    from tentaikansoku.core.align.view import SkyClock

    axis = np.array([0.1, -0.8, 0.5])
    axis /= np.linalg.norm(axis)
    rate = 7.29e-5
    times = np.arange(0.0, 3600.0, 17.0)
    anchor = times[100]
    rots = [rotation_matrix(axis, rate * (t - anchor)) for t in times]
    clock = SkyClock.fit(times, rots, anchor)
    assert np.allclose(clock.omega / np.linalg.norm(clock.omega), axis, atol=1e-6)
    assert abs(clock.rate - rate) < 1e-9
    for t in (anchor, 1000.5, 4000.0, -500.0):
        assert np.allclose(
            clock.rotation_at(t), rotation_matrix(axis, rate * (t - anchor)), atol=1e-9
        )


# ---------------------------------------------------------------- 地平线校平
# 相机光轴高出地平线 18°，绕光轴倾斜 2.5°（原画面中地平线右端偏高）
TRUE_ELEVATION, TRUE_TILT = math.radians(18.0), math.radians(2.5)
TRUE_LEVEL = level_rotation(TRUE_ELEVATION, TRUE_TILT)


def _horizon_rays(azimuths_deg: np.ndarray) -> np.ndarray:
    """真实地平线上给定方位（相对相机光轴的水平投影）的方向，相机坐标。"""
    a = np.radians(azimuths_deg)
    local = np.stack([np.sin(a), np.zeros_like(a), np.cos(a)], axis=1)
    return local @ TRUE_LEVEL.T


def test_level_rotation_zenith_and_tilt_sign() -> None:
    zenith = TRUE_LEVEL @ np.array([0.0, -1.0, 0.0])
    # 相机抬高：天顶偏向光轴；倾斜 > 0：天顶偏向画面左侧，地平线右端偏高
    assert math.isclose(math.asin(zenith[2]), TRUE_ELEVATION, abs_tol=1e-12)
    assert zenith[0] < 0
    _x, y = ViewGeometry.native(CAMERA).ray_to_pixel(_horizon_rays(np.array([-30.0, 30.0])))
    assert y[1] < y[0]
    assert np.allclose(level_rotation(0.0, 0.0), np.eye(3))


@pytest.mark.parametrize("projection", ["stereographic", "cylindrical", "camera", "fisheye"])
def test_fit_horizon_recovers_attitude_and_levels_view(projection: str) -> None:
    # 当前视角：相对相机光轴转向 12°、下压 8°、旋转 1°（地平线在其中是弯的、斜的）
    view = _view(projection, rotation=orientation(0.21, -0.14, 0.017))
    x, y = view.ray_to_pixel(_horizon_rays(np.array([-28.0, 33.0])))
    assert np.isfinite(x).all()
    assert np.isfinite(y).all()
    fit = fit_horizon(view, x, y)
    assert math.isclose(fit.elevation, TRUE_ELEVATION, abs_tol=1e-9)
    assert math.isclose(fit.tilt, TRUE_TILT, abs_tol=1e-9)

    def leveled(extra_yaw: float = 0.0) -> ViewGeometry:
        q = level_rotation(fit.elevation, fit.tilt) @ orientation(fit.yaw + extra_yaw, 0.0, 0.0)
        return replace(view, rotation=q)

    # 校平后视角中心的方位不变：中心方向的水平投影与原来一致
    def azimuth(v: ViewGeometry) -> float:
        f = TRUE_LEVEL.T @ (v.rotation @ np.array([0.0, 0.0, 1.0]))
        return math.atan2(f[0], f[2])

    assert math.isclose(azimuth(leveled()), azimuth(view), abs_tol=1e-9)
    # 地平线水平地穿过画面中心；之后转向（绕竖直轴）仍然水平
    span = np.linspace(-45.0, 45.0, 19)
    for extra in (0.0, math.radians(35.0)):
        v = leveled(extra)
        _hx, hy = v.ray_to_pixel(_horizon_rays(span + math.degrees(azimuth(v))))
        ok = np.isfinite(hy)
        assert ok.sum() >= 15
        assert np.abs(hy[ok] - v.cy).max() < 1e-6


def test_fit_horizon_uses_many_points_and_view_up_for_sign() -> None:
    view = _view("stereographic")
    x, y = view.ray_to_pixel(_horizon_rays(np.array([-40.0, -10.0, 15.0, 38.0])))
    fit = fit_horizon(view, x, y)
    assert math.isclose(fit.elevation, TRUE_ELEVATION, abs_tol=1e-9)
    # 画面倒置时「上方」随之反转：天顶取另一侧，相机光轴在地平线之下
    flipped = replace(view, rotation=orientation(0.0, 0.0, math.pi))
    fx, fy = flipped.ray_to_pixel(_horizon_rays(np.array([-30.0, 30.0])))
    assert math.isclose(fit_horizon(flipped, fx, fy).elevation, -TRUE_ELEVATION, abs_tol=1e-9)


def test_fit_horizon_rejects_bad_points() -> None:
    view = _view("stereographic")
    x, y = view.ray_to_pixel(_horizon_rays(np.array([10.0, 12.0])))
    with pytest.raises(InvalidInputError):
        fit_horizon(view, x, y)  # 相隔 2°
    with pytest.raises(InvalidInputError):
        fit_horizon(view, [800.0], [500.0])
    with pytest.raises(InvalidInputError):
        fit_horizon(view, [800.0, 1e9], [500.0, 1e9])  # 超出立体投影定义域
