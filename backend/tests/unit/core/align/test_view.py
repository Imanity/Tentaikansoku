"""输出视角：投影往返、原相机视角退化、天空随时间转动、地景静止。"""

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
    frame_outline_rays,
    orientation,
    sky_view_transform,
)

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
