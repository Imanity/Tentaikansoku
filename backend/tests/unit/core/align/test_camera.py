"""相机模型：径向畸变的折返范围。"""

from __future__ import annotations

import math

import numpy as np

from tentaikansoku.core.align.camera import CameraModel


def test_rays_beyond_the_distortion_fold_are_not_imaged() -> None:
    cam = CameraModel.from_focal_35mm(640, 420, 14.0, k1=-0.02)
    assert math.isclose(cam.max_r2, 1.0 / 0.06)
    # 视场内的方向正常成像；约 82° 离轴的方向按多项式会折返到画面中央，应被拒绝
    inside = np.array([[0.3, -0.2, 1.0]])
    folded = np.array([[7.0, 0.0, 1.0]])
    x, y = cam.ray_to_pixel(inside)
    assert np.isfinite(x).all()
    assert np.isfinite(y).all()
    raw = 7.0 * (1.0 - 0.02 * 49.0) * cam.focal_px + cam.cx
    assert 0 <= raw < cam.width  # 不加限制时它会落在画面内
    assert np.isnan(cam.ray_to_pixel(folded)[0]).all()


def test_fold_radius_with_two_coefficients() -> None:
    assert CameraModel(100, 100, 50.0, 49.5, 49.5).max_r2 == math.inf
    assert CameraModel(100, 100, 50.0, 49.5, 49.5, k1=0.05).max_r2 == math.inf
    # k2 > 0 抵消了 k1 < 0：导数始终为正，不折返
    assert CameraModel(100, 100, 50.0, 49.5, 49.5, k1=-0.03, k2=0.004).max_r2 == math.inf
    cam = CameraModel(100, 100, 50.0, 49.5, 49.5, k1=-0.1, k2=0.002)
    u = cam.max_r2
    assert math.isfinite(u)
    assert abs(1 + 3 * cam.k1 * u + 5 * cam.k2 * u * u) < 1e-9
    # 折返点以内导数为正（单调）
    us = np.linspace(0, u * 0.999, 50)
    assert (1 + 3 * cam.k1 * us + 5 * cam.k2 * us * us > 0).all()
