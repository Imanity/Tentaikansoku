"""局部修正的精度、留出验证、逆变换与长距离相对变换回归。"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.align.residual import ResidualGrid, fit_residual_grid
from tentaikansoku.core.align.transform import (
    HomographyTransform,
    ResidualTransform,
    RotationTransform,
    ScaledTransform,
    relative_transform,
)
from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.stack.warp import InverseMap


def test_smooth_error_is_reduced_on_independent_stars() -> None:
    rng = np.random.default_rng(12)
    xy = rng.uniform([20, 20], [1980, 1380], (1800, 2))
    truth = np.c_[0.8 * np.sin(xy[:, 0] / 500), 0.7 * np.cos(xy[:, 1] / 400)]
    observed = truth + rng.normal(0, 0.07, truth.shape)
    observed[::29] += rng.normal(0, 1, (len(observed[::29]), 2))
    fit = fit_residual_grid(xy, xy + observed, 2000, 1400)
    assert fit is not None
    assert fit.validation_after < 0.2
    assert fit.validation_after < fit.validation_before * 0.4
    dx, dy = fit.grid.evaluate(xy[:, 0], xy[:, 1])
    error = np.linalg.norm(np.c_[dx, dy] - truth, axis=1)
    assert np.quantile(error, 0.9) < 0.17
    assert np.max(np.linalg.norm(fit.grid.offsets, axis=2)) <= 3


def test_noise_only_small_error_and_spatially_sparse_matches_do_not_add_a_grid() -> None:
    rng = np.random.default_rng(5)
    xy = rng.uniform([0, 0], [2000, 1400], (900, 2))
    assert fit_residual_grid(xy, xy + rng.normal(0, 0.03, xy.shape), 2000, 1400) is None
    assert fit_residual_grid(xy, xy + rng.normal(0, 0.4, xy.shape), 2000, 1400) is None
    assert fit_residual_grid(xy[:100], xy[:100] + 1, 2000, 1400) is None
    cluster = rng.uniform([0, 0], [100, 100], (900, 2))
    assert fit_residual_grid(cluster, cluster + 1, 2000, 1400) is None


def _transform() -> ResidualTransform:
    x, y = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 9))
    grid = ResidualGrid(2000, 1400, np.stack([np.sin(x * 3) * 1.5, np.cos(y * 3)], axis=-1))
    return ResidualTransform(
        HomographyTransform(np.array([[1.0, 0, 12], [0, 1.0, -7], [0, 0, 1.0]])), grid
    )


def test_inverse_scaled_and_relative_coordinates_are_consistent() -> None:
    transform = _transform()
    rng = np.random.default_rng(3)
    xy = rng.uniform([100, 100], [1800, 1200], (300, 2))
    qx, qy = transform.to_reference(xy[:, 0], xy[:, 1])
    sx, sy = transform.from_reference(qx, qy)
    assert np.max(np.hypot(sx - xy[:, 0], sy - xy[:, 1])) < 1e-6
    small = ScaledTransform(transform, 0.3)
    px = (xy[:, 0] + 0.5) * 0.3 - 0.5
    py = (xy[:, 1] + 0.5) * 0.3 - 0.5
    rx, ry = small.to_reference(px, py)
    assert np.max(abs(rx - ((qx + 0.5) * 0.3 - 0.5))) < 1e-9
    assert np.max(abs(ry - ((qy + 0.5) * 0.3 - 0.5))) < 1e-9
    target = HomographyTransform(np.array([[1.0, 0, -8], [0, 1.0, 4], [0, 0, 1.0]]))
    relative = relative_transform(target, transform)
    tx, ty = relative.to_reference(xy[:, 0], xy[:, 1])
    bx, by = relative.from_reference(tx, ty)
    assert np.max(np.hypot(bx - xy[:, 0], by - xy[:, 1])) < 1e-6
    assert np.allclose(tx, qx + 8)
    assert np.allclose(ty, qy - 4)
    target2 = ResidualTransform(target, ResidualGrid(2000, 1400, -0.5 * transform.grid.offsets))
    relative2 = relative_transform(target2, transform)
    tx, ty = relative2.to_reference(xy[:, 0], xy[:, 1])
    expected = target2.from_reference(qx, qy)
    assert np.allclose([tx, ty], expected, atol=1e-6)
    bx, by = relative2.from_reference(tx, ty)
    assert np.max(np.hypot(bx - xy[:, 0], by - xy[:, 1])) < 1e-6


def test_coarse_warp_map_preserves_local_correction_precision() -> None:
    transform = _transform()
    coarse = InverseMap(transform, 2000, 1400)
    mx, my = coarse.rows(333, 334, 200, 1800)
    x = np.arange(200, 1800, dtype=float)
    exact_x, exact_y = transform.from_reference(x, np.full_like(x, 333))
    assert np.max(np.hypot(mx[0] - exact_x, my[0] - exact_y)) < 0.01


def test_far_outside_grid_is_zero_and_relative_rotation_preserves_ray_hemisphere() -> None:
    grid = _transform().grid
    assert np.allclose(grid.evaluate(np.array([-10000.0, 10000]), np.array([0.0, 0.0])), 0)
    camera = CameraModel(2000, 1400, 800, 999.5, 699.5)
    source = RotationTransform(camera, Rotation.from_euler("y", 150, degrees=True).as_matrix())
    target = RotationTransform(camera, Rotation.from_euler("y", 145, degrees=True).as_matrix())
    corrected = ResidualTransform(source, grid)
    expected = relative_transform(target, source)
    actual = relative_transform(target, corrected)
    x, y = np.array([600.0, 900.0, 1200.0]), np.array([400.0, 600.0, 800.0])
    assert np.allclose(actual.to_reference(x, y), expected.to_reference(x, y), atol=1e-6)


def test_invalid_or_folding_grid_is_rejected_and_nan_coordinates_are_safe() -> None:
    with pytest.raises(InvalidInputError):
        ResidualGrid(10, 10, np.array([[[3.0, 0], [-3.0, 0]], [[3.0, 0], [-3.0, 0]]]))
    dx, dy = _transform().grid.evaluate(np.array([np.nan, np.inf]), np.array([1.0, 1.0]))
    assert np.all(dx == 0)
    assert np.all(dy == 0)
    x, y = _transform().to_reference(200.0, 300.0)
    sx, sy = _transform().from_reference(x, y)
    assert float(sx) == pytest.approx(200.0)
    assert float(sy) == pytest.approx(300.0)
