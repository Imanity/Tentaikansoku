"""PANO-06：局部背景偏差与孔径比误差的蒙特卡洛真值。"""

import json
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
from scipy.ndimage import gaussian_filter

from tentaikansoku.core.stars.photometry import aperture_errors, local_background


def _geometry() -> tuple[
    npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.bool_], npt.NDArray[np.float64]
]:
    yy, xx = np.mgrid[-21:22, -21:22]
    dx, dy = xx - 0.23, yy + 0.31
    ring = (dx * dx + dy * dy >= 14**2) & (dx * dx + dy * dy <= 20**2)
    weights = np.zeros((2, 43, 43))
    for ox in (np.arange(4) + 0.5) / 4 - 0.5:
        for oy in (np.arange(4) + 0.5) / 4 - 0.5:
            weights += ((dx + ox) ** 2 + (dy + oy) ** 2)[None] < np.array([6, 10])[
                :, None, None
            ] ** 2
    return dx, dy, ring, weights / 16


@pytest.mark.parametrize("correlation", [0.0, 0.8, 1.4])
def test_background_and_growth_uncertainties_match_monte_carlo(
    correlation: float, record_property: Callable[[str, object], None]
) -> None:
    rng = np.random.default_rng(904)
    dx, dy, ring, weights = _geometry()
    signal = 0.03 * np.exp(-(dx * dx + dy * dy) / (2 * 1.5**2))
    surface = 0.02 + dx * 0.00003 + dy * 0.00005
    truth = np.einsum("khw,hw->k", weights, signal)
    impulse = np.zeros((67, 67))
    impulse[33, 33] = 1
    norm = float(np.sqrt(np.sum(gaussian_filter(impulse, correlation) ** 2))) if correlation else 1
    flux_z, growth_z, biases = [], [], []
    error_ratios = []
    for _ in range(200):
        noise = rng.normal(0, 0.0003, (67, 67))
        if correlation:
            noise = gaussian_filter(noise, correlation) / norm
        pixels = signal + surface + noise[12:55, 12:55]
        patch = np.repeat(pixels[..., None], 3, axis=2)
        background = local_background(patch, dx, dy, ring)
        assert background is not None
        flux = np.einsum("khw,hwc->kc", weights, patch - background.image).mean(axis=1)
        ratio = float(flux[0] / flux[1])
        error, ratio_error = aperture_errors(weights, background, ratio, float(flux[1]))
        naive_error = background.sigma * np.sqrt(
            np.sum(weights[1] ** 2) + np.sum(weights[1]) ** 2 / np.sum(ring)
        )
        error_ratios.append(error / naive_error)
        flux_z.append((flux[1] - truth[1]) / error)
        growth_z.append((ratio - truth[0] / truth[1]) / ratio_error)
        biases.append(flux[1] / truth[1] - 1)
    # 同时测覆盖和区间宽度，防止用任意放大误差掩盖测光失败。
    for standardized in (np.asarray(flux_z), np.asarray(growth_z)):
        assert 0.8 < np.std(standardized) < 1.2
        assert 0.9 <= np.mean(np.abs(standardized) <= 2) < 0.995
    assert abs(float(np.mean(biases))) < 0.01
    record_property(
        "noise_validation",
        json.dumps(
            {
                "correlation_sigma": correlation,
                "trials": len(flux_z),
                "flux_z_std": float(np.std(flux_z)),
                "growth_z_std": float(np.std(growth_z)),
                "flux_coverage_2sigma": float(np.mean(np.abs(flux_z) <= 2)),
                "growth_coverage_2sigma": float(np.mean(np.abs(growth_z) <= 2)),
                "flux_relative_bias": float(np.mean(biases)),
                "error_ratio_to_independent_median": float(np.median(error_ratios)),
            }
        ),
    )


def test_background_plane_rejects_bright_annulus_outlier_and_keeps_rgb_gradient() -> None:
    dx, dy, ring, weights = _geometry()
    coefficients = np.array(
        [[0.02, 0.03, 0.04], [0.00003, -0.00002, 0.00001], [0.00001, 0.00004, -0.00001]]
    )
    surface = np.stack((np.ones_like(dx), dx, dy), axis=2) @ coefficients
    patch = surface + 0.03 * np.exp(-(dx * dx + dy * dy) / (2 * 1.5**2))[..., None]
    patch[7:11, 27:31] += 0.1
    background = local_background(patch, dx, dy, ring)
    assert background is not None
    assert np.max(np.abs(background.image - surface)) < 1e-6
    flux = np.einsum("khw,hwc->kc", weights, patch - background.image)
    assert np.ptp(flux[1]) < 1e-6
