"""PANO-06：测光精度、整颗恒星留出和增益退化拒绝。"""

import json
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from tentaikansoku.core.panorama_gain import (
    GainObservations,
    aperture_photometry,
    associate_stars,
    fit_star_response,
    reference_stars,
)


def test_aperture_flux_with_gradient_color_and_subpixel_centers() -> None:
    rng = np.random.default_rng(731)
    y, x = np.mgrid[:180, :180]
    centers = np.array([[35.3, 35.7], [80.6, 40.2], [130.1, 80.6], [55.2, 125.6], [130.2, 130.3]])
    image = np.repeat((0.01 + x * 0.00002 + y * 0.00001)[..., None], 3, axis=2)
    colors = np.array([0.7, 1.0, 1.3])
    truth = 0.08 * 2 * np.pi * 1.1**2 * colors
    for cx, cy in centers:
        star = 0.08 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 1.1**2))
        image += star[..., None] * colors
    image += rng.normal(0, 0.00001, image.shape)
    result = aperture_photometry(
        image.astype(np.float32),
        centers,
        np.ones((180, 180), np.float32),
        np.array([False, False, True, False, False]),
    )
    assert result.indices.tolist() == [0, 1, 3, 4]
    assert np.max(np.abs(result.flux / truth - 1)) < 0.003
    assert result.snr.min() > 100


def test_aperture_rejects_crowded_saturated_ground_and_broad_stars() -> None:
    y, x = np.mgrid[:180, :180]
    xy = np.array([[30.0, 30.0], [38.0, 32.0], [85.0, 35.0], [130.0, 40.0], [85.0, 130.0]])
    image = np.full((180, 180, 3), 0.01, np.float32)
    for i, (cx, cy) in enumerate(xy):
        sigma = 2.5 if i == 4 else 1.1
        image += (0.1 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2)))[..., None]
    sky = np.ones((180, 180), np.float32)
    sky[20:60, 110:155] = 0
    result = aperture_photometry(image, xy, sky, np.array([False, False, True, False, False]))
    assert len(result.indices) == 0


def _observations(b: float = -0.14, c: float = -0.025) -> GainObservations:
    rng = np.random.default_rng(86)
    stars, frames = 550, 7
    radius = rng.uniform(0.03, 0.98, (stars, frames))
    flux = rng.uniform(0.1, 1, (stars, 1)) * np.exp(
        np.linspace(-0.02, 0.02, frames)[None] + b * radius + c * radius**2
    )
    flux *= np.exp(rng.normal(0, 0.002, flux.shape))
    return GainObservations(
        np.tile(np.arange(frames), stars),
        np.repeat(np.arange(stars), frames),
        radius.ravel(),
        np.repeat(flux.ravel()[:, None], 3, axis=1),
        np.full(stars * frames, 100.0),
        np.full(stars * frames, 0.98),
    )


def test_response_recovers_known_radial_and_frame_gains() -> None:
    fit = fit_star_response(_observations(), 7, anchor=3)
    assert fit.accepted, fit
    assert np.max(np.abs(np.array(fit.coefficients) - [-0.14, -0.025])) < 0.003
    assert np.max(np.abs(np.array(fit.frame_zeropoints) - np.linspace(-0.02, 0.02, 7))) < 0.001
    assert fit.after < 0.003
    assert fit.after < fit.before * 0.1
    assert fit.train_stars + fit.validation_stars == 550


def test_entire_star_holdout_detects_different_response_in_unseen_stars() -> None:
    data = _observations()
    held = np.array([(int(s) * 2654435761 % 2**32) % 5 == 0 for s in data.star])
    flux = data.flux.copy()
    flux[held] *= np.exp(0.4 * data.radius_squared[held])[:, None]
    fit = fit_star_response(replace(data, flux=flux), 7, anchor=3)
    assert not fit.accepted
    assert fit.reason == "validation_failed"


def test_response_rejects_radially_static_motion_and_excessive_gain() -> None:
    data = _observations()
    radius = np.repeat(np.linspace(0.1, 0.9, 550), 7)
    assert fit_star_response(replace(data, radius_squared=radius), 7).reason == "radial_degenerate"
    assert fit_star_response(_observations(-0.5, -0.1), 7).reason == "gain_limit"
    assert not fit_star_response(_observations(0, 0), 7).accepted
    assert fit_star_response(data, 8).reason == "frame_support"
    assert fit_star_response(data, 301).reason == "budget_or_frames"
    assert fit_star_response(data, 2).reason == "budget_or_frames"


def test_response_ignores_variable_growth_and_checks_cancellation() -> None:
    data = _observations()
    growth = data.growth.copy()
    growth[::7] = 0.9
    assert fit_star_response(replace(data, growth=growth), 7).reason == "insufficient_stars"

    def cancel() -> None:
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        fit_star_response(data, 7, check=cancel)


def test_noisy_constant_aperture_ratios_are_not_mistaken_for_variable_psf(
    record_property: Callable[[str, object], None],
) -> None:
    data = _observations()
    rng = np.random.default_rng(943)
    sigma = 0.02
    noisy = replace(data, growth=np.exp(np.log(0.97) + rng.normal(0, sigma, len(data.star))))
    # 真实形状不变，但每颗星的多次噪声测量大多会超过旧3%跨度。
    legacy = fit_star_response(noisy, 7)
    assert legacy.train_stars < 80
    supported = replace(noisy, growth_error=noisy.growth * sigma)
    fit = fit_star_response(supported, 7, anchor=3)
    assert fit.accepted
    assert fit.train_stars > 400
    assert fit.validation_stars > 90
    assert fit.noise_consistent_stars > 350
    record_property(
        "growth_validation",
        json.dumps(
            {
                "true_constant_stars": 550,
                "log_growth_error": sigma,
                "legacy_train": legacy.train_stars,
                "legacy_validation": legacy.validation_stars,
                "noise_train": fit.train_stars,
                "noise_validation": fit.validation_stars,
                "noise_consistent_stars": fit.noise_consistent_stars,
                "unstable_stars": fit.unstable_stars,
            }
        ),
    )
    variable = supported.growth.copy()
    variable[::7] *= np.exp(-0.18)
    assert not fit_star_response(replace(supported, growth=variable), 7).accepted
    assert (
        fit_star_response(replace(supported, growth_error=np.full(len(data.star), 0.2)), 7).reason
        == "insufficient_stars"
    )


def test_response_recovers_radial_coefficients_with_heteroscedastic_flux_noise() -> None:
    rng = np.random.default_rng(493)
    data = _observations()
    snr = np.where(data.star < 300, 100.0, 20.0)
    noisy_flux = data.flux * np.exp(rng.normal(0, 1 / snr))[:, None]
    fit = fit_star_response(replace(data, flux=noisy_flux, snr=snr), 7, anchor=3)
    assert fit.accepted, fit
    assert np.max(np.abs(np.array(fit.coefficients) - [-0.14, -0.025])) < 0.012


def test_spherical_association_is_unique_and_tolerates_empty_frames() -> None:
    rng = np.random.default_rng(82)
    rays = rng.normal(size=(100, 3))
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    catalogs = [rays, np.empty((0, 3)), rays[::-1] + rng.normal(0, 1e-6, rays.shape)]
    ids = associate_stars(catalogs, 1e-4)
    assert ids[2].tolist() == ids[0][::-1].tolist()
    assert len(ids[1]) == 0
    reference = reference_stars(catalogs, 1e-4, 30)
    assert reference.shape == (30, 3)
    assert np.max(np.abs(np.linalg.norm(reference, axis=1) - 1)) < 1e-12
    assert np.max(np.min(np.linalg.norm(reference[:, None] - rays[None], axis=2), axis=1)) < 3e-6
    assert reference_stars([rays], 1e-4, 30).shape == (0, 3)


def test_native_u16_apertures_accept_proxy_sky_mask() -> None:
    yy, xx = np.mgrid[:180, :180]
    xy = np.array([[80.2, 90.4]])
    sigma = 1.9
    star = 0.1 * np.exp(-((xx - xy[0, 0]) ** 2 + (yy - xy[0, 1]) ** 2) / (2 * sigma**2))
    image = np.repeat((star + 0.02)[..., None], 3, axis=2)
    result = aperture_photometry(
        np.rint(image * 65535).astype(np.uint16),
        xy,
        np.ones((45, 45), np.float32),
        np.array([False]),
        radii=(10, 16, 22, 30),
        isolation=34,
    )
    assert len(result.indices) == 1
    assert abs(result.flux[0].mean() / (0.1 * 2 * np.pi * sigma**2) - 1) < 0.003
