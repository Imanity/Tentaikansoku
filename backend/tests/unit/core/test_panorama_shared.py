"""PANO-06：共享背景差分、空间留出、暗部与高光保护。"""

from dataclasses import replace

import numpy as np
import pytest

from tentaikansoku.core.panorama_background import SpatialOverlap
from tentaikansoku.core.panorama_shared import (
    evaluate_shared_background,
    fit_shared_background,
    safe_constant_headroom,
    shared_field_bounds,
)
from tentaikansoku.testing.synthetic import shared_background_scene


def _edges() -> list[SpatialOverlap]:
    scene = shared_background_scene()
    longitude = np.arctan2(scene.world[:, 0], scene.world[:, 2])
    latitude = np.arctan2(-scene.world[:, 1], np.hypot(scene.world[:, 0], scene.world[:, 2]))
    blocks = np.column_stack((np.floor(longitude / 0.18), np.floor(latitude / 0.18))).astype(
        np.int32
    )
    edges = []
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (1, 3), (2, 4)]:
        difference = scene.observed[j] - scene.observed[i]
        difference[::41] += 0.03
        edges.append(
            SpatialOverlap(i, j, scene.xy[i], scene.xy[j], difference, scene.validation, blocks)
        )
    return edges


def test_recovers_shared_background_without_absorbing_common_galaxy() -> None:
    edges = _edges()
    fit = fit_shared_background(5, edges, anchor=2, baseline=np.zeros((5, 3), np.float32))
    assert fit.accepted, fit
    assert fit.rank >= 2
    assert fit.after < 8e-5
    assert fit.after < fit.baseline * 0.1
    for edge in edges:
        # 独立留出中相同银河结构抵消，只修正不同来源背景。
        kept = edge.validation & (np.arange(len(edge.validation)) % 41 != 0)
        corrected = edge.differences[kept] - fit.offsets[edge.source] + fit.offsets[edge.target]
        corrected -= evaluate_shared_background(fit.coefficients, edge.source_xy[kept])
        corrected += evaluate_shared_background(fit.coefficients, edge.target_xy[kept])
        assert np.quantile(np.abs(corrected), 0.95) < 0.0001


def test_positive_field_and_common_headroom_protect_all_rgb_values() -> None:
    fit = fit_shared_background(5, _edges(), anchor=2, baseline=np.zeros((5, 3), np.float32))
    assert fit.accepted
    rng = np.random.default_rng(87)
    xy = rng.uniform(-1, 1, (10000, 2)).astype(np.float32)
    field = evaluate_shared_background(fit.coefficients, xy)
    lower, upper = shared_field_bounds(fit.coefficients)
    assert np.all(field >= lower)
    assert np.all(field <= upper)
    for offset in fit.offsets:
        correction = field + offset + fit.pedestal
        assert correction.min() >= 0
        assert ((1 + correction) * fit.output_scale).max() <= 1
    assert 0 < fit.output_scale <= 1


def test_preserves_faint_star_flux_and_rgb_after_global_exposure_normalization() -> None:
    fit = fit_shared_background(5, _edges(), anchor=2, baseline=np.zeros((5, 3), np.float32))
    yy, xx = np.mgrid[-21:22, -21:22].astype(np.float32)
    star = 0.001 * np.exp(-(xx * xx + yy * yy) / (2 * 1.5**2))
    image = 0.01 + star[..., None] * np.array([0.8, 1, 1.2], np.float32)
    xy = np.stack((0.2 + xx * 2 / 7008, -0.4 + yy * 2 / 4672), axis=-1)
    corrected = (
        image + fit.offsets[0] + evaluate_shared_background(fit.coefficients, xy) + fit.pedestal
    ) * fit.output_scale
    # 独立PSF+局部二阶背景测光；不能用平面背景把新增曲率错算成星点通量。
    x, y = xx.astype(np.float64) / 21, yy.astype(np.float64) / 21
    psf = np.exp(-(xx * xx + yy * yy) / (2 * 1.5**2))
    design = np.stack((np.ones_like(x), x, y, x * x, x * y, y * y, psf), axis=-1).reshape(-1, 7)
    before = np.linalg.lstsq(design, image.reshape(-1, 3), rcond=None)[0][-1]
    after = np.linalg.lstsq(design, corrected.reshape(-1, 3), rcond=None)[0][-1]
    assert np.max(np.abs(after / fit.output_scale / before - 1)) < 0.003


def test_rejects_unseen_gradient_regression_and_amplitude_excess() -> None:
    edges = _edges()
    bad = [
        replace(
            e,
            differences=np.where(e.validation[:, None], -e.differences, e.differences),
        )
        for e in edges
    ]
    assert not fit_shared_background(
        5, bad, anchor=2, baseline=np.zeros((5, 3), np.float32)
    ).accepted
    limited = fit_shared_background(
        5, edges, anchor=2, baseline=np.zeros((5, 3), np.float32), max_correction=0.001
    )
    assert limited.peak <= 0.001
    assert limited.constraint_refined
    if limited.accepted:
        assert limited.after < limited.baseline * 0.9


def test_rejects_static_motion_disconnection_budget_and_checks_cancellation() -> None:
    edges = _edges()
    static = [replace(e, target_xy=e.source_xy) for e in edges]
    assert (
        fit_shared_background(5, static, anchor=2, baseline=np.zeros((5, 3), np.float32)).reason
        == "motion_degenerate"
    )
    assert not fit_shared_background(
        6, edges, anchor=2, baseline=np.zeros((6, 3), np.float32)
    ).accepted
    assert not fit_shared_background(
        301, [], anchor=2, baseline=np.zeros((301, 3), np.float32)
    ).accepted
    limited = fit_shared_background(
        5,
        edges,
        anchor=2,
        baseline=np.zeros((5, 3), np.float32),
        max_correction=0.001,
        memory_budget=1,
    )
    assert not limited.accepted
    assert limited.reason == "resource_budget"

    def cancel() -> None:
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        fit_shared_background(
            5, edges, anchor=2, baseline=np.zeros((5, 3), np.float32), check=cancel
        )


def test_constrained_refit_keeps_validation_and_amplitude_limits() -> None:
    fit = fit_shared_background(
        5, _edges(), anchor=2, baseline=np.zeros((5, 3), np.float32), max_correction=0.015
    )
    assert fit.accepted, fit
    assert fit.constraint_refined
    assert fit.peak <= 0.015
    assert fit.after < fit.baseline * 0.9
    domain = np.array([[-0.9, -1], [0.8, 0.2]], np.float32)
    lower, upper = shared_field_bounds(fit.coefficients, domain)
    xy = np.random.default_rng(93).uniform(domain[0], domain[1], (10000, 2)).astype(np.float32)
    values = evaluate_shared_background(fit.coefficients, xy)
    assert np.all(values >= lower)
    assert np.all(values <= upper)


def test_prefers_constant_when_old_sampling_makes_spatial_improvement_misleading() -> None:
    drift = np.arange(5, dtype=np.float32)[:, None] * np.array([0.002, 0.001, 0.003], np.float32)
    correction = drift[2] - drift
    rng = np.random.default_rng(731)
    edges = [
        replace(
            e,
            differences=(
                drift[e.target] - drift[e.source] + rng.normal(0, 1e-5, e.differences.shape)
            ).astype(np.float32),
        )
        for e in _edges()
    ]
    fit = fit_shared_background(5, edges, anchor=2, baseline=np.zeros((5, 3), np.float32))
    # 旧实现相对偏弱的旧常量会判passed；同训练点的常量已足够，禁止宣称空间场有效。
    assert fit.reason == "constant_preferred"
    assert fit.accepted
    assert fit.model == "constant"
    assert not np.any(fit.coefficients)
    assert np.max(np.abs(fit.offsets - correction)) < 4e-5
    assert fit.after < 3e-5
    assert fit.matched_valid
    assert fit.spatial_validation >= fit.matched_baseline * 0.9


def test_rejects_a_small_changed_sky_region_even_when_global_constant_fit_improves() -> None:
    drift = np.arange(5, dtype=np.float32)[:, None] * np.array([0.002, 0.001, 0.003], np.float32)
    rng = np.random.default_rng(341)
    edges = [
        replace(
            e,
            differences=(
                drift[e.target] - drift[e.source] + rng.normal(0, 1e-5, e.differences.shape)
            ).astype(np.float32),
        )
        for e in _edges()
    ]
    edge = edges[0]
    assert edge.blocks is not None
    take = np.linspace(0, len(edge.differences) - 1, min(256, len(edge.differences))).astype(int)
    keys, counts = np.unique(edge.blocks[take][edge.validation[take]], axis=0, return_counts=True)
    key = keys[np.flatnonzero(counts >= 6)[0]]
    changed = edge.validation & np.all(edge.blocks == key, axis=1)
    edge.differences[changed] *= -1
    fit = fit_shared_background(5, edges, anchor=2, baseline=np.zeros((5, 3), np.float32))
    assert not fit.accepted
    assert fit.reason == "regional_validation_failed"
    assert fit.after == fit.matched_baseline
    assert fit.matched_baseline < fit.before * 0.5
    assert fit.regional is not None
    assert fit.regional.worsened > 0


def test_safe_fallback_constant_protects_zero_white_and_amplitude_limit() -> None:
    offsets = np.array([[-0.01, 0.005, -0.003], [0, 0, 0], [0.02, 0.01, 0.004]], np.float32)
    margin = safe_constant_headroom(offsets, 0.05)
    assert margin is not None
    pedestal, scale = margin
    for value in [0.0, 1.0]:
        pixels = (np.float32(value) + offsets + np.float32(pedestal)) * np.float32(scale)
        assert pixels.min() >= 0
        assert pixels.max() <= 1
    assert safe_constant_headroom(offsets, 0.001) is None
