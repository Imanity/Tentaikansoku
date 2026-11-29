from __future__ import annotations

import math

import numpy as np

from tentaikansoku.testing.synthetic import (
    RenderOptions,
    SequenceSpec,
    StarField,
    apply_affine,
    random_starfield,
    render_frame,
    rotation_about,
    sequence_frame,
)

NOISELESS = RenderOptions(background=0.0, gradient=0.0, noiseless=True)


def _centroid(img: np.ndarray, x: float, y: float, r: int = 6) -> tuple[float, float]:
    x0, y0 = round(x), round(y)
    patch = img[y0 - r : y0 + r + 1, x0 - r : x0 + r + 1].astype(np.float64)
    ys, xs = np.mgrid[y0 - r : y0 + r + 1, x0 - r : x0 + r + 1]
    total = patch.sum()
    return float((xs * patch).sum() / total), float((ys * patch).sum() / total)


def test_rendered_star_centroid_matches_truth() -> None:
    field = StarField(x=np.array([40.3]), y=np.array([25.7]), flux=np.array([2.0]))
    img = render_frame(field, 80, 60, options=NOISELESS)
    cx, cy = _centroid(img, 40.3, 25.7)
    assert abs(cx - 40.3) < 0.01
    assert abs(cy - 25.7) < 0.01


def test_rotated_star_lands_at_transformed_position() -> None:
    field = StarField(x=np.array([70.0]), y=np.array([40.0]), flux=np.array([2.0]))
    m = rotation_about(50.0, 50.0, math.radians(10))
    img = render_frame(field, 100, 100, transform=m, options=NOISELESS)
    xs, ys = apply_affine(m, field.x, field.y)
    cx, cy = _centroid(img, xs[0], ys[0])
    assert math.hypot(cx - xs[0], cy - ys[0]) < 0.02


def test_sequence_truth_is_rotation_about_center() -> None:
    spec = SequenceSpec(width=101, height=61, n_stars=5, rotation_deg_per_frame=0.5, seed=1)
    _, truth = sequence_frame(4, spec)
    expected = rotation_about(50.0, 30.0, math.radians(2.0))
    np.testing.assert_allclose(truth.transform, expected, atol=1e-12)


def test_rotation_about_keeps_center_fixed() -> None:
    m = rotation_about(50.0, 30.0, math.radians(17))
    x, y = apply_affine(m, np.array([50.0]), np.array([30.0]))
    assert abs(x[0] - 50.0) < 1e-9
    assert abs(y[0] - 30.0) < 1e-9


def test_sequence_frame_is_deterministic() -> None:
    spec = SequenceSpec(width=64, height=48, n_stars=20, seed=7)
    a, _ = sequence_frame(2, spec)
    b, _ = sequence_frame(2, spec)
    c, _ = sequence_frame(3, spec)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_flux_distribution_has_more_faint_stars() -> None:
    field = random_starfield(100, 100, 5000, rng=np.random.default_rng(0))
    median = float(np.median(field.flux))
    assert median < float(field.flux.mean())
    assert (field.flux > 10).sum() < (field.flux < 1).sum()
