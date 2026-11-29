from __future__ import annotations

import numpy as np
import pytest

from tentaikansoku.core.display import auto_stretch, mtf
from tentaikansoku.core.errors import InvalidInputError


def test_mtf_half_is_identity() -> None:
    x = np.linspace(0, 1, 11, dtype=np.float32)
    np.testing.assert_allclose(mtf(0.5, x), x, atol=1e-6)


def test_mtf_keeps_endpoints() -> None:
    x = np.array([0.0, 1.0], dtype=np.float32)
    np.testing.assert_allclose(mtf(0.1, x), x, atol=1e-6)


def test_auto_stretch_maps_background_to_target() -> None:
    rng = np.random.default_rng(0)
    image = (0.05 + rng.normal(0, 0.005, (200, 300))).astype(np.float32)
    out = auto_stretch(image, target_background=0.25)
    assert out.dtype == np.uint8
    assert out.shape == image.shape
    assert abs(float(np.median(out)) - 0.25 * 255) < 3


def test_auto_stretch_rgb_keeps_shape() -> None:
    image = np.full((10, 20, 3), 0.1, dtype=np.float32)
    image[5, 5] = 1.0
    out = auto_stretch(image)
    assert out.shape == (10, 20, 3)


def test_auto_stretch_rejects_bad_ndim() -> None:
    with pytest.raises(InvalidInputError):
        auto_stretch(np.zeros(5, dtype=np.float32))
