from __future__ import annotations

import numpy as np

from tentaikansoku.core.stats import estimate_noise


def test_estimate_noise_on_pure_gaussian() -> None:
    rng = np.random.default_rng(1)
    image = rng.normal(0.1, 0.05, (400, 400)).astype(np.float32)
    assert abs(estimate_noise(image) - 0.05) / 0.05 < 0.05


def test_estimate_noise_ignores_smooth_gradient() -> None:
    rng = np.random.default_rng(2)
    ramp = np.linspace(0, 0.5, 400, dtype=np.float32)[None, :]
    image = (ramp + rng.normal(0, 0.02, (400, 400))).astype(np.float32)
    assert abs(estimate_noise(image) - 0.02) / 0.02 < 0.06
