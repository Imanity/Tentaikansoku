from __future__ import annotations

import cv2
import numpy as np

from tentaikansoku.core.stack.selection import ground_quality


def test_ground_quality_prefers_detail_without_rewarding_noise_or_sky_stars() -> None:
    rng = np.random.default_rng(42)
    h, w = 192, 256
    texture = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 1.2)
    clean = np.repeat((0.08 + 0.04 * texture)[..., None], 3, axis=2)
    mask = np.ones((h, w), np.float32)
    mask[70:] = 0
    blurred = cv2.GaussianBlur(clean, (0, 0), 3.0)
    noisy = clean + rng.normal(0, 0.015, clean.shape).astype(np.float32)
    sharp = ground_quality(clean, mask, clean)
    soft = ground_quality(blurred, mask, clean)
    noise = ground_quality(noisy, mask, clean)
    assert sharp is not None
    assert soft is not None
    assert noise is not None
    assert sharp.sharpness > soft.sharpness * 3
    assert noise.noise > sharp.noise * 2
    assert noise.sharpness < sharp.sharpness * 1.2
    stars = clean.copy()
    stars[:60] = rng.uniform(0.0, 1.0, stars[:60].shape)
    measured = ground_quality(stars, mask, clean)
    assert measured is not None
    assert abs(measured.sharpness - sharp.sharpness) < 1e-7
    assert abs(measured.noise - sharp.noise) < 1e-7


def test_ground_quality_detects_changed_ground_and_handles_empty_mask() -> None:
    rng = np.random.default_rng(12)
    image = rng.uniform(0.05, 0.1, (128, 192, 3)).astype(np.float32)
    mask = np.zeros((128, 192), np.float32)
    moved = cv2.warpAffine(image, np.float32([[1, 0, 12], [0, 1, 0]]), (192, 128))
    score = ground_quality(moved, mask, image)
    assert score is not None
    assert abs(score.shift_px - 12) < 0.5
    assert ground_quality(image, np.ones_like(mask), image) is None
