"""缩星（core.star_reduce）：星点变小变暗，大结构与背景不变，不留黑洞。"""

from __future__ import annotations

import numpy as np
import pytest

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.star_reduce import reduce_stars, star_mask

H, W = 240, 320
BACKGROUND = 0.03
NOISE = 0.002


def _scene(seed: int = 0) -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nebula = 0.04 * np.exp(-((xx - 230) ** 2 + (yy - 130) ** 2) / (2 * 35.0**2))
    image = np.full((H, W), BACKGROUND, np.float32) + nebula
    stars = []
    for _ in range(60):
        cx, cy = int(rng.integers(10, W - 10)), int(rng.integers(10, H - 10))
        stars.append((cx, cy))
        image += rng.uniform(0.05, 0.4) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 1.3**2))
    image = image + rng.normal(0.0, NOISE, image.shape).astype(np.float32)
    rgb = np.repeat(image[..., None], 3, axis=2) * np.array([1.0, 0.95, 0.9], np.float32)
    return rgb.astype(np.float32), stars, nebula


@pytest.mark.parametrize(
    ("domain", "iterations", "peak_ratio"),
    [("asinh", 1, 0.8), ("linear", 1, 0.8), ("asinh", 2, 0.5)],
)
def test_stars_shrink_and_large_structures_stay(
    domain: str, iterations: int, peak_ratio: float
) -> None:
    image, stars, nebula = _scene()
    result, mask = reduce_stars(
        image,
        strength=1.0,
        iterations=iterations,
        max_size=9,
        domain=domain,  # type: ignore[arg-type]
        beta=BACKGROUND,
    )
    # 3 × 3 腐蚀一次，σ = 1.3 像素的星点峰值约降到 exp(−1 / (2 · 1.3²)) ≈ 0.74
    peaks_before = np.array([image[y, x].mean() for x, y in stars]) - BACKGROUND
    peaks_after = np.array([result[y, x].mean() for x, y in stars]) - BACKGROUND
    assert np.median(peaks_after / peaks_before) < peak_ratio
    assert mask[[y for _, y in stars], [x for x, _ in stars]].mean() > 0.9
    # 星云（大结构）的亮度基本不变：取星点之外、星云中心附近
    far = np.ones((H, W), bool)
    for x, y in stars:
        far[max(0, y - 6) : y + 7, max(0, x - 6) : x + 7] = False
    core = far & (nebula > 0.03)
    assert abs(float((result - image).mean(axis=2)[core].mean())) < 0.05 * 0.04
    # 不留黑洞：原星点处不低于背景很多
    lum = result.mean(axis=2)
    assert min(float(lum[y, x]) for x, y in stars) > BACKGROUND * 0.95 - 4 * NOISE


def test_zero_strength_changes_nothing_and_mask_skips_noise() -> None:
    image, _, _ = _scene(1)
    result, _ = reduce_stars(image, strength=0.0, max_size=9)
    np.testing.assert_allclose(result, image, atol=1e-6)
    noise = np.random.default_rng(2).normal(BACKGROUND, NOISE, (H, W)).astype(np.float32)
    assert star_mask(noise, max_size=9).mean() < 0.02
    with pytest.raises(InvalidInputError):
        reduce_stars(image[..., 0], strength=0.5)
