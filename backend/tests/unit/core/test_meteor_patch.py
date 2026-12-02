from __future__ import annotations

import numpy as np

from tentaikansoku.core.meteor_patch import positive_line_residual, remove_patch_background


def test_noise_does_not_become_a_bright_rectangle_and_signal_flux_is_preserved() -> None:
    rng = np.random.default_rng(2026)
    h, w = 100, 320
    y, x = np.mgrid[:h, :w].astype(np.float32)
    outside = np.abs(y - 50) > 15
    noise = rng.normal(0, 0.001, (h, w, 3)).astype(np.float32)
    bg = 0.007 + 0.004 * (x / w) + 0.003 * (y / h) ** 2
    signal = 0.02 * np.exp(-(((y - 50) / 2) ** 2)) * ((x > 20) & (x < 300))
    clean = remove_patch_background(noise + (bg + signal)[..., None], outside)
    patch = positive_line_residual(clean, outside)
    assert patch[outside].mean() < 0.02 * 0.001
    # 以真值通量而非逐像素比较；平滑只决定支持区，不替换流星本身的像素值。
    region = (np.abs(y - 50) < 10) & (x > 10) & (x < 310)
    assert 0.93 < patch[region].sum() / (signal.sum() * 3) < 1.07


def test_insufficient_background_is_not_pasted() -> None:
    residual = np.full((10, 10, 3), 0.1, np.float32)
    assert not remove_patch_background(residual, np.zeros((10, 10), bool)).any()
