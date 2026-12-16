from __future__ import annotations

import numpy as np

from tentaikansoku.pipeline.operators.gradient import GradientParams
from tentaikansoku.services.panorama_service import _flatten_sky


def _sky_with_gradient() -> tuple[np.ndarray, np.ndarray]:
    """左红右绿的线性光害梯度、整体偏黄（蓝通道低）+ 噪声。

    下方 1/4 为地景（不取样），右下角无覆盖（0）。
    """
    rng = np.random.default_rng(3)
    h, w = 120, 160
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    sky = np.empty((h, w, 3), np.float32)
    sky[..., 0] = 0.06 - 0.03 * x
    sky[..., 1] = 0.03 + 0.03 * x
    sky[..., 2] = 0.03
    sky += rng.normal(0.0, 0.001, sky.shape).astype(np.float32)
    region = np.ones((h, w), bool)
    region[90:] = False
    sky[100:, 140:] = 0.0
    return sky, region


def test_flatten_sky_removes_color_gradient() -> None:
    sky, region = _sky_with_gradient()
    flat = _flatten_sky(sky, region, GradientParams())
    left, right = flat[:90, :20].mean(axis=(0, 1)), flat[:90, -20:].mean(axis=(0, 1))
    assert np.abs(left - right).max() < 0.002  # 原来红 / 绿各差约 0.027
    level = flat[:90].mean(axis=(0, 1))
    assert np.ptp(level) < 0.002  # 背景中性化
    assert (flat[100:, 140:] == 0).all()  # 覆盖之外保持为 0


def test_flatten_sky_respects_off_and_keeps_color_without_neutralize() -> None:
    sky, region = _sky_with_gradient()
    assert _flatten_sky(sky, region, GradientParams(method="off")) is sky
    kept = _flatten_sky(sky, region, GradientParams(neutralize=False))
    level = kept[:90].mean(axis=(0, 1))
    assert level[2] < level[0] - 0.01  # 未中性化时保留整体偏色（只去梯度）
    assert abs(float(kept[:90, :20, 0].mean() - kept[:90, -20:, 0].mean())) < 0.002
