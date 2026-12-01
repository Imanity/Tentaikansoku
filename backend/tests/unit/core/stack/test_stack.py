from __future__ import annotations

import numpy as np
import pytest

from tentaikansoku.core.align.transform import HomographyTransform
from tentaikansoku.core.stack.combine import combine, quality_weights, resolve_method
from tentaikansoku.core.stack.warp import InverseMap, warp_strips


@pytest.mark.parametrize(
    ("n", "expected"),
    [(3, "mean"), (7, "median"), (12, "kappa_sigma"), (30, "winsorized_sigma")],
)
def test_auto_method(n: int, expected: str) -> None:
    assert resolve_method("auto", n) == expected
    assert resolve_method("median", n) == "median"


def _noisy(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.1, 0.01, (n, 32, 32, 3)).astype(np.float32)


@pytest.mark.parametrize("method", ["mean", "median", "kappa_sigma", "winsorized_sigma"])
def test_combine_reduces_noise(method: str) -> None:
    data = _noisy(20)
    result, count = combine(data, method)  # type: ignore[arg-type]
    assert result.shape == (32, 32, 3)
    assert result.dtype == np.float32
    assert float(np.std(result)) < 0.01 / np.sqrt(20) * 1.5
    assert float(np.mean(result)) == pytest.approx(0.1, abs=0.002)
    assert count.dtype == np.uint16
    assert float(count.mean()) > 18.5  # 纯高斯噪声下只应剔除少量样本
    assert count.min() >= 10


@pytest.mark.parametrize("method", ["median", "kappa_sigma", "winsorized_sigma"])
def test_rejection_removes_satellite_trail(method: str) -> None:
    data = _noisy(20, seed=1)
    data[3, 10, :, :] = 0.9  # 一帧中的一条亮线（卫星 / 飞机）
    result, _ = combine(data, method)  # type: ignore[arg-type]
    assert float(result[10].max()) < 0.13
    mean, _ = combine(data, "mean")
    assert float(mean[10].mean()) > 0.13  # 平均无法去除


def test_combine_ignores_invalid_samples() -> None:
    data = _noisy(10)
    data[:4, :8] = np.nan  # 部分帧在左上角无数据（超出画面）
    data[:, 0, 0] = np.nan  # 某像素全部无效
    result, count = combine(data, "kappa_sigma")
    assert count[0, 0] == 0
    assert result[0, 0].tolist() == [0.0, 0.0, 0.0]
    assert count[5, 5] <= 6
    assert count[20, 20] >= 9
    assert not np.isnan(result).any()


def test_inverse_map_matches_exact_transform() -> None:
    h = np.array([[0.999, 0.01, 4.3], [-0.01, 1.001, -2.7], [2e-6, -1e-6, 1.0]])
    t = HomographyTransform(h)
    inv = InverseMap(t, 300, 200, step=16)
    mx, my = inv.rows(50, 120, 10, 290)
    ys, xs = np.mgrid[50:120, 10:290]
    ex, ey = t.from_reference(xs.astype(float), ys.astype(float))
    assert np.abs(mx - ex).max() < 0.01
    assert np.abs(my - ey).max() < 0.01


def test_warp_shift_and_invalid_border() -> None:
    rng = np.random.default_rng(3)
    image = rng.integers(100, 60000, (120, 160, 3)).astype(np.uint16)
    shift = HomographyTransform(np.array([[1.0, 0, 5.0], [0, 1.0, 3.0], [0, 0, 1.0]]))
    blocks = list(warp_strips(image, shift, 160, 120, strip=50, interpolation="linear"))
    assert [(y0, y1) for y0, y1, _ in blocks] == [(0, 50), (50, 100), (100, 120)]
    out = np.concatenate([b for _, _, b in blocks])
    # 帧 (x, y) → 基准 (x+5, y+3)：基准 (20, 30) 来自帧 (15, 27)
    np.testing.assert_array_equal(out[30, 20], image[27, 15])
    assert (out[: 3 + 3, :] == 0).all() or (out[:6, :8] == 0).all()  # 上 / 左边缘无数据
    assert (out[out > 0] >= 1).all()
    assert (out[60, 60] > 0).all()


def test_weighted_mean_and_quality_weights() -> None:
    data = np.stack([np.full((2, 2, 3), v, np.float32) for v in (1.0, 2.0, 4.0)])
    data[2, 0, 0] = np.nan  # 无效样本不参与，权重也不计
    result, count = combine(data, "mean", weights=[1.0, 1.0, 2.0])
    assert result[1, 1, 0] == pytest.approx((1 + 2 + 8) / 4)
    assert result[0, 0, 0] == pytest.approx(1.5)
    assert count[0, 0] == 2
    median, _ = combine(data, "median", weights=[1.0, 1.0, 100.0])  # 中值不加权
    assert median[1, 1, 0] == pytest.approx(2.0)

    # 噪声大一倍的帧权重为四分之一；权重限制在中位数的 0.25–4 倍之间
    # （原始权重 1e4, 1e4, 2500, 100，中位数 6250 → 1.6, 1.6, 0.4, 0.016 → 下限 0.25）
    w = quality_weights([0.01, 0.01, 0.02, 0.1], [3.0, 3.0, 3.0, 3.0], "noise")
    assert w is not None
    assert w.mean() == pytest.approx(1.0)
    assert w[2] / w[0] == pytest.approx(0.25)
    assert w[3] / w[0] == pytest.approx(0.25 / 1.6)
    sharp = quality_weights([0.01, 0.01], [2.0, 4.0], "noise_fwhm")
    assert sharp is not None
    assert sharp[0] > sharp[1]
    assert quality_weights([0.01], [None], "none") is None
