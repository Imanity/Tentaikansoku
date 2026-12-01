"""校准帧（core.calibration）：主帧合并、平场归一化、暗场热像素、CFA 校准。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tentaikansoku.core.calibration import (
    CalibrationFrames,
    apply_calibration,
    combine_masters,
    dark_hot_pixels,
    normalize_flat,
)
from tentaikansoku.core.errors import InvalidInputError

H, W = 64, 96
BLACK = np.array([[512.0, 510.0], [508.0, 514.0]], dtype=np.float32)  # 2×2 各相位的黑电平


def _black() -> np.ndarray:
    return np.tile(BLACK, (H // 2, W // 2))


def _vignetting() -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    r2 = ((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2
    phase = np.tile(np.array([[1.0, 0.8], [0.8, 0.6]]), (H // 2, W // 2))  # 各色的响应不同
    return (1.0 - 1.2 * r2) * phase


def test_master_combination_rejects_outliers() -> None:
    rng = np.random.default_rng(0)
    frames = [(600 + rng.normal(0, 5, (H, W))).astype(np.uint16) for _ in range(12)]
    frames[3][10, 10] = 60000  # 宇宙线
    master = combine_masters(frames)
    assert master.shape == (H, W)
    assert abs(float(master.mean()) - 600) < 1.5
    assert master[10, 10] < 620
    with pytest.raises(InvalidInputError):
        combine_masters([frames[0], frames[0][:, :10]])
    with pytest.raises(InvalidInputError):
        combine_masters([])


def test_flat_normalization_keeps_the_vignetting_shape() -> None:
    flat = _black() + 20000.0 * _vignetting()
    norm = normalize_flat(flat.astype(np.float32), _black().astype(np.float32))
    # 每个相位中央约为 1，暗角形状保留（中心 / 角落的比值与真值一致）
    for dy in (0, 1):
        for dx in (0, 1):
            phase = norm[dy::2, dx::2]
            center = phase[phase.shape[0] // 2, phase.shape[1] // 2]
            assert abs(center - 1.0) < 0.1
            truth = _vignetting()[dy::2, dx::2]
            assert phase[0, 0] / center == pytest.approx(truth[0, 0] / truth[16, 24], rel=0.02)
    with pytest.raises(InvalidInputError):
        normalize_flat(_black().astype(np.float32), _black().astype(np.float32))


def test_hot_pixels_are_found_in_the_dark() -> None:
    rng = np.random.default_rng(1)
    dark = (_black() + 20 + rng.normal(0, 3, (H, W))).astype(np.float32)
    dark[5, 7] += 400
    dark[40, 80] += 900
    coords = dark_hot_pixels(dark, k_sigma=8)
    assert coords.tolist() == [[5, 7], [40, 80]]


def test_light_minus_dark_divided_by_flat(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    signal = rng.uniform(100, 3000, (H, W))
    thermal = 30 + rng.uniform(0, 10, (H, W))
    thermal[20, 30] += 2000  # 热像素
    vignetting = _vignetting() / _vignetting()[H // 2, W // 2]
    light = (_black() + thermal + signal * vignetting).astype(np.uint16)

    dark_file, flat_file = tmp_path / "dark.npy", tmp_path / "flat.npy"
    np.save(dark_file, (_black() + thermal).astype(np.float32))
    np.save(flat_file, normalize_flat((_black() + 20000 * vignetting).astype(np.float32), _black()))
    frames = CalibrationFrames((H, W), dark=str(dark_file), flat=str(flat_file))
    cfa = light.copy()
    assert apply_calibration(cfa, frames, _black().astype(np.float32))
    # 去掉热噪声（含热像素）与暗角后，信号与真值成正比：平场按各相位中央区域的平均值归一化，
    # 每个相位一个常数（整体亮度保持在中央的水平，颜色差异由白平衡处理）
    ratio = (cfa.astype(np.float64) - _black()) / signal
    for dy in (0, 1):
        for dx in (0, 1):
            phase = ratio[dy::2, dx::2]
            assert phase.std() / phase.mean() < 0.01
    assert abs(ratio[20, 30] / ratio[22, 30] - 1) < 0.02  # 热像素已被暗场减掉

    # 尺寸不一致：不做任何事；只有偏置：减偏置
    other = light[:, :-2].copy()
    assert not apply_calibration(other, frames, _black()[:, :-2].astype(np.float32))
    np.testing.assert_array_equal(other, light[:, :-2])
    np.save(tmp_path / "bias.npy", (_black() + 5).astype(np.float32))
    only_bias = CalibrationFrames((H, W), bias=str(tmp_path / "bias.npy"))
    cfa2 = light.copy()
    apply_calibration(cfa2, only_bias, _black().astype(np.float32))
    np.testing.assert_allclose(cfa2.astype(np.float64), light.astype(np.float64) - 5, atol=1.0)
    assert not CalibrationFrames((H, W))
