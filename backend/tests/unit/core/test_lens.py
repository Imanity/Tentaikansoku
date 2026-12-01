"""镜头校正（IMP-08）：lensfun 查找、暗角增益图、畸变换算与暗角应用。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tentaikansoku.core.calibration import CalibrationFrames, apply_vignetting
from tentaikansoku.core.lens import distortion_coefficients, find_lens, vignetting_gain

W, H = 6000, 4000


def test_new_body_falls_back_to_same_maker_and_format() -> None:
    match = find_lens("SONY", "ILCE-7M5", "FE 14mm F1.8 GM", crop_factor=1.0)
    assert match is not None
    assert "14mm" in match.lens_name
    assert match.camera.maker.lower() == "sony"
    assert not match.exact_camera
    assert abs(match.camera.crop_factor - 1.0) < 0.05


def test_exact_camera_and_unknown_lens() -> None:
    match = find_lens(
        "Canon", "Canon EOS 5D Mark III", "Canon EF 16-35mm f/2.8L II USM", crop_factor=1.0
    )
    assert match is not None
    assert match.exact_camera
    assert find_lens("Canon", "Canon EOS 5D Mark III", "No Such Lens 3mm", crop_factor=1.0) is None
    assert find_lens(None, None, "FE 14mm F1.8 GM", crop_factor=1.0) is None


def test_vignetting_gain_rises_towards_corners() -> None:
    match = find_lens("SONY", "ILCE-7M5", "FE 14mm F1.8 GM", crop_factor=1.0)
    assert match is not None
    gain = vignetting_gain(match, focal_mm=14, aperture=2.8, width=W, height=H)
    assert gain is not None
    assert gain.dtype == np.float32
    assert max(gain.shape) == 512
    assert abs(gain.shape[1] / gain.shape[0] - W / H) < 0.01
    h, w = gain.shape
    assert abs(float(gain[h // 2, w // 2]) - 1.0) < 1e-6
    assert gain[0, 0] > 1.5
    row = gain[h // 2, w // 2 :]
    assert np.all(np.diff(row) >= -1e-4)  # 由中心向外单调增大
    wide_open = vignetting_gain(match, focal_mm=14, aperture=1.8, width=W, height=H)
    assert wide_open is not None
    assert wide_open[0, 0] > gain[0, 0]  # 光圈越大暗角越重


def test_distortion_converts_to_barrel_coefficients() -> None:
    match = find_lens(
        "Canon", "Canon EOS 5D Mark III", "Canon EF 16-35mm f/2.8L II USM", crop_factor=1.0
    )
    assert match is not None
    focal_px = 16 / 36 * W
    k = distortion_coefficients(match, focal_mm=16, width=W, height=H, focal_px=focal_px)
    assert k is not None
    k1, k2 = k
    r_max = math.hypot(W, H) / 2 / focal_px
    edge = k1 * r_max**2 + k2 * r_max**4
    assert k1 < 0  # 16mm 广角端是桶形畸变
    assert -0.1 < edge < 0


def test_apply_vignetting_scales_by_resized_gain(tmp_path: Path) -> None:
    yy, xx = np.mgrid[0:8, 0:12]
    gain = (1.0 + 0.1 * np.hypot(xx - 5.5, yy - 3.5)).astype(np.float32)
    np.save(tmp_path / "gain.npy", gain)
    rgb = np.full((80, 120, 3), 1000, np.uint16)
    rgb[0, 0] = 65000  # 校正后超出满量程：裁剪
    out = apply_vignetting(rgb, str(tmp_path / "gain.npy"))
    assert out.dtype == np.uint16
    assert out.shape == rgb.shape
    # 画面中心落在增益图四个格点之间（各为 1 + 0.1·√0.5），双线性插值后约 1.07
    assert abs(int(out[40, 60, 0]) - 1071) <= 10
    assert out[5, 5, 1] > 1300
    assert out[0, 0, 0] == 65535


def test_vignetting_alone_is_not_cfa_calibration() -> None:
    frames = CalibrationFrames((10, 10), vignetting="gain.npy")
    assert frames
    assert not frames.has_cfa


@pytest.mark.parametrize("aperture", [2.8, 4.0])
def test_gain_map_is_resolution_independent(aperture: float) -> None:
    match = find_lens("SONY", "ILCE-7M5", "FE 14mm F1.8 GM", crop_factor=1.0)
    assert match is not None
    big = vignetting_gain(match, focal_mm=14, aperture=aperture, width=W, height=H)
    small = vignetting_gain(match, focal_mm=14, aperture=aperture, width=W // 10, height=H // 10)
    assert big is not None
    assert small is not None
    assert abs(float(big[0, 0]) - float(small[0, 0])) < 0.05 * float(big[0, 0])
