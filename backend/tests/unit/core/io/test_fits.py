"""FITS（IMP-03）：读写往返、行序、各种 BITPIX、Bayer 去马赛克、头信息与拍摄信息。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tentaikansoku.core.errors import DecodeError, UnsupportedFormatError
from tentaikansoku.core.io import (
    load_linear,
    load_linear_u16,
    load_luminance,
    probe_source,
    read_metadata,
    source_kind,
)
from tentaikansoku.core.io.fits import read_fits, read_header, write_fits

COLOR = np.array([0.6, 0.35, 0.15])


def _gradient(h: int = 40, w: int = 60) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return np.stack([xx / w, yy / h, (xx + yy) / (w + h)], axis=-1)


@pytest.mark.parametrize("top_down", [True, False])
def test_rgb_round_trip_in_both_row_orders(tmp_path: Path, top_down: bool) -> None:
    image = _gradient()
    path = tmp_path / "rgb.fits"
    write_fits(path, image, bitpix=16, top_down=top_down)
    assert source_kind(path) == "fits"
    back = read_fits(path)
    assert back.shape == (40, 60, 3)
    np.testing.assert_allclose(back, image, atol=1.0 / 65535 + 1e-6)


def test_mono_8bit_and_float_scaling(tmp_path: Path) -> None:
    plane = _gradient()[..., 0]
    write_fits(tmp_path / "m8.fit", plane, bitpix=8)
    mono = read_fits(tmp_path / "m8.fit")
    assert mono.shape == (40, 60, 3)
    np.testing.assert_allclose(mono[..., 0], mono[..., 2])
    np.testing.assert_allclose(mono[..., 1], plane, atol=1 / 255 + 1e-6)
    # 浮点：已归一化的原样读入；按 ADU 存储（最大值远大于 1）的按 65535 归一化
    write_fits(tmp_path / "f.fits", plane, bitpix=-32)
    np.testing.assert_allclose(read_fits(tmp_path / "f.fits")[..., 0], plane, atol=1e-6)
    write_fits(tmp_path / "adu.fits", plane * 40000.0, bitpix=-32)
    np.testing.assert_allclose(
        read_fits(tmp_path / "adu.fits")[..., 0], plane * 40000.0 / 65535.0, atol=1e-6
    )


def _mosaic(pattern: str, h: int, w: int) -> np.ndarray:
    """按排列生成单色场景的马赛克（首行即排列的第一行）。"""
    channel = {"R": 0, "G": 1, "B": 2}
    out = np.empty((h, w))
    for dy in (0, 1):
        for dx in (0, 1):
            out[dy::2, dx::2] = COLOR[channel[pattern[dy * 2 + dx]]]
    return out


@pytest.mark.parametrize("pattern", ["RGGB", "BGGR", "GRBG", "GBRG"])
@pytest.mark.parametrize(("height", "top_down"), [(40, True), (40, False), (41, False)])
def test_bayer_patterns_demosaic_to_the_right_colors(
    tmp_path: Path, pattern: str, height: int, top_down: bool
) -> None:
    # BAYERPAT 指的是文件中第一行（存储顺序）的排列
    stored = _mosaic(pattern, height, 60)
    display = stored if top_down else stored[::-1]
    path = tmp_path / "cfa.fits"
    write_fits(path, display, bitpix=16, top_down=top_down, cards={"BAYERPAT": pattern})
    rgb = read_fits(path)
    inner = rgb[4:-4, 4:-4].reshape(-1, 3).mean(axis=0)
    np.testing.assert_allclose(inner, COLOR, atol=0.01)


def test_bayer_offsets_shift_the_pattern(tmp_path: Path) -> None:
    stored = _mosaic("GRBG", 40, 60)  # RGGB 在 x 方向偏移一格
    path = tmp_path / "offset.fits"
    write_fits(path, stored, bitpix=16, top_down=True, cards={"BAYERPAT": "RGGB", "XBAYROFF": 1})
    assert read_header(path).bayer == "GRBG"
    np.testing.assert_allclose(read_fits(path)[4:-4, 4:-4].mean(axis=(0, 1)), COLOR, atol=0.01)


def test_header_metadata_and_io_entry_points(tmp_path: Path) -> None:
    path = tmp_path / "light.fits"
    cards: dict[str, str | float | int | bool] = {
        "DATE-OBS": "2026-08-12T11:00:12.500",
        "DATE-LOC": "2026-08-12T20:00:12.500",
        "EXPTIME": 15.0,
        "FOCALLEN": 14.0,
        "INSTRUME": "ZWO ASI2600MC Pro",
        "OBJECT": "M8 O'Neil",  # 写入时单引号转义为两个
    }
    write_fits(path, _gradient(), bitpix=16, cards=cards)
    header = read_header(path)
    assert header.text("OBJECT") == "M8 O'Neil"
    assert header.get("SIMPLE") is True
    meta = read_metadata(path)
    assert meta.captured_utc == "2026-08-12T11:00:12.500000"
    assert meta.captured_local == "2026-08-12T20:00:12.500000"
    assert (meta.exposure_s, meta.focal_length_mm, meta.model) == (15.0, 14.0, "ZWO ASI2600MC Pro")

    probe = probe_source(path, thumbnail_size=32)
    assert (probe.kind, probe.width, probe.height) == ("fits", 60, 40)
    assert probe.thumbnail is not None
    assert probe.thumbnail.shape[2] == 3
    assert load_linear(path, half_size=True).shape == (20, 30, 3)
    assert load_linear_u16(path).dtype == np.uint16
    assert load_luminance(path, binning=2).shape == (20, 30)


def test_invalid_files(tmp_path: Path) -> None:
    bad = tmp_path / "bad.fits"
    bad.write_bytes(b"NOT A FITS FILE".ljust(2880, b" "))
    with pytest.raises(UnsupportedFormatError):
        read_fits(bad)
    short = tmp_path / "short.fits"
    write_fits(short, _gradient(), bitpix=16)
    short.write_bytes(short.read_bytes()[:4000])
    with pytest.raises(DecodeError):
        read_fits(short)
