from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from tentaikansoku.core.errors import DecodeError, UnsupportedFormatError
from tentaikansoku.core.io import load_linear, load_luminance, probe_source, source_kind
from tentaikansoku.core.io.metadata import read_metadata
from tentaikansoku.core.io.raster import srgb_to_linear
from tentaikansoku.testing.files import SyntheticExif, write_synthetic_jpeg


def test_source_kind() -> None:
    assert source_kind(Path("a.ARW")) == "raw"
    assert source_kind(Path("b.cr3")) == "raw"
    assert source_kind(Path("c.JPeG")) == "raster"
    assert source_kind(Path("d.txt")) is None


def test_srgb_to_linear_reference_values() -> None:
    x = np.array([0.0, 0.04045, 0.5, 1.0], dtype=np.float32)
    np.testing.assert_allclose(srgb_to_linear(x), [0.0, 0.0031308, 0.21404, 1.0], atol=1e-4)


def test_jpeg_with_exif_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "星空 001.jpg"  # 非 ASCII 路径
    write_synthetic_jpeg(path, np.full((40, 60), 0.2, np.float32), exif=SyntheticExif())
    meta = read_metadata(path)
    assert (meta.make, meta.model, meta.lens) == ("TKS", "Synthetic Camera", "Synthetic 14mm F1.8")
    assert (meta.exposure_s, meta.f_number, meta.focal_length_mm, meta.iso) == (
        15.0,
        1.8,
        14.0,
        1600,
    )
    assert meta.captured_local == "2026-08-12T19:44:12.250"
    assert meta.utc_offset == "+08:00"
    assert meta.captured_utc == "2026-08-12T11:44:12.250Z"


def test_metadata_missing_is_empty(tmp_path: Path) -> None:
    path = tmp_path / "plain.jpg"
    write_synthetic_jpeg(path, np.zeros((8, 8), np.float32))
    meta = read_metadata(path)
    assert meta.make is None
    assert meta.captured_local is None
    assert meta.captured_utc is None


def test_probe_applies_exif_orientation(tmp_path: Path) -> None:
    path = tmp_path / "portrait.jpg"
    write_synthetic_jpeg(
        path, np.full((40, 60), 0.2, np.float32), exif=SyntheticExif(orientation=6)
    )
    probe = probe_source(path, thumbnail_size=32)
    assert (probe.kind, probe.width, probe.height) == ("raster", 40, 60)
    assert probe.thumbnail is not None
    assert probe.thumbnail.shape == (32, 21, 3)


def test_load_linear_inverts_srgb(tmp_path: Path) -> None:
    path = tmp_path / "flat.png"
    cv2.imwrite(str(path), np.full((10, 12, 3), 128, np.uint8))
    linear = load_linear(path)
    assert linear.shape == (10, 12, 3)
    assert linear.dtype == np.float32
    np.testing.assert_allclose(linear, srgb_to_linear(np.float32(128 / 255)), atol=1e-6)
    assert load_linear(path, half_size=True).shape == (5, 6, 3)
    assert load_luminance(path, binning=2).shape == (5, 6)


def test_load_16bit_tiff(tmp_path: Path) -> None:
    path = tmp_path / "deep.tif"
    cv2.imwrite(str(path), np.full((6, 6, 3), 65535, np.uint16))
    np.testing.assert_allclose(load_linear(path), 1.0)


def test_errors(tmp_path: Path) -> None:
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not a jpeg")
    with pytest.raises(DecodeError):
        load_linear(broken)
    with pytest.raises(UnsupportedFormatError):
        probe_source(tmp_path / "notes.txt", thumbnail_size=64)
