"""合成测试文件：把合成星场写成带 EXIF 的 JPEG，供导入 / 分析的测试与演示使用。

EXIF 按 TIFF 6.0 / Exif 2.3 规范手工构造（小端），只包含本项目读取的字段。
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

_ASCII, _SHORT, _LONG, _RATIONAL = 2, 3, 4, 5


@dataclass(frozen=True)
class SyntheticExif:
    make: str = "TKS"
    model: str = "Synthetic Camera"
    lens: str = "Synthetic 14mm F1.8"
    orientation: int = 1
    exposure: tuple[int, int] = (15, 1)
    f_number: tuple[int, int] = (18, 10)
    focal_length: tuple[int, int] = (14, 1)
    focal_35mm: int | None = 14
    iso: int = 1600
    datetime_original: str = "2026:08:12 19:44:12"
    subsec: str | None = "250"
    offset: str | None = "+08:00"


def _ascii(text: str) -> tuple[int, int, bytes]:
    payload = text.encode("ascii") + b"\0"
    return _ASCII, len(payload), payload


def _rational(value: tuple[int, int]) -> tuple[int, int, bytes]:
    return _RATIONAL, 1, struct.pack("<II", *value)


def _ifd(entries: dict[int, tuple[int, int, bytes]], start: int) -> bytes:
    """序列化一个 IFD（含其数据区）。``start`` 为该 IFD 在 TIFF 内的偏移。"""
    n = len(entries)
    data_start = start + 2 + 12 * n + 4
    table, data = struct.pack("<H", n), b""
    for tag in sorted(entries):
        typ, count, payload = entries[tag]
        if len(payload) <= 4:
            table += struct.pack("<HHI", tag, typ, count) + payload.ljust(4, b"\0")
        else:
            table += struct.pack("<HHII", tag, typ, count, data_start + len(data))
            data += payload + (b"\0" if len(payload) % 2 else b"")
    return table + struct.pack("<I", 0) + data


def build_exif(exif: SyntheticExif) -> bytes:
    """构造 JPEG APP1（Exif）段，含段标记与长度。"""
    sub: dict[int, tuple[int, int, bytes]] = {
        0x829A: _rational(exif.exposure),
        0x829D: _rational(exif.f_number),
        0x8827: (_SHORT, 1, struct.pack("<H", exif.iso)),
        0x9003: _ascii(exif.datetime_original),
        0x920A: _rational(exif.focal_length),
        0xA434: _ascii(exif.lens),
    }
    if exif.focal_35mm is not None:
        sub[0xA405] = (_SHORT, 1, struct.pack("<H", exif.focal_35mm))
    if exif.subsec is not None:
        sub[0x9291] = _ascii(exif.subsec)
    if exif.offset is not None:
        sub[0x9011] = _ascii(exif.offset)

    def ifd0(exif_offset: int) -> bytes:
        return _ifd(
            {
                0x010F: _ascii(exif.make),
                0x0110: _ascii(exif.model),
                0x0112: (_SHORT, 1, struct.pack("<H", exif.orientation)),
                0x8769: (_LONG, 1, struct.pack("<I", exif_offset)),
            },
            8,
        )

    exif_offset = 8 + len(ifd0(0))
    tiff = b"II*\0" + struct.pack("<I", 8) + ifd0(exif_offset) + _ifd(sub, exif_offset)
    body = b"Exif\0\0" + tiff
    return b"\xff\xe1" + struct.pack(">H", len(body) + 2) + body


def linear_to_srgb8(linear: npt.NDArray[np.float32]) -> npt.NDArray[np.uint8]:
    """线性 [0, 1] → sRGB 编码 uint8。"""
    x = np.clip(linear, 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (srgb * 255.0 + 0.5).astype(np.uint8)


def write_synthetic_jpeg(
    path: Path,
    linear: npt.NDArray[np.float32],
    *,
    exif: SyntheticExif | None = None,
    quality: int = 95,
) -> None:
    """把线性图像（``(H, W)`` 或 ``(H, W, 3)`` RGB）写成 sRGB JPEG，可附带 EXIF。"""
    rgb = linear if linear.ndim == 3 else np.repeat(linear[:, :, None], 3, axis=2)
    bgr = cv2.cvtColor(linear_to_srgb8(rgb.astype(np.float32)), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    data = buf.tobytes()
    if exif is not None:
        data = data[:2] + build_exif(exif) + data[2:]  # 紧跟 SOI 插入 APP1
    path.write_bytes(data)
