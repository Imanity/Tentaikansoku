"""有界内存的16-bit透明PNG与BigTIFF导出。"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import InvalidInputError


def _rgba(
    image: npt.NDArray[np.float32], alpha: npt.NDArray[np.float32], y: int, end: int
) -> npt.NDArray[np.uint16]:
    block = np.empty((end - y, image.shape[1], 4), dtype=np.uint16)
    block[..., :3] = np.asarray(np.clip(image[y:end], 0, 1) * 65535 + 0.5, dtype=np.uint16)
    block[..., 3] = np.asarray(np.clip(alpha[y:end], 0, 1) * 65535 + 0.5, dtype=np.uint16)
    return block


def _png_chunk(stream: BinaryIO, kind: bytes, data: bytes) -> None:
    stream.write(struct.pack(">I", len(data)))
    stream.write(kind)
    stream.write(data)
    stream.write(struct.pack(">I", zlib.crc32(kind + data)))


def write_rgba16(
    path: Path,
    image: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    *,
    check: Callable[[], None],
    progress: Callable[[int, int], None],
) -> None:
    """逐行/条带写出线性RGBA；RGB ``(H,W,3)`` 与alpha ``(H,W)`` 均为float32。

    PNG使用16-bit非预乘alpha；TIFF始终使用无压缩BigTIFF和非预乘alpha，避免4GB偏移上限。
    """
    h, w = image.shape[:2]
    if image.shape != (h, w, 3) or alpha.shape != (h, w):
        raise InvalidInputError("RGBA导出图像与透明度尺寸不一致")
    if path.suffix.lower() == ".png":
        compressor = zlib.compressobj(level=4)
        with path.open("wb") as stream:
            stream.write(b"\x89PNG\r\n\x1a\n")
            _png_chunk(stream, b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 6, 0, 0, 0))
            for y in range(h):
                check()
                rgba = _rgba(image, alpha, y, y + 1).astype(">u2")
                data = compressor.compress(b"\0" + rgba.tobytes())
                if data:
                    _png_chunk(stream, b"IDAT", data)
                if y % 128 == 0:
                    progress(y, h)
            _png_chunk(stream, b"IDAT", compressor.flush())
            _png_chunk(stream, b"IEND", b"")
        progress(h, h)
        return
    rows = 64
    strips = (h + rows - 1) // rows
    # BigTIFF头16B、目录计数8B、12个20B目录项、下一目录指针8B。
    array_start = 16 + 8 + 12 * 20 + 8
    pixel_start = array_start + (16 * strips if strips > 1 else 0)
    offsets = [pixel_start + y * w * 8 for y in range(0, h, rows)]
    sizes = [min(rows, h - y) * w * 8 for y in range(0, h, rows)]
    with path.open("wb") as stream:
        stream.write(struct.pack("<2sHHHQ", b"II", 43, 8, 0, 16))
        stream.write(struct.pack("<Q", 12))
        tags = [
            (256, 4, 1, w),
            (257, 4, 1, h),
            (258, 3, 4, int.from_bytes(struct.pack("<4H", 16, 16, 16, 16), "little")),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 16, strips, array_start if strips > 1 else offsets[0]),
            (277, 3, 1, 4),
            (278, 4, 1, rows),
            (279, 16, strips, array_start + strips * 8 if strips > 1 else sizes[0]),
            (284, 3, 1, 1),
            (338, 3, 1, 2),
            (339, 3, 4, int.from_bytes(struct.pack("<4H", 1, 1, 1, 1), "little")),
        ]
        for tag, typ, count, value in tags:
            stream.write(struct.pack("<HHQQ", tag, typ, count, value))
        stream.write(struct.pack("<Q", 0))
        if strips > 1:
            stream.write(struct.pack(f"<{strips}Q", *offsets))
            stream.write(struct.pack(f"<{strips}Q", *sizes))
        for y in range(0, h, rows):
            check()
            end = min(h, y + rows)
            stream.write(_rgba(image, alpha, y, end).astype("<u2").tobytes())
            progress(end, h)
