"""Deep Zoom（DZI）金字塔切片，供大图查看器使用（architecture/overview.md §8）。

DZI 约定：最高层 ``max_level = ceil(log2(max(W, H)))`` 为原尺寸，每降一层尺寸减半（向上取整），
第 0 层为 1×1；每层按 ``tile_size`` 切成 ``{col}_{row}`` 瓦片（本实现不用重叠）。
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import cv2
import numpy as np
import numpy.typing as npt

UInt8Array = npt.NDArray[np.uint8]


def max_level(width: int, height: int) -> int:
    return max(0, math.ceil(math.log2(max(width, height, 1))))


def level_size(width: int, height: int, level: int) -> tuple[int, int]:
    scale = 2 ** (max_level(width, height) - level)
    return max(1, math.ceil(width / scale)), max(1, math.ceil(height / scale))


def dzi_xml(width: int, height: int, *, tile_size: int, fmt: str = "jpg") -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Image xmlns="http://schemas.microsoft.com/deepzoom/2008" '
        f'Format="{fmt}" Overlap="0" TileSize="{tile_size}">'
        f'<Size Width="{width}" Height="{height}"/></Image>'
    )


def pyramid_tiles(
    image: UInt8Array, *, tile_size: int = 256
) -> Iterator[tuple[int, int, int, UInt8Array]]:
    """从最高层到第 0 层依次产出 ``(level, col, row, tile)``。

    Args:
        image: ``(H, W)`` 或 ``(H, W, 3)`` uint8，已拉伸的显示数据。
    """
    h, w = image.shape[:2]
    current = image
    for level in range(max_level(w, h), -1, -1):
        lw, lh = level_size(w, h, level)
        if (current.shape[1], current.shape[0]) != (lw, lh):
            current = np.asarray(cv2.resize(current, (lw, lh), interpolation=cv2.INTER_AREA))
        for row in range(math.ceil(lh / tile_size)):
            for col in range(math.ceil(lw / tile_size)):
                y0, x0 = row * tile_size, col * tile_size
                yield level, col, row, current[y0 : y0 + tile_size, x0 : x0 + tile_size]
