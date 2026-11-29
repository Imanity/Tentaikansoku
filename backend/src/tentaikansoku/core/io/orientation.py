"""图像方向：LibRaw / dcraw 的 ``flip`` 编码。

``flip`` 是 3 个比特位的组合（与 dcraw ``flip_index`` 语义一致）：

- ``1``：左右翻转（在传感器坐标中）
- ``2``：上下翻转（在传感器坐标中）
- ``4``：转置（宽高互换）

常见取值：``0`` 不旋转、``3`` 旋转 180°、``5`` 逆时针 90°、``6`` 顺时针 90°。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

_EXIF_TO_FLIP = (0, 0, 1, 3, 2, 4, 6, 7, 5)  # 下标为 EXIF Orientation（1–8）


def exif_orientation_to_flip(orientation: int | None) -> int:
    """EXIF ``Orientation``（1–8）转换为 LibRaw ``flip``；未知值视为不旋转。"""
    if orientation is None or not 1 <= orientation <= 8:
        return 0
    return _EXIF_TO_FLIP[orientation]


def apply_flip[T: np.generic](image: npt.NDArray[T], flip: int) -> npt.NDArray[T]:
    """把传感器方向的图像转为显示方向。

    Args:
        image: ``(H, W)`` 或 ``(H, W, C)``，传感器方向。
        flip: LibRaw ``flip`` 值（0–7）。

    Returns:
        显示方向的视图（可能不连续，需要时自行 ``np.ascontiguousarray``）。
    """
    out = image
    if flip & 2:
        out = out[::-1]
    if flip & 1:
        out = out[:, ::-1]
    if flip & 4:
        axes: tuple[int, ...] = (1, 0, *range(2, out.ndim))
        out = out.transpose(axes)
    return out


def flipped_size(width: int, height: int, flip: int) -> tuple[int, int]:
    """传感器方向的 ``(width, height)`` 经 ``flip`` 后的显示尺寸。"""
    return (height, width) if flip & 4 else (width, height)


def flip_points(
    x: npt.NDArray[Any], y: npt.NDArray[Any], width: int, height: int, flip: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """把传感器方向的像素坐标映射到显示方向（像素中心为整数坐标）。

    Args:
        x, y: 传感器方向坐标。
        width, height: 传感器方向图像尺寸。
        flip: LibRaw ``flip`` 值。
    """
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    if flip & 2:
        ys = (height - 1) - ys
    if flip & 1:
        xs = (width - 1) - xs
    if flip & 4:
        xs, ys = ys, xs
    return xs, ys
