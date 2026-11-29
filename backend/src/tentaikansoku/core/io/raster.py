"""常规图像（JPEG / PNG / TIFF）解码。

这类文件视为 **sRGB 编码**（algorithms.md §2），读入后做逆 gamma 得到线性数据。
OpenCV 解码时会按 EXIF Orientation 自动转为显示方向。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import DecodeError
from tentaikansoku.core.io.raw import fit_within


def srgb_to_linear(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """sRGB 传递函数的逆变换。输入输出均为 [0, 1] float32。"""
    low = x / 12.92
    high = np.power((x + 0.055) / 1.055, 2.4, dtype=np.float32)
    return np.where(x <= 0.04045, low, high).astype(np.float32, copy=False)


def _read(path: Path) -> npt.NDArray[np.generic]:
    try:
        buf = np.fromfile(path, dtype=np.uint8)  # 兼容 Windows 非 ASCII 路径
    except OSError as exc:
        raise DecodeError(f"无法读取文件：{path.name}：{exc}") from exc
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)
    if image is None:
        raise DecodeError(f"图像无法解码：{path.name}")
    return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def _normalize(image: npt.NDArray[np.generic]) -> npt.NDArray[np.float32]:
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    if image.dtype == np.uint16:
        return image.astype(np.float32) / 65535.0
    return np.clip(image.astype(np.float32), 0.0, 1.0)


def read_raster(path: Path, *, reduce: int = 1) -> npt.NDArray[np.float32]:
    """读取为线性 RGB。

    Args:
        path: 图像文件。
        reduce: 缩小倍数（面积平均），1 表示原尺寸。

    Returns:
        ``(H, W, 3)`` float32 线性，[0, 1]，显示方向。
    """
    linear = srgb_to_linear(_normalize(_read(path)))
    if reduce > 1:
        h, w = linear.shape[:2]
        size = (max(1, w // reduce), max(1, h // reduce))
        linear = np.asarray(cv2.resize(linear, size, interpolation=cv2.INTER_AREA))
    return np.ascontiguousarray(linear, dtype=np.float32)


def raster_probe(path: Path, max_side: int) -> tuple[int, int, npt.NDArray[np.uint8]]:
    """读取显示方向的尺寸并生成缩略图（sRGB uint8，长边 ``max_side``）。

    Returns:
        ``(width, height, thumbnail)``。
    """
    image = _read(path)
    h, w = image.shape[:2]
    if image.dtype == np.uint8:
        display = image.astype(np.uint8, copy=False)
    else:
        display = (np.clip(_normalize(image), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return w, h, fit_within(np.ascontiguousarray(display), max_side)
