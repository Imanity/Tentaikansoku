"""源文件读取的统一入口：按类型分派到 RAW（rawpy）或常规图像（OpenCV）。

上层只用本模块的函数，不直接调用 ``raw`` / ``raster`` 子模块。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import UnsupportedFormatError
from tentaikansoku.core.hotpixels import HotPixelMap
from tentaikansoku.core.io.formats import RASTER_EXTENSIONS, RAW_EXTENSIONS, SourceKind, source_kind
from tentaikansoku.core.io.metadata import ImageMetadata, read_metadata
from tentaikansoku.core.io.raster import raster_probe, read_raster
from tentaikansoku.core.io.raw import (
    WhiteBalance,
    decode_raw,
    raw_geometry,
    raw_luminance,
    raw_thumbnail,
    read_cfa,
)

__all__ = [
    "RASTER_EXTENSIONS",
    "RAW_EXTENSIONS",
    "ImageMetadata",
    "SourceKind",
    "SourceProbe",
    "WhiteBalance",
    "load_linear",
    "load_linear_u16",
    "load_luminance",
    "probe_source",
    "read_cfa",
    "source_kind",
]


@dataclass(frozen=True)
class SourceProbe:
    """导入时对一个源文件的快速探测结果。"""

    kind: SourceKind
    width: int
    """全分辨率宽度（显示方向）。"""
    height: int
    metadata: ImageMetadata
    thumbnail: npt.NDArray[np.uint8] | None
    """``(h, w, 3)`` uint8 sRGB 缩略图；RAW 没有内嵌预览时为 ``None``。"""


def _kind(path: Path) -> SourceKind:
    kind = source_kind(path)
    if kind is None:
        raise UnsupportedFormatError(f"不支持的文件类型：{path.suffix or path.name}")
    return kind


def probe_source(path: Path, *, thumbnail_size: int) -> SourceProbe:
    """读取尺寸、EXIF 与缩略图。RAW 只取内嵌预览，不解码像素。"""
    kind = _kind(path)
    metadata = read_metadata(path)
    if kind == "raw":
        geo = raw_geometry(path)
        thumb = raw_thumbnail(path, thumbnail_size)
        return SourceProbe(kind, geo.width, geo.height, metadata, thumb)
    width, height, thumb = raster_probe(path, thumbnail_size)
    return SourceProbe(kind, width, height, metadata, thumb)


def load_linear(
    path: Path,
    *,
    white_balance: WhiteBalance = "camera",
    half_size: bool = False,
    hot_pixels: HotPixelMap | None = None,
) -> npt.NDArray[np.float32]:
    """解码为线性 RGB。

    Args:
        path: 源文件。
        white_balance: 仅对 RAW 生效。
        half_size: 为 True 时输出约一半尺寸（RAW 跳过去马赛克，常规图像面积平均缩小）。
        hot_pixels: 坏点表，仅对 Bayer RAW 生效（去马赛克前修复）。

    Returns:
        ``(H, W, 3)`` float32 线性，通常在 [0, 1]，显示方向。
    """
    if _kind(path) == "raw":
        rgb = decode_raw(
            path, white_balance=white_balance, half_size=half_size, hot_pixels=hot_pixels
        )
        return rgb.astype(np.float32) / np.float32(65535.0)
    return read_raster(path, reduce=2 if half_size else 1)


def load_linear_u16(
    path: Path,
    *,
    white_balance: WhiteBalance = "camera",
    hot_pixels: HotPixelMap | None = None,
) -> npt.NDArray[np.uint16]:
    """全分辨率线性 RGB，uint16（满量程 65535）。堆栈时用它控制内存（比 float32 省一半）。

    ``hot_pixels`` 为坏点表，仅对 Bayer RAW 生效（去马赛克前修复）。

    Returns:
        ``(H, W, 3)`` uint16，显示方向。
    """
    if _kind(path) == "raw":
        return decode_raw(path, white_balance=white_balance, hot_pixels=hot_pixels)
    linear = read_raster(path)
    return (np.clip(linear, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)


def load_luminance(path: Path, *, binning: int = 2) -> npt.NDArray[np.float32]:
    """合并后的线性亮度图，用于星点检测与质量分析。

    Returns:
        ``(H // binning, W // binning)`` float32，显示方向。
    """
    if _kind(path) == "raw":
        return raw_luminance(path, binning=binning)
    rgb = read_raster(path, reduce=binning)
    return np.ascontiguousarray(rgb.mean(axis=2), dtype=np.float32)
