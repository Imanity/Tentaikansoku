"""支持的源文件格式。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

SourceKind = Literal["raw", "raster", "fits"]

RAW_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".3fr", ".arw", ".cr2", ".cr3", ".crw", ".dcr", ".dng", ".erf", ".iiq", ".k25",
        ".kdc", ".mef", ".mos", ".mrw", ".nef", ".nrw", ".orf", ".pef", ".raf", ".rw2",
        ".rwl", ".sr2", ".srf", ".srw", ".x3f",
    }
)  # fmt: skip
"""交给 LibRaw 解码的扩展名（小写）。"""

RASTER_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff"})
"""交给 OpenCV 解码的常规图像扩展名（小写），视为 sRGB 编码。"""

FITS_EXTENSIONS: frozenset[str] = frozenset({".fits", ".fit", ".fts"})
"""FITS（天文相机、天文软件的输出），视为线性数据。"""


def source_kind(path: Path) -> SourceKind | None:
    """按扩展名判断源文件类型；不支持时返回 ``None``。"""
    ext = path.suffix.lower()
    if ext in RAW_EXTENSIONS:
        return "raw"
    if ext in RASTER_EXTENSIONS:
        return "raster"
    if ext in FITS_EXTENSIONS:
        return "fits"
    return None
