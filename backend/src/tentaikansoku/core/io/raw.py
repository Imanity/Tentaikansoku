"""RAW 解码（rawpy / LibRaw，ADR-0005）。

要点：

- 解码时 ``user_flip=0``，先按 ``sizes.crop_*`` 裁掉无效区（裁切坐标是传感器方向），
  再按 ``sizes.flip`` 转为显示方向。
- 输出为线性 sRGB 原色、相机（或日光）白平衡、16 bit。
- 给出坏点表时，在去马赛克前原地修复 CFA 数据（``raw_image_visible`` 是 LibRaw 缓冲区的视图）。
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt
import rawpy

from tentaikansoku.core.calibration import (
    CalibrationFrames,
    apply_calibration,
    apply_vignetting,
)
from tentaikansoku.core.errors import DecodeError, UnsupportedFormatError
from tentaikansoku.core.hotpixels import HotPixelMap, repair_cfa
from tentaikansoku.core.io.orientation import apply_flip, flipped_size

WhiteBalance = Literal["camera", "daylight"]

_REDUCED_FLAGS = (
    cv2.IMREAD_REDUCED_COLOR_8,
    cv2.IMREAD_REDUCED_COLOR_4,
    cv2.IMREAD_REDUCED_COLOR_2,
    cv2.IMREAD_COLOR,
)


@dataclass(frozen=True)
class CropBox:
    """有效区域（传感器方向，像素）。"""

    left: int
    top: int
    width: int
    height: int


@dataclass(frozen=True)
class RawGeometry:
    """RAW 的几何信息。``width`` / ``height`` 为裁切并定向后的全分辨率尺寸。"""

    crop: CropBox
    flip: int
    width: int
    height: int


@contextmanager
def _open(path: Path) -> Iterator[rawpy.RawPy]:
    try:
        if path.name.isascii() and str(path).isascii():
            raw = rawpy.imread(str(path))
        else:  # LibRaw 在 Windows 上按本地代码页打开文件；非 ASCII 路径改为内存读取
            raw = rawpy.imread(io.BytesIO(path.read_bytes()))
    except rawpy.LibRawFileUnsupportedError as exc:
        raise UnsupportedFormatError(f"LibRaw 不支持该文件：{path.name}") from exc
    except (rawpy.LibRawError, OSError) as exc:
        raise DecodeError(f"RAW 无法打开：{path.name}：{exc}") from exc
    try:
        yield raw
    except rawpy.LibRawError as exc:
        raise DecodeError(f"RAW 解码失败：{path.name}：{exc}") from exc
    finally:
        raw.close()


def _geometry(raw: rawpy.RawPy) -> RawGeometry:
    s = raw.sizes
    full_w, full_h = int(s.width), int(s.height)
    left, top = int(s.crop_left_margin), int(s.crop_top_margin)
    width, height = int(s.crop_width), int(s.crop_height)
    valid = width > 0 and height > 0 and left + width <= full_w and top + height <= full_h
    crop = CropBox(left, top, width, height) if valid else CropBox(0, 0, full_w, full_h)
    flip = int(s.flip) & 7
    out_w, out_h = flipped_size(crop.width, crop.height, flip)
    return RawGeometry(crop=crop, flip=flip, width=out_w, height=out_h)


def raw_geometry(path: Path) -> RawGeometry:
    """读取几何信息（不解码像素）。"""
    with _open(path) as raw:
        return _geometry(raw)


def _is_bayer(raw: rawpy.RawPy) -> bool:
    pattern = raw.raw_pattern
    return raw.raw_type == rawpy.RawType.Flat and pattern is not None and pattern.shape == (2, 2)


def _active_cfa(raw: rawpy.RawPy, crop: CropBox) -> npt.NDArray[np.uint16]:
    """有效区内的 CFA 数据（LibRaw 缓冲区的视图，修改会影响后续 ``postprocess``）。"""
    visible: npt.NDArray[np.uint16] = raw.raw_image_visible
    return visible[crop.top : crop.top + crop.height, crop.left : crop.left + crop.width]


def read_cfa(path: Path) -> npt.NDArray[np.uint16] | None:
    """读取有效区内的 Bayer CFA 原始数据（不去马赛克），用于热像素检测。

    Returns:
        ``(H, W)`` uint16，传感器方向，已裁掉无效区；非 Bayer（X-Trans、线性 DNG 等）返回 ``None``。
    """
    with _open(path) as raw:
        if not _is_bayer(raw):
            return None
        return np.array(_active_cfa(raw, _geometry(raw).crop), dtype=np.uint16, copy=True)


def read_cfa_black(path: Path) -> tuple[npt.NDArray[np.uint16], npt.NDArray[np.float32]] | None:
    """有效区内的 Bayer CFA 与 2×2 各相位的黑电平（ADU），用于生成主校准帧。

    Returns:
        ``(cfa, black)``：``(H, W)`` uint16 与 ``(2, 2)`` float32；非 Bayer 返回 ``None``。
    """
    with _open(path) as raw:
        if not _is_bayer(raw):
            return None
        c = _geometry(raw).crop
        cfa = np.array(_active_cfa(raw, c), dtype=np.uint16, copy=True)
        return cfa, _black_pattern(raw, c)


def _black_pattern(raw: rawpy.RawPy, crop: CropBox) -> npt.NDArray[np.float32]:
    """有效区左上角起 2×2 各相位的黑电平。"""
    colors = raw.raw_colors_visible[crop.top : crop.top + 2, crop.left : crop.left + 2]
    levels = np.asarray(raw.black_level_per_channel, dtype=np.float32)
    return np.asarray(levels[colors], dtype=np.float32)


def decode_raw(
    path: Path,
    *,
    white_balance: WhiteBalance = "camera",
    half_size: bool = False,
    hot_pixels: HotPixelMap | None = None,
    calibration: CalibrationFrames | None = None,
) -> npt.NDArray[np.uint16]:
    """解码为线性 RGB。

    Args:
        path: RAW 文件。
        white_balance: ``camera`` 使用相机记录的白平衡，``daylight`` 使用日光白平衡。
        half_size: 为 True 时跳过去马赛克、2×2 合并（快一倍，尺寸减半）。
        hot_pixels: 坏点表；有效区尺寸一致的 Bayer RAW 会在去马赛克前修复，其余情况忽略。
        calibration: 主校准帧；有效区尺寸一致的 Bayer RAW 会在去马赛克前先校准（再修复坏点）。

    Returns:
        ``(H, W, 3)`` uint16，线性，显示方向。``half_size`` 时尺寸约为全分辨率的一半。
    """
    with _open(path) as raw:
        geo = _geometry(raw)
        if calibration and _is_bayer(raw):
            c = geo.crop
            black = np.tile(_black_pattern(raw, c), (c.height // 2 + 1, c.width // 2 + 1))
            apply_calibration(_active_cfa(raw, c), calibration, black[: c.height, : c.width])
        if hot_pixels is not None and len(hot_pixels) and _is_bayer(raw):
            c = geo.crop
            if hot_pixels.sensor_shape == (c.height, c.width):
                repair_cfa(_active_cfa(raw, c), hot_pixels.coords)
        rgb = raw.postprocess(
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=16,
            use_camera_wb=white_balance == "camera",
            use_auto_wb=False,
            output_color=rawpy.ColorSpace.sRGB,
            demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
            half_size=half_size,
            user_flip=0,
        )
    f = 2 if half_size else 1
    c = geo.crop
    cropped = rgb[c.top // f : (c.top + c.height) // f, c.left // f : (c.left + c.width) // f]
    oriented = np.ascontiguousarray(apply_flip(cropped, geo.flip), dtype=np.uint16)
    if calibration is not None and calibration.vignetting:
        return apply_vignetting(oriented, calibration.vignetting)
    return oriented


def raw_luminance(path: Path, *, binning: int = 2) -> npt.NDArray[np.float32]:
    """直接从 CFA 数据得到合并后的亮度图（不去马赛克、不受白平衡影响），用于星点分析。

    减去各通道黑电平后按 ``(white - black)`` 归一化，再做 ``binning × binning`` 平均。
    坐标换算：合并图像素 ``(bx, by)`` 的中心对应全分辨率 ``(bx·b + (b-1)/2, by·b + (b-1)/2)``。

    Returns:
        ``(H // b, W // b)`` float32，显示方向，饱和约为 1.0。
    """
    if binning < 1:
        raise ValueError("binning 必须 ≥ 1")
    with _open(path) as raw:
        geo = _geometry(raw)
        if raw.raw_type != rawpy.RawType.Flat:
            linear = None
        else:
            c = geo.crop
            h = c.height // binning * binning
            w = c.width // binning * binning
            cfa = raw.raw_image_visible[c.top : c.top + h, c.left : c.left + w]
            colors = raw.raw_colors_visible[c.top : c.top + h, c.left : c.left + w]
            black = np.asarray(raw.black_level_per_channel, dtype=np.float32)
            white = float(raw.white_level)
            linear = cfa.astype(np.float32)
            linear -= black[colors]
            linear /= max(white - float(black.mean()), 1.0)
    if linear is None:  # 非拜耳（如线性 DNG）：退回半尺寸解码后取平均
        rgb = decode_raw(path, half_size=True).astype(np.float32) / 65535.0
        lum = rgb.mean(axis=2)
        if binning == 2:
            return np.ascontiguousarray(lum, dtype=np.float32)
        h2, w2 = round(geo.height / binning), round(geo.width / binning)
        resized = cv2.resize(lum, (w2, h2), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(resized, dtype=np.float32)
    hb, wb = linear.shape[0] // binning, linear.shape[1] // binning
    binned = linear.reshape(hb, binning, wb, binning).mean(axis=(1, 3), dtype=np.float32)
    return np.ascontiguousarray(apply_flip(binned, geo.flip), dtype=np.float32)


def raw_thumbnail(path: Path, max_side: int) -> npt.NDArray[np.uint8] | None:
    """取出内嵌预览图并缩到长边 ``max_side``；没有可用预览时返回 ``None``。

    Returns:
        ``(h, w, 3)`` uint8 RGB，显示方向。
    """
    with _open(path) as raw:
        flip = _geometry(raw).flip
        try:
            thumb = raw.extract_thumb()
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            return None
    if thumb.format == rawpy.ThumbFormat.JPEG and isinstance(thumb.data, bytes):
        image = _decode_jpeg_reduced(thumb.data, max_side)
        if image is None:
            return None
    else:
        image = np.asarray(thumb.data, dtype=np.uint8)
        if image.ndim != 3 or image.shape[2] != 3:
            return None
    return fit_within(np.ascontiguousarray(apply_flip(image, flip)), max_side)


def _decode_jpeg_reduced(data: bytes, max_side: int) -> npt.NDArray[np.uint8] | None:
    """以尽量小的缩小倍数解码 JPEG，保证长边不小于 ``max_side``（内嵌图本身更小时除外）。"""
    buf = np.frombuffer(data, dtype=np.uint8)
    for flag in _REDUCED_FLAGS:
        bgr = cv2.imdecode(buf, flag | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            return None
        if max(bgr.shape[:2]) >= max_side or flag == cv2.IMREAD_COLOR:
            return np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
    return None


def fit_within(image: npt.NDArray[np.uint8], max_side: int) -> npt.NDArray[np.uint8]:
    """等比缩小到长边不超过 ``max_side``（不放大）。"""
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return image
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.asarray(cv2.resize(image, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)
