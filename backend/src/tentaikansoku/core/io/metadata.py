"""拍摄元数据（EXIF，exifread 实现，ADR-0005）。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import exifread

from tentaikansoku.core.errors import DecodeError
from tentaikansoku.core.io.fits import read_header
from tentaikansoku.core.io.formats import FITS_EXTENSIONS

_DATETIME = re.compile(r"^(\d{4}):(\d{2}):(\d{2})[ T](\d{2}):(\d{2}):(\d{2})")
_OFFSET = re.compile(r"^([+-])(\d{2}):?(\d{2})$")


@dataclass(frozen=True)
class ImageMetadata:
    """一张照片的拍摄信息。缺失的字段为 ``None``。

    时间按 AGENTS.md §6：``captured_local`` 保留 EXIF 本地时间原值（ISO 8601，无时区），
    ``utc_offset`` 可得时记录，此时 ``captured_utc`` 为换算后的 UTC 时间。
    """

    make: str | None = None
    model: str | None = None
    lens: str | None = None
    focal_length_mm: float | None = None
    focal_length_35mm: float | None = None
    f_number: float | None = None
    exposure_s: float | None = None
    iso: int | None = None
    captured_local: str | None = None
    utc_offset: str | None = None
    captured_utc: str | None = None
    orientation: int | None = None


def read_metadata(path: Path) -> ImageMetadata:
    """读取 EXIF。文件可读但没有 EXIF 时返回空的 :class:`ImageMetadata`。

    Raises:
        DecodeError: 文件无法读取。
    """
    if path.suffix.lower() in FITS_EXTENSIONS:
        return _fits_metadata(path)
    try:
        with path.open("rb") as fh:
            tags: dict[str, Any] = exifread.process_file(fh, details=False)
    except OSError as exc:
        raise DecodeError(f"无法读取文件：{path.name}：{exc}") from exc
    except Exception:  # noqa: BLE001 —— 第三方解析器遇到异常数据可能抛任意异常；缺 EXIF 不阻断导入
        return ImageMetadata()

    local = _datetime(_text(tags, "EXIF DateTimeOriginal") or _text(tags, "Image DateTime"))
    subsec = _text(tags, "EXIF SubSecTimeOriginal")
    if local is not None and subsec and subsec.isdigit():
        local = f"{local}.{subsec}"
    offset = _offset(_text(tags, "EXIF OffsetTimeOriginal") or _text(tags, "EXIF OffsetTime"))
    iso = _number(tags, "EXIF ISOSpeedRatings") or _number(tags, "EXIF PhotographicSensitivity")
    orientation = _number(tags, "Image Orientation")
    return ImageMetadata(
        make=_text(tags, "Image Make"),
        model=_text(tags, "Image Model"),
        lens=_text(tags, "EXIF LensModel"),
        focal_length_mm=_number(tags, "EXIF FocalLength"),
        focal_length_35mm=_positive(_number(tags, "EXIF FocalLengthIn35mmFilm")),
        f_number=_number(tags, "EXIF FNumber"),
        exposure_s=_number(tags, "EXIF ExposureTime"),
        iso=int(iso) if iso else None,
        captured_local=local,
        utc_offset=offset,
        captured_utc=_to_utc(local, offset),
        orientation=int(orientation) if orientation else None,
    )


def camera_vignetting_correction(path: Path) -> bool | None:
    """相机是否已在 RAW 数据中做了暗角（周边光量）补偿；无法判断时返回 ``None``。

    目前只识别 Sony（MakerNote ``VignettingCorrection``：Auto → 已补偿，Off → 未补偿）。
    实测 α7 V + FE 14mm GM 在 Auto 时，ARW 画面边缘比 lensfun 标定的暗角亮约 30%：机身已在
    RAW 中做了部分补偿，再按 lensfun 校正会过度。其他品牌的暗角补偿只作用于机内 JPEG。
    需要解析 MakerNote，比 :func:`read_metadata` 慢，只对少数文件调用。
    """
    try:
        with path.open("rb") as fh:
            tags: dict[str, Any] = exifread.process_file(fh, details=True)
    except Exception:  # noqa: BLE001 —— 第三方解析器遇到异常数据可能抛任意异常；只是辅助判断
        return None
    value = _text(tags, "MakerNote VignettingCorrection")
    if value is None:
        return None
    lowered = value.lower()
    if lowered in ("auto", "on"):
        return True
    if lowered == "off":
        return False
    return None


def _text(tags: dict[str, Any], key: str) -> str | None:
    tag = tags.get(key)
    if tag is None:
        return None
    text = str(tag.printable if hasattr(tag, "printable") else tag).strip().strip("\x00").strip()
    return text or None


def _number(tags: dict[str, Any], key: str) -> float | None:
    tag = tags.get(key)
    if tag is None:
        return None
    values = getattr(tag, "values", tag)
    if isinstance(values, list | tuple):
        if not values:
            return None
        values = values[0]
    try:
        return float(values)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _positive(value: float | None) -> float | None:
    return value if value is not None and value > 0 else None


def _datetime(raw: str | None) -> str | None:
    if raw is None:
        return None
    match = _DATETIME.match(raw)
    if match is None:
        return None
    y, mo, d, h, mi, s = match.groups()
    return f"{y}-{mo}-{d}T{h}:{mi}:{s}"


def _offset(raw: str | None) -> str | None:
    if raw is None:
        return None
    match = _OFFSET.match(raw.strip())
    if match is None:
        return None
    sign, hh, mm = match.groups()
    return f"{sign}{hh}:{mm}"


def _to_utc(local: str | None, offset: str | None) -> str | None:
    if local is None or offset is None:
        return None
    try:
        naive = datetime.fromisoformat(local)
    except ValueError:
        return None
    sign = -1 if offset.startswith("-") else 1
    hours, minutes = int(offset[1:3]), int(offset[4:6])
    tz = timezone(sign * timedelta(hours=hours, minutes=minutes))
    utc = naive.replace(tzinfo=tz).astimezone(UTC)
    timespec = "milliseconds" if utc.microsecond else "seconds"
    return utc.isoformat(timespec=timespec).replace("+00:00", "Z")


def _fits_metadata(path: Path) -> ImageMetadata:
    """FITS 头中的拍摄信息。

    ``DATE-OBS`` 按 FITS 约定为 UTC；``DATE-LOC`` 为本地时间（N.I.N.A. 等会写）。
    """
    header = read_header(path)
    utc = _fits_time(header.text("DATE-OBS"))
    local = _fits_time(header.text("DATE-LOC")) or utc
    exposure = header.number("EXPTIME", "EXPOSURE")
    focal = header.number("FOCALLEN")
    gain = header.number("ISOSPEED", "GAIN")
    return ImageMetadata(
        model=header.text("INSTRUME"),
        lens=header.text("TELESCOP"),
        focal_length_mm=focal if focal and focal > 0 else None,
        exposure_s=exposure if exposure and exposure > 0 else None,
        iso=int(gain) if gain is not None and gain >= 0 else None,
        captured_local=local,
        utc_offset="+00:00" if utc and local == utc else None,
        captured_utc=utc,
    )


def _fits_time(value: str | None) -> str | None:
    """``2026-08-12T20:00:12.345`` → ISO 8601（去掉时区标记，秒的小数保留）。"""
    if not value:
        return None
    text = value.strip().rstrip("Z")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed.replace(tzinfo=None).isoformat()
