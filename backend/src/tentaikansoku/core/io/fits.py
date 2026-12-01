"""FITS（IMP-03）：读取主 HDU 中的图像，视为线性数据。

支持的范围（天文相机、Siril / PixInsight / N.I.N.A. 等常见输出）：

- ``BITPIX`` 8 / 16 / 32（整数，按 ``BZERO`` / ``BSCALE`` 换算）与 −32 / −64（浮点）；
- 二维单通道（黑白，或带 ``BAYERPAT`` 的彩色相机原始马赛克，用 OpenCV 去马赛克）与三维 3 通道 RGB；
- 行序：``ROWORDER = 'TOP-DOWN'`` 时首行在上；否则按 FITS 约定首行在下，读入后上下翻转。

不支持压缩 FITS（tile compression）与扩展 HDU 中的图像。

满量程换算：无符号 8 / 16 / 32 位整数按各自的最大值；浮点数据最大值不超过 1.5 时视为已归一化，
否则按 65535（16 位相机常见的 ADU 浮点存储）或数据最大值归一化。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.errors import DecodeError, UnsupportedFormatError

BLOCK = 2880
CARD = 80
_DTYPES = {8: ">u1", 16: ">i2", 32: ">i4", -32: ">f4", -64: ">f8"}
_FULL_SCALE = {8: 255.0, 16: 65535.0, 32: 4294967295.0}
# OpenCV 的 Bayer 代码按第二行第二、三个像素命名，与传感器左上角的排列不同
_BAYER_CODES = {
    "RGGB": cv2.COLOR_BayerBG2RGB,
    "BGGR": cv2.COLOR_BayerRG2RGB,
    "GRBG": cv2.COLOR_BayerGB2RGB,
    "GBRG": cv2.COLOR_BayerGR2RGB,
}


@dataclass(frozen=True)
class FitsHeader:
    cards: dict[str, str | float | int | bool]
    data_offset: int

    def get(self, key: str) -> str | float | int | bool | None:
        return self.cards.get(key)

    def number(self, *keys: str) -> float | None:
        for key in keys:
            value = self.cards.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
        return None

    def text(self, *keys: str) -> str | None:
        for key in keys:
            value = self.cards.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    @property
    def shape(self) -> tuple[int, int, int]:
        """``(通道数, 高, 宽)``。"""
        naxis = int(self.number("NAXIS") or 0)
        if naxis not in (2, 3):
            raise UnsupportedFormatError(f"FITS 主 HDU 不是二维或三维图像（NAXIS = {naxis}）")
        width, height = int(self.number("NAXIS1") or 0), int(self.number("NAXIS2") or 0)
        channels = int(self.number("NAXIS3") or 1) if naxis == 3 else 1
        if width <= 0 or height <= 0 or channels not in (1, 3):
            raise UnsupportedFormatError(f"不支持的 FITS 图像尺寸：{width}×{height}×{channels}")
        return channels, height, width

    @property
    def bayer(self) -> str | None:
        pattern = self.text("BAYERPAT", "COLORTYP")
        if pattern is None:
            return None
        pattern = pattern.upper().replace("'", "").strip()
        if pattern not in _BAYER_CODES:
            return None
        # 起点偏移（N.I.N.A. / ASCOM）：奇数偏移相当于把排列平移一格
        dx = int(self.number("XBAYROFF", "BAYOFFX") or 0) % 2
        dy = int(self.number("YBAYROFF", "BAYOFFY") or 0) % 2
        grid = [pattern[0:2], pattern[2:4]]
        if dy:
            grid = grid[::-1]
        if dx:
            grid = [row[::-1] for row in grid]
        return grid[0] + grid[1]


def _value(raw: str) -> str | float | int | bool:
    raw = raw.strip()
    if raw.startswith("'"):
        end = raw.find("'", 1)
        while end != -1 and end + 1 < len(raw) and raw[end + 1] == "'":  # 两个引号表示一个
            end = raw.find("'", end + 2)
        return raw[1 : end if end != -1 else None].replace("''", "'").rstrip()
    token = raw.split("/", 1)[0].strip()
    if token == "T":
        return True
    if token == "F":
        return False
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token.replace("D", "E"))
    except ValueError:
        return token


def read_header(path: Path) -> FitsHeader:
    """读取主 HDU 头。"""
    cards: dict[str, str | float | int | bool] = {}
    try:
        with path.open("rb") as fh:
            offset = 0
            while True:
                block = fh.read(BLOCK)
                if len(block) < BLOCK:
                    raise DecodeError(f"FITS 头不完整：{path.name}")
                offset += BLOCK
                for i in range(0, BLOCK, CARD):
                    card = block[i : i + CARD].decode("ascii", errors="replace")
                    key = card[:8].strip()
                    if offset == BLOCK and i == 0 and key != "SIMPLE":
                        raise UnsupportedFormatError(f"不是 FITS 文件：{path.name}")
                    if key == "END":
                        return FitsHeader(cards, offset)
                    if card[8:10] == "= " and key:
                        cards[key] = _value(card[10:])
                if offset > 1000 * BLOCK:
                    raise DecodeError(f"FITS 头过长：{path.name}")
    except OSError as exc:
        raise DecodeError(f"无法读取文件：{path.name}：{exc}") from exc


def read_fits(path: Path) -> npt.NDArray[np.float32]:
    """读取为线性 RGB。

    Returns:
        ``(H, W, 3)`` float32，通常在 [0, 1]，显示方向（首行在上）。
    """
    header = read_header(path)
    channels, height, width = header.shape
    bitpix = int(header.number("BITPIX") or 0)
    dtype = _DTYPES.get(bitpix)
    if dtype is None:
        raise UnsupportedFormatError(f"不支持的 FITS BITPIX：{bitpix}")
    count = channels * height * width
    try:
        raw = np.fromfile(path, dtype=dtype, count=count, offset=header.data_offset)
    except (OSError, ValueError) as exc:
        raise DecodeError(f"无法读取 FITS 数据：{path.name}：{exc}") from exc
    if raw.size < count:
        raise DecodeError(f"FITS 数据不完整：{path.name}")
    data = raw.reshape(channels, height, width).astype(np.float64)
    bzero, bscale = header.number("BZERO") or 0.0, header.number("BSCALE") or 1.0
    data = data * bscale + bzero
    data = _normalize(data, bitpix)
    bottom_up = str(header.text("ROWORDER") or "BOTTOM-UP").upper() != "TOP-DOWN"
    if bottom_up:
        data = data[:, ::-1, :]
    if channels == 3:
        rgb = np.moveaxis(data, 0, -1)
    else:
        plane = data[0]
        pattern = header.bayer
        if pattern is not None:
            # 翻转行序会改变排列的起点：首行在下时，奇数高度不影响，偶数行数翻转后行对调
            if bottom_up and height % 2 == 0:
                pattern = pattern[2:4] + pattern[0:2]
            mosaic = (np.clip(plane, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
            demosaiced = cv2.cvtColor(mosaic, _BAYER_CODES[pattern])
            rgb = demosaiced.astype(np.float64) / 65535.0
        else:
            rgb = np.repeat(plane[..., None], 3, axis=2)
    return np.ascontiguousarray(rgb, dtype=np.float32)


def _normalize(data: npt.NDArray[np.float64], bitpix: int) -> npt.NDArray[np.float64]:
    if bitpix in _FULL_SCALE:
        # 有符号整数无偏移（如 BITPIX 16 且 BZERO 0）时同样按无符号满量程换算
        return data / _FULL_SCALE[bitpix]
    finite = data[np.isfinite(data)]
    peak = float(finite.max()) if finite.size else 1.0
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if peak <= 1.5:
        return data
    if peak <= 65535.0 * 1.1:
        return data / 65535.0
    return data / peak


def fits_probe(path: Path, max_side: int) -> tuple[int, int, npt.NDArray[np.uint8]]:
    """尺寸与 sRGB 缩略图（自动拉伸）。"""
    rgb = read_fits(path)
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = rgb
    if scale < 1.0:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        small = np.asarray(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), dtype=np.float32)
    return w, h, auto_stretch(small)


def write_fits(
    path: Path,
    image: npt.NDArray[np.floating] | npt.NDArray[np.integer],
    *,
    bitpix: int = 16,
    cards: dict[str, str | float | int | bool] | None = None,
    top_down: bool = False,
) -> None:
    """写出简单的 FITS（测试与演示用）。``image`` 为 ``(H, W)`` 或 ``(H, W, 3)``，[0, 1] 线性。"""
    data = np.asarray(image, dtype=np.float64)
    planes = data[None] if data.ndim == 2 else np.moveaxis(data, -1, 0)
    if not top_down:
        planes = planes[:, ::-1, :]
    header: list[tuple[str, str | float | int | bool]] = [
        ("SIMPLE", True),
        ("BITPIX", bitpix),
        ("NAXIS", 2 if data.ndim == 2 else 3),
        ("NAXIS1", data.shape[1]),
        ("NAXIS2", data.shape[0]),
    ]
    if data.ndim == 3:
        header.append(("NAXIS3", 3))
    if bitpix == 16:
        header += [("BZERO", 32768), ("BSCALE", 1)]
        stored = (np.clip(planes, 0, 1) * 65535.0 + 0.5).astype(np.int64) - 32768
    elif bitpix == 8:
        stored = (np.clip(planes, 0, 1) * 255.0 + 0.5).astype(np.int64)
    else:
        stored = planes
    if top_down:
        header.append(("ROWORDER", "TOP-DOWN"))
    header += list((cards or {}).items())
    text = ""
    for key, value in header:
        if isinstance(value, bool):
            rendered = f"{'T' if value else 'F':>20}"
        elif isinstance(value, str):
            rendered = f"'{value.replace(chr(39), chr(39) * 2):<8}'"
        else:
            rendered = f"{value:>20}"
        text += f"{key:<8}= {rendered}".ljust(CARD)[:CARD]
    text += "END".ljust(CARD)
    text = text.ljust(-(-len(text) // BLOCK) * BLOCK)
    payload = stored.astype(_DTYPES[bitpix]).tobytes()
    payload += b"\0" * (-len(payload) % BLOCK)
    path.write_bytes(text.encode("ascii") + payload)
