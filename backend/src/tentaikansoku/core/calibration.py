"""校准帧（IMP-07，algorithms.md §2）：主暗场 / 平场 / 偏置的生成与应用（Bayer CFA 域）。

全部在传感器方向、有效区内的 CFA 数据上进行，去马赛克之前：

- **主暗场 / 主偏置**：多帧逐像素合并（与天空堆栈相同的合并方法，``auto`` 按帧数选择），
  保留原始 ADU（含黑电平）；
- **主平场**：多帧合并后减去偏置（或黑电平），每个 2×2 相位（R / G1 / G2 / B）按中央区域的平均值
  归一化到 1，限制在 [0.05, 20]；
- **应用**：``signal = (light − dark) / flat``（没有暗场时减偏置，都没有时减黑电平），
  再加回黑电平写回 CFA——LibRaw 去马赛克时会自己减黑电平。
- 主暗场中明显偏高的像素作为坏点表（与序列检测的坏点合并修复）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.stack.combine import StackMethod, combine

Float32Array = npt.NDArray[np.float32]
_STRIP_ROWS = 256
_FLAT_RANGE = (0.05, 20.0)
_FLAT_CENTER = 0.5  # 平场归一化用的中央区域边长比例


@dataclass(frozen=True)
class CalibrationFrames:
    """主校准帧文件（``.npy`` float32，传感器方向有效区内，ADU）；只对尺寸一致的帧生效。"""

    sensor_shape: tuple[int, int]
    dark: str | None = None
    bias: str | None = None
    flat: str | None = None
    vignetting: str | None = None
    """镜头暗角校正增益图（``.npy`` float32，显示方向，任意分辨率，中心为 1）；去马赛克后相乘。"""

    def __bool__(self) -> bool:
        return any((self.dark, self.bias, self.flat, self.vignetting))

    @property
    def has_cfa(self) -> bool:
        """是否有在 CFA 域应用的主校准帧。"""
        return any((self.dark, self.bias, self.flat))


def combine_masters(
    frames: Sequence[npt.NDArray[np.uint16]] | npt.NDArray[np.uint16],
    *,
    method: StackMethod = "auto",
    kappa: float = 3.0,
) -> Float32Array:
    """逐像素合并多帧 CFA（按行条带，内存与帧数 × 条带成正比）。

    Args:
        frames: ``N`` 个 ``(H, W)`` uint16，或 ``(N, H, W)``（可以是内存映射）。

    Returns:
        ``(H, W)`` float32，ADU。
    """
    if len(frames) == 0:
        raise InvalidInputError("没有校准帧")
    shape = frames[0].shape
    if any(f.shape != shape for f in frames):
        raise InvalidInputError("校准帧尺寸不一致")
    height = shape[0]
    out = np.empty(shape, dtype=np.float32)
    for y0 in range(0, height, _STRIP_ROWS):
        y1 = min(height, y0 + _STRIP_ROWS)
        block = np.stack([np.asarray(f[y0:y1], dtype=np.float32) for f in frames])[..., None]
        result, _ = combine(block, method, kappa=kappa)
        out[y0:y1] = result[..., 0]
    return out


def normalize_flat(flat: Float32Array, offset: Float32Array | float) -> Float32Array:
    """平场减去偏置（或黑电平），每个 2×2 相位按中央区域的平均值归一化到 1。"""
    signal = np.asarray(flat, dtype=np.float32) - offset
    h, w = signal.shape
    cy0, cy1 = int(h * (1 - _FLAT_CENTER) / 2), int(h * (1 + _FLAT_CENTER) / 2)
    cx0, cx1 = int(w * (1 - _FLAT_CENTER) / 2), int(w * (1 + _FLAT_CENTER) / 2)
    out = np.empty_like(signal)
    for dy in (0, 1):
        for dx in (0, 1):
            phase = signal[dy::2, dx::2]
            # 中央区域内属于该相位的像素：行号 % 2 == dy、列号 % 2 == dx
            center = signal[cy0 + (dy - cy0) % 2 : cy1 : 2, cx0 + (dx - cx0) % 2 : cx1 : 2]
            level = float(np.mean(center))
            if level <= 0:
                raise InvalidInputError("平场的信号为 0：是否曝光不足或与偏置相同？")
            out[dy::2, dx::2] = phase / level
    return np.clip(out, *_FLAT_RANGE).astype(np.float32)


def dark_hot_pixels(dark: Float32Array, *, k_sigma: float = 8.0) -> npt.NDArray[np.int32]:
    """主暗场中的热像素：每个 2×2 相位内，高于中值 ``k_sigma`` 倍稳健 σ 的像素。

    Returns:
        ``(K, 2)`` int32 ``(y, x)``。
    """
    coords = []
    for dy in (0, 1):
        for dx in (0, 1):
            phase = dark[dy::2, dx::2]
            sample = phase[:: max(1, phase.shape[0] // 512), :: max(1, phase.shape[1] // 512)]
            med = float(np.median(sample))
            sigma = 1.4826 * float(np.median(np.abs(sample - med)))
            ys, xs = np.nonzero(phase > med + k_sigma * max(sigma, 1.0))
            coords.append(np.stack([ys * 2 + dy, xs * 2 + dx], axis=1))
    out = np.concatenate(coords).astype(np.int32) if coords else np.zeros((0, 2), np.int32)
    return out[np.lexsort((out[:, 1], out[:, 0]))]


def apply_calibration(
    cfa: npt.NDArray[np.uint16], frames: CalibrationFrames, black: Float32Array
) -> bool:
    """原地校准 CFA。

    Args:
        cfa: ``(H, W)`` uint16，传感器方向有效区（可以是 LibRaw 缓冲区的视图）。
        frames: 主校准帧；尺寸与 ``cfa`` 不一致时不做任何事。
        black: ``(H, W)`` 或可广播的逐像素黑电平（ADU）。

    Returns:
        是否进行了校准。
    """
    if not frames.has_cfa or tuple(cfa.shape) != frames.sensor_shape:
        return False
    dark = _load(frames.dark)
    bias = _load(frames.bias)
    flat = _load(frames.flat)
    black_full = np.broadcast_to(np.asarray(black, dtype=np.float32), cfa.shape)
    height = cfa.shape[0]
    for y0 in range(0, height, _STRIP_ROWS):
        y1 = min(height, y0 + _STRIP_ROWS)
        raw = cfa[y0:y1].astype(np.float32)
        offset = dark if dark is not None else bias
        level = black_full[y0:y1]
        floor = level if offset is None else np.asarray(offset[y0:y1], dtype=np.float32)
        signal = raw - floor
        if flat is not None:
            signal /= np.asarray(flat[y0:y1], dtype=np.float32)
        cfa[y0:y1] = np.clip(signal + level, 0.0, 65535.0).astype(np.uint16)
    return True


def apply_vignetting(rgb: npt.NDArray[np.uint16], gain_file: str) -> npt.NDArray[np.uint16]:
    """乘以镜头暗角校正增益（增益图按画面尺寸双线性放大，按行条带处理）。

    Args:
        rgb: ``(H, W, 3)`` uint16 线性，显示方向。

    Returns:
        同形状 uint16（超过满量程的裁剪）。
    """
    gain = np.load(Path(gain_file)).astype(np.float32)
    height, width = rgb.shape[:2]
    full = np.asarray(cv2.resize(gain, (width, height), interpolation=cv2.INTER_LINEAR), np.float32)
    out = np.empty_like(rgb)
    for y0 in range(0, height, _STRIP_ROWS):
        y1 = min(height, y0 + _STRIP_ROWS)
        scaled = rgb[y0:y1].astype(np.float32) * full[y0:y1, :, None]
        out[y0:y1] = np.clip(scaled + 0.5, 0.0, 65535.0).astype(np.uint16)
    return out


def _load(file: str | None) -> npt.NDArray[np.float32] | None:
    if file is None:
        return None
    data: npt.NDArray[np.float32] = np.load(Path(file), mmap_mode="r")
    return data
