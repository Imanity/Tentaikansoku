"""地景平移微对齐（algorithms.md §8.2）：抵消三脚架微动、快门震动造成的整体平移。

固定机位的地景本应逐像素不动；三脚架被碰到、风吹或快门震动时，整幅画面会平移零点几到几个像素，
不对齐直接合并会让地景发虚。用带通后的亮度做互相关，得到亚像素平移量。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import InvalidInputError

Float32Array = npt.NDArray[np.float32]

_MIN_SIZE = 32


@dataclass(frozen=True)
class Translation:
    dx: float
    """帧相对参考帧的平移（像素，向右为正）。

    帧中 ``(x + dx, y + dy)`` 处是参考帧 ``(x, y)`` 的景物。"""
    dy: float
    response: float
    """最佳平移处的归一化相关系数（0–1）；过低说明地景纹理不足或变化太大，平移不可信。"""

    @property
    def magnitude(self) -> float:
        return math.hypot(self.dx, self.dy)


def highpass(luminance: Float32Array, sigma: float = 4.0) -> Float32Array:
    """带通：去掉缓慢变化的亮度（天光、暗角）与单像素噪声，只留纹理与边缘，并按 MAD 归一化。"""
    if luminance.ndim != 2:
        raise InvalidInputError("亮度图应为 (H, W)")
    lum = np.asarray(luminance, dtype=np.float32)
    fine = np.asarray(cv2.GaussianBlur(lum, (0, 0), 1.0), dtype=np.float32)
    hp = fine - np.asarray(cv2.GaussianBlur(lum, (0, 0), sigma), dtype=np.float32)
    scale = float(np.median(np.abs(hp))) * 1.4826
    out: Float32Array = (hp / np.float32(max(scale, 1e-9))).astype(np.float32)
    return out


def _parabolic(c_minus: float, c0: float, c_plus: float) -> float:
    """三点抛物线拟合的峰值偏移（-0.5–0.5）。"""
    denom = c_minus - 2.0 * c0 + c_plus
    if denom >= 0:
        return 0.0
    return float(np.clip(0.5 * (c_minus - c_plus) / denom, -0.5, 0.5))


def estimate_translation(reference: Float32Array, frame: Float32Array) -> Translation:
    """互相关估计 ``frame`` 相对 ``reference`` 的平移（两者为同尺寸的带通图，见 :func:`highpass`）。

    带通后的互相关峰较平滑（宽约几个像素），三点抛物线拟合可达约 0.05 像素精度；
    相位相关把频谱白化，峰接近单像素，亚像素估计反而不准。

    Returns:
        :class:`Translation`；``response`` 为最佳平移处的归一化相关系数。
        尺寸太小时返回零平移、强度 0。
    """
    if reference.shape != frame.shape or reference.ndim != 2:
        raise InvalidInputError("参考图与帧应为同尺寸的 (H, W)")
    h, w = reference.shape
    if h < _MIN_SIZE or w < _MIN_SIZE:
        return Translation(0.0, 0.0, 0.0)
    window = cv2.createHanningWindow((w, h), cv2.CV_64F)
    # 截断亮点（灯光、星点残留），避免少数极值主导相关
    ref = np.clip(reference, -5.0, 5.0).astype(np.float64) * window
    cur = np.clip(frame, -5.0, 5.0).astype(np.float64) * window
    ref -= ref.mean()
    cur -= cur.mean()
    corr = np.fft.irfft2(np.fft.rfft2(cur) * np.conj(np.fft.rfft2(ref)), s=(h, w))
    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)
    sub_x = _parabolic(corr[py, (px - 1) % w], corr[py, px], corr[py, (px + 1) % w])
    sub_y = _parabolic(corr[(py - 1) % h, px], corr[py, px], corr[(py + 1) % h, px])
    dx = (px if px <= w // 2 else px - w) + sub_x
    dy = (py if py <= h // 2 else py - h) + sub_y
    norm = float(np.sqrt(np.sum(ref * ref) * np.sum(cur * cur)))
    response = float(corr[py, px] / norm) if norm > 0 else 0.0
    return Translation(float(dx), float(dy), max(0.0, response))


def shift_image(image: npt.NDArray[np.uint16], dx: float, dy: float) -> npt.NDArray[np.uint16]:
    """把帧平移 ``(-dx, -dy)`` 对齐到参考帧（双线性）。移入画面的边缘没有数据，置 0（无效样本）。

    Args:
        image: ``(H, W)`` 或 ``(H, W, C)`` uint16，0 表示无效。
        dx: 帧相对参考帧的平移，见 :class:`Translation`。
        dy: 同上。
    """
    h, w = image.shape[:2]
    matrix = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float64)
    out = np.asarray(
        cv2.warpAffine(
            image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ),
        dtype=np.uint16,
    )
    # 输出 (x, y) 取自输入 (x + dx, y + dy)：超出输入范围的行列没有数据
    if dx > 0:
        out[:, max(0, w - math.ceil(dx)) :] = 0
    elif dx < 0:
        out[:, : min(w, math.ceil(-dx))] = 0
    if dy > 0:
        out[max(0, h - math.ceil(dy)) :] = 0
    elif dy < 0:
        out[: min(h, math.ceil(-dy))] = 0
    return out
