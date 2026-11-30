"""显示用拉伸：把线性数据映射为可显示的 8-bit 图像（不改变原始数据）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import InvalidInputError

_MAD_TO_SIGMA = 1.4826
_MAX_SAMPLES = 1_000_000


def mtf(m: float, x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """中间调传递函数（Midtones Transfer Function）。

    Args:
        m: 中间调平衡参数，取值 (0, 1)；``m = 0.5`` 为恒等映射。
        x: 归一化到 [0, 1] 的数据。

    Returns:
        与 ``x`` 同形状的 float32 数组，取值 [0, 1]。
    """
    # 对 m∈(0,1)、x∈[0,1]，分母 (2m-1)x - m 恒小于 0，不会除零。
    out = ((m - 1.0) * x) / ((2.0 * m - 1.0) * x - m)
    return out.astype(np.float32, copy=False)


def _mtf_scalar(m: float, x: float) -> float:
    return ((m - 1.0) * x) / ((2.0 * m - 1.0) * x - m)


def auto_stretch(
    image: npt.NDArray[np.float32],
    *,
    target_background: float = 0.25,
    shadows_clip: float = -2.8,
) -> npt.NDArray[np.uint8]:
    """类 STF 自动拉伸，输出 8-bit（见 :func:`auto_stretch_float`）。"""
    stretched = auto_stretch_float(
        image, target_background=target_background, shadows_clip=shadows_clip
    )
    return (stretched * 255.0 + 0.5).astype(np.uint8)


@dataclass(frozen=True)
class StretchParams:
    """显示拉伸参数：``mtf(m, clip((x - c0) / scale, 0, 1))``。"""

    c0: float
    scale: float
    m: float

    def apply(self, image: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """对任意形状的线性数据应用拉伸，结果 [0, 1]。可分块调用以控制内存。"""
        norm = np.clip((image - self.c0) / self.scale, 0.0, 1.0).astype(np.float32, copy=False)
        return mtf(self.m, norm)


def stretch_params(
    image: npt.NDArray[np.float32],
    *,
    target_background: float = 0.25,
    shadows_clip: float = -2.8,
    ignore_zero: bool = False,
) -> StretchParams:
    """由亮度的中值与 MAD 估计背景，计算 STF 类自动拉伸参数。

    阴影裁剪点 ``c0 = median + shadows_clip·σ``，中间调参数使背景映射到 ``target_background``。
    统计只用约 100 万个采样点，可直接传入大图或其缩小版。

    Args:
        image: ``(H, W)`` 或 ``(H, W, 3)`` float32 线性数据，通常在 [0, 1]。
        target_background: 背景映射到的目标亮度（0–1）。
        shadows_clip: 阴影裁剪点相对中值的 σ 倍数（负数）。
        ignore_zero: 统计时忽略恰为 0 的像素（无数据区，如只覆盖地平线以下的地景层）。
    """
    if image.ndim not in (2, 3):
        raise InvalidInputError(f"auto_stretch 需要 2 维或 3 维图像，得到 {image.ndim} 维")
    h, w = image.shape[:2]
    step = max(1, int(np.sqrt(h * w / _MAX_SAMPLES)))
    sample = np.asarray(image[::step, ::step], dtype=np.float32)
    lum = sample if sample.ndim == 2 else sample.mean(axis=2)
    if ignore_zero and (lum > 0).any():
        lum = lum[lum > 0]
    median = float(np.median(lum))
    sigma = float(np.median(np.abs(lum - median))) * _MAD_TO_SIGMA

    c0 = float(np.clip(median + shadows_clip * sigma, 0.0, 1.0))
    if median - c0 <= 0.0:
        c0 = 0.0
    scale = 1.0 - c0 if c0 < 1.0 else 1.0
    x0 = (median - c0) / scale
    m = 0.5 if x0 <= 0.0 or x0 >= 1.0 else _mtf_scalar(target_background, x0)
    return StretchParams(c0=c0, scale=scale, m=m)


def auto_stretch_float(
    image: npt.NDArray[np.float32],
    *,
    target_background: float = 0.25,
    shadows_clip: float = -2.8,
) -> npt.NDArray[np.float32]:
    """类 STF 自动拉伸，仅用于显示（参数见 :func:`stretch_params`）。

    Returns:
        与输入同形状的 float32 数组，取值 [0, 1]。
    """
    params = stretch_params(image, target_background=target_background, shadows_clip=shadows_clip)
    return params.apply(image)
