"""显示用拉伸：把线性数据映射为可显示的 8-bit 图像（不改变原始数据）。"""

from __future__ import annotations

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
    """类 STF 自动拉伸，仅用于显示。

    以亮度的中值与 MAD 估计背景：阴影裁剪点 ``c0 = median + shadows_clip·σ``，
    再选择中间调参数使背景映射到 ``target_background``。

    Args:
        image: ``(H, W)`` 或 ``(H, W, 3)`` float32 线性数据，通常在 [0, 1]。
        target_background: 背景映射到的目标亮度（0–1）。
        shadows_clip: 阴影裁剪点相对中值的 σ 倍数（负数）。

    Returns:
        与输入同形状的 uint8 数组。
    """
    if image.ndim not in (2, 3):
        raise InvalidInputError(f"auto_stretch 需要 2 维或 3 维图像，得到 {image.ndim} 维")

    lum = image if image.ndim == 2 else image.mean(axis=2)
    step = max(1, int(np.sqrt(lum.size / _MAX_SAMPLES)))
    sample = lum[::step, ::step]
    median = float(np.median(sample))
    sigma = float(np.median(np.abs(sample - median))) * _MAD_TO_SIGMA

    c0 = float(np.clip(median + shadows_clip * sigma, 0.0, 1.0))
    if median - c0 <= 0.0:
        c0 = 0.0
    scale = 1.0 - c0 if c0 < 1.0 else 1.0
    x0 = (median - c0) / scale
    m = 0.5 if x0 <= 0.0 or x0 >= 1.0 else _mtf_scalar(target_background, x0)

    norm = np.clip((image - c0) / scale, 0.0, 1.0).astype(np.float32, copy=False)
    stretched = mtf(m, norm)
    return (stretched * 255.0 + 0.5).astype(np.uint8)
