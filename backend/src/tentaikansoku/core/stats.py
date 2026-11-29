"""稳健统计工具。"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import InvalidInputError

_MAD_TO_SIGMA = 1.4826


def estimate_noise(image: npt.NDArray[np.float32]) -> float:
    """用相邻像素差的 MAD 估计高斯噪声 σ。

    相邻像素差抵消了大部分低频信号（背景梯度、星云），对稀疏的星点也稳健。
    两个独立同分布噪声之差的 σ 为单个的 √2 倍，故除以 √2。

    Args:
        image: ``(H, W)`` 或 ``(H, W, C)`` 数组；多通道时取通道均值。

    Returns:
        噪声标准差估计值。
    """
    if image.ndim == 3:
        image = image.mean(axis=2)
    if image.ndim != 2 or image.shape[1] < 2:
        raise InvalidInputError("estimate_noise 需要宽度 ≥ 2 的二维图像")
    diff = np.diff(image.astype(np.float64), axis=1)
    mad = float(np.median(np.abs(diff - np.median(diff))))
    return mad * _MAD_TO_SIGMA / float(np.sqrt(2.0))
