"""逐像素合并多帧（algorithms.md §8.1）。

输入为 ``(N, h, w, C)`` float32，NaN 表示该帧该像素无效（超出画面等）。
中值通过沿帧轴排序（NaN 排在末尾）后按有效个数取位实现，比 ``np.nanmedian`` 快得多。
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import numpy.typing as npt

Float32Array = npt.NDArray[np.float32]
StackMethod = Literal["auto", "mean", "median", "kappa_sigma", "winsorized_sigma"]

_WINSOR_LIMIT = 1.5
_WINSOR_CORRECTION = 1.134  # 1.5σ 处截尾后标准差的偏小校正
_MIN_SIGMA = 1e-7


def resolve_method(method: StackMethod, n_frames: int) -> StackMethod:
    """``auto``：按帧数选择——< 5 平均、< 10 中值、< 15 κσ 裁剪、否则 winsorized σ 裁剪。"""
    if method != "auto":
        return method
    if n_frames < 5:
        return "mean"
    if n_frames < 10:
        return "median"
    if n_frames < 15:
        return "kappa_sigma"
    return "winsorized_sigma"


def _median(data: Float32Array) -> Float32Array:
    """沿轴 0 的中值，忽略 NaN；全为 NaN 时结果为 NaN。"""
    ordered = np.sort(data, axis=0)
    n = np.sum(~np.isnan(data), axis=0)
    lo = np.clip((n - 1) // 2, 0, None)[None]
    hi = np.clip(n // 2, 0, None)[None]
    med = 0.5 * (np.take_along_axis(ordered, lo, 0)[0] + np.take_along_axis(ordered, hi, 0)[0])
    return np.where(n > 0, med, np.nan).astype(np.float32)


def _sigma_clip(
    data: Float32Array, kappa: float, iterations: int, winsorized: bool
) -> Float32Array:
    work = data.copy()
    for _ in range(iterations):
        med = _median(work)
        if winsorized:
            sigma = np.nanstd(work, axis=0)
            for _ in range(3):  # 截尾估计 σ：极端值拉回到 med ± 1.5σ 再求标准差
                lo, hi = med - _WINSOR_LIMIT * sigma, med + _WINSOR_LIMIT * sigma
                sigma = _WINSOR_CORRECTION * np.nanstd(np.clip(work, lo, hi), axis=0)
        else:
            sigma = np.nanstd(work, axis=0)
        sigma = np.maximum(sigma, _MIN_SIGMA)
        reject = np.abs(work - med) > kappa * sigma
        if not reject.any():
            break
        work[reject] = np.nan
    return work


def combine(
    data: Float32Array,
    method: StackMethod = "auto",
    *,
    kappa: float = 2.5,
    iterations: int = 3,
) -> tuple[Float32Array, npt.NDArray[np.uint16]]:
    """合并多帧。

    Args:
        data: ``(N, h, w, C)`` float32，NaN 为无效样本。
        method: 合并方法（``auto`` 按帧数选择，见 :func:`resolve_method`）。
        kappa: σ 裁剪的阈值倍数。
        iterations: σ 裁剪的最大轮数。

    Returns:
        ``(result, count)``：``result`` 为 ``(h, w, C)`` float32（无有效样本处为 0）；
        ``count`` 为 ``(h, w)`` uint16，参与合并的帧数（各通道取最小）。
    """
    resolved = resolve_method(method, data.shape[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # 全 NaN 的像素
        if resolved == "median":
            used = data
            result = _median(data)
        else:
            if resolved == "kappa_sigma":
                used = _sigma_clip(data, kappa, iterations, winsorized=False)
            elif resolved == "winsorized_sigma":
                used = _sigma_clip(data, kappa, iterations, winsorized=True)
            else:
                used = data
            result = np.nanmean(used, axis=0).astype(np.float32)
    count = np.sum(~np.isnan(used), axis=0).min(axis=-1).astype(np.uint16)
    return np.nan_to_num(result, nan=0.0).astype(np.float32, copy=False), count
