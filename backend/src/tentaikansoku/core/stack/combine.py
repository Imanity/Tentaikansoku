"""逐像素合并多帧（algorithms.md §8.1）。

输入为 ``(N, h, w, C)`` float32，NaN 表示该帧该像素无效（超出画面等）。
中值通过沿帧轴排序（NaN 排在末尾）后按有效个数取位实现，比 ``np.nanmedian`` 快得多。
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

Float32Array = npt.NDArray[np.float32]
StackMethod = Literal["auto", "mean", "median", "kappa_sigma", "winsorized_sigma"]
Weighting = Literal["none", "noise", "noise_fwhm"]

_WINSOR_LIMIT = 1.5
_WINSOR_CORRECTION = 1.134  # 1.5σ 处截尾后标准差的偏小校正
_MIN_SIGMA = 1e-7
_WEIGHT_RANGE = (0.25, 4.0)  # 相对中位数的权重上下限：单帧不会主导结果，也不会被完全忽略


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


def quality_weights(
    noise: Sequence[float], fwhm: Sequence[float | None], mode: Weighting
) -> npt.NDArray[np.float64] | None:
    """按帧质量计算合并权重（平均为 1）。

    - ``noise``：背景噪声方差的倒数（云、薄雾、天光变亮的帧噪声大，权重低）；
    - ``noise_fwhm``：再乘以 ``(FWHM 中位数 / 该帧 FWHM)²``（星点更锐利的帧权重高）。

    权重限制在中位数的 0.25–4 倍之间。``none`` 返回 ``None``。
    """
    if mode == "none" or not noise:
        return None
    sigma = np.maximum(np.asarray(noise, dtype=np.float64), 1e-9)
    w = 1.0 / sigma**2
    if mode == "noise_fwhm":
        known = [f for f in fwhm if f]
        if known:
            ref = float(np.median(known))
            sharp = np.array([(ref / f) ** 2 if f else 1.0 for f in fwhm], dtype=np.float64)
            w = w * sharp
    w = np.clip(w / np.median(w), *_WEIGHT_RANGE)
    out: npt.NDArray[np.float64] = w / w.mean()
    return out


def _median(data: Any, xp: Any) -> Any:
    """沿轴 0 的中值，忽略 NaN；全为 NaN 时结果为 NaN。"""
    ordered = xp.sort(data, axis=0)
    n = xp.sum(~xp.isnan(data), axis=0)
    lo = xp.clip((n - 1) // 2, 0, None)[None]
    hi = xp.clip(n // 2, 0, None)[None]
    med = 0.5 * (xp.take_along_axis(ordered, lo, 0)[0] + xp.take_along_axis(ordered, hi, 0)[0])
    return xp.where(n > 0, med, xp.nan).astype(xp.float32)


def _sigma_clip(data: Any, kappa: float, iterations: int, winsorized: bool, xp: Any) -> Any:
    work = data.copy()
    for _ in range(iterations):
        med = _median(work, xp)
        if winsorized:
            sigma = xp.nanstd(work, axis=0)
            for _ in range(3):  # 截尾估计 σ：极端值拉回到 med ± 1.5σ 再求标准差
                lo, hi = med - _WINSOR_LIMIT * sigma, med + _WINSOR_LIMIT * sigma
                sigma = _WINSOR_CORRECTION * xp.nanstd(xp.clip(work, lo, hi), axis=0)
        else:
            sigma = xp.nanstd(work, axis=0)
        sigma = xp.maximum(sigma, _MIN_SIGMA)
        reject = xp.abs(work - med) > kappa * sigma
        if not reject.any():
            break
        work[reject] = xp.nan
    return work


def _combine_backend(
    data: Any,
    method: StackMethod = "auto",
    *,
    kappa: float = 2.5,
    iterations: int = 3,
    weights: npt.ArrayLike | None = None,
    xp: Any,
) -> tuple[Any, Any]:
    """合并多帧。

    Args:
        data: ``(N, h, w, C)`` float32，NaN 为无效样本。
        method: 合并方法（``auto`` 按帧数选择，见 :func:`resolve_method`）。
        kappa: σ 裁剪的阈值倍数。
        iterations: σ 裁剪的最大轮数。
        weights: 可选的逐帧权重 ``(N,)``：σ 裁剪后按权重平均（中值不加权；裁剪本身不加权）。

    Returns:
        ``(result, count)``：``result`` 为 ``(h, w, C)`` float32（无有效样本处为 0）；
        ``count`` 为 ``(h, w)`` uint16，参与合并的帧数（各通道取最小）。
    """
    resolved = resolve_method(method, data.shape[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # 全 NaN 的像素
        if resolved == "median":
            used = data
            result = _median(data, xp)
        else:
            if resolved == "kappa_sigma":
                used = _sigma_clip(data, kappa, iterations, winsorized=False, xp=xp)
            elif resolved == "winsorized_sigma":
                used = _sigma_clip(data, kappa, iterations, winsorized=True, xp=xp)
            else:
                used = data
            if weights is None:
                result = xp.nanmean(used, axis=0).astype(xp.float32)
            else:
                w = xp.asarray(weights, dtype=xp.float32).reshape(-1, *([1] * (used.ndim - 1)))
                valid = ~xp.isnan(used)
                total = xp.sum(xp.where(valid, w, 0.0), axis=0)
                summed = xp.sum(xp.where(valid, used * w, 0.0), axis=0)
                result = xp.where(total > 0, summed / xp.maximum(total, 1e-12), xp.nan)
                result = result.astype(xp.float32)
    count = xp.sum(~xp.isnan(used), axis=0).min(axis=-1).astype(xp.uint16)
    return xp.nan_to_num(result, nan=0.0).astype(xp.float32, copy=False), count


def combine(
    data: Float32Array,
    method: StackMethod = "auto",
    *,
    kappa: float = 2.5,
    iterations: int = 3,
    weights: npt.ArrayLike | None = None,
) -> tuple[Float32Array, npt.NDArray[np.uint16]]:
    """CPU 合并 ``(N, h, w, C) float32`` 帧；NaN 无效，返回线性 RGB 与 uint16 覆盖数。

    method 按帧数自动选择；kappa 为裁剪阈值，iterations 为最多轮数。
    weights 为可选的逐帧权重（仅用于裁剪后的平均，中值不加权）。
    """
    result, count = _combine_backend(
        data, method, kappa=kappa, iterations=iterations, weights=weights, xp=np
    )
    return np.asarray(result, dtype=np.float32), np.asarray(count, dtype=np.uint16)
