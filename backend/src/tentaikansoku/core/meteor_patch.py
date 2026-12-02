"""流星贴回的局部天光匹配：带外稳健二阶背景，避免把整条软带的底色贴回。"""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

Float32Array = npt.NDArray[np.float32]


def remove_patch_background(residual: Float32Array, outside: npt.NDArray[np.bool_]) -> Float32Array:
    """扣除流星带外估计的缓变残差背景，保留带内流星的线性亮度。

    Args:
        residual: ``(H, W, 3) float32`` 线性 RGB，原帧减去时间背景；无效像素为 NaN。
        outside: ``(H, W) bool``，流星软带外可用于背景拟合的区域。

    Returns:
        ``(H, W, 3) float32`` 有正有负的净残差。背景样本不足时返回零，避免贴回未知底色。
    """
    valid = outside & np.isfinite(residual).all(axis=2)
    rows, cols = np.nonzero(valid)
    if rows.size < 20:
        return np.zeros_like(residual)
    # 采样上限与图像块长度无关；不把整张原片交给拟合器。
    stride = max(1, int(np.ceil(rows.size / 4096)))
    rows, cols = rows[::stride], cols[::stride]
    h, w = residual.shape[:2]
    xs = np.linspace(-1, 1, w)
    ys = np.linspace(-1, 1, h)
    x, y = xs[cols], ys[rows]
    design = np.column_stack((np.ones_like(x), x, y, x * x, x * y, y * y))
    values = residual[rows, cols].astype(np.float64)
    used = np.ones(len(rows), dtype=bool)
    coeff = np.zeros((6, 3), dtype=np.float64)
    for _ in range(4):
        coeff, _, rank, _ = np.linalg.lstsq(design[used], values[used], rcond=None)
        if rank < 6:
            return np.nan_to_num(residual - np.median(values, axis=0), nan=0).astype(np.float32)
        error = values - design @ coeff
        center = np.median(error[used], axis=0)
        sigma = np.maximum(1.4826 * np.median(np.abs(error[used] - center), axis=0), 1e-7)
        keep = (np.abs(error - center) < 4 * sigma).all(axis=1)
        if keep.sum() < 20 or np.array_equal(keep, used):
            break
        used = keep
    x = xs[None, :]
    y = ys[:, None]
    background = (
        coeff[0]
        + x[..., None] * coeff[1]
        + y[..., None] * coeff[2]
        + (x * x)[..., None] * coeff[3]
        + (x * y)[..., None] * coeff[4]
        + (y * y)[..., None] * coeff[5]
    )
    return np.asarray(
        np.nan_to_num(residual - background.astype(np.float32), nan=0), dtype=np.float32
    )


def positive_line_residual(clean: Float32Array, outside: npt.NDArray[np.bool_]) -> Float32Array:
    """用局部平滑信噪比限制正残差支持区，避免把零均值噪声整带整流成亮底。

    Args:
        clean: ``(H, W, 3) float32`` 扣除空间背景后的线性 RGB 残差。
        outside: ``(H, W) bool``，流星带外的噪声估计区域。

    Returns:
        ``(H, W, 3) float32`` 正信号；在共享亮度支持区内保留原始 RGB 残差。
    """
    lum = clean.mean(axis=2)
    smooth = cv2.GaussianBlur(lum, (0, 0), 1.0)
    samples = smooth[outside]
    if samples.size < 20:
        return np.zeros_like(clean)
    sigma = max(float(1.4826 * np.median(np.abs(samples - np.median(samples)))), 1e-7)
    support = np.clip((smooth / sigma - 1.5) / 2.0, 0, 1)
    support = support * support * (3 - 2 * support)
    return np.asarray(np.maximum(clean, 0) * support[..., None], dtype=np.float32)
