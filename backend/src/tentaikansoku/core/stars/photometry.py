"""小区域背景面和相关噪声的孔径测光误差传播。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class LocalBackground:
    """ROI线性RGB背景面及其有效环样本；数组均为小型float64。"""

    image: F64
    design: F64
    inverse: F64
    support: npt.NDArray[np.bool_]
    residual: F64
    sigma: float


def local_background(
    patch: F64, dx: F64, dy: F64, annulus: npt.NDArray[np.bool_]
) -> LocalBackground | None:
    """稳健拟合RGB局部背景面，拒绝缺少干净背景支持的ROI。

    Args:
        patch: (h, w, 3) float64线性RGB，小区域。
        dx: (h, w) float64，相对星点中心的横坐标。
        dy: (h, w) float64，相对星点中心的纵坐标。
        annulus: (h, w) bool，独立于星点孔径的背景环。
    """
    scale = max(1, float(np.max(np.abs(dx))), float(np.max(np.abs(dy))))
    design = np.stack((np.ones_like(dx), dx / scale, dy / scale), axis=2)
    support = annulus.copy()
    coefficients = np.zeros((3, 3))
    for _ in range(5):
        if np.sum(support) < max(50, 0.6 * np.sum(annulus)):
            return None
        coefficients = np.linalg.lstsq(design[support], patch[support], rcond=None)[0]
        residual = (patch - design @ coefficients).mean(axis=2)
        center = float(np.median(residual[annulus]))
        sigma = max(1e-7, float(np.median(np.abs(residual[annulus] - center))) * 1.4826)
        new_support = annulus & (np.abs(residual - center) <= 3 * sigma)
        if np.array_equal(new_support, support):
            break
        support = new_support
    if np.sum(support) < max(50, 0.6 * np.sum(annulus)):
        return None
    selected = design[support]
    normal = selected.T @ selected
    if np.linalg.cond(normal) > 100:
        return None
    inverse = np.linalg.inv(normal)
    coefficients = inverse @ selected.T @ patch[support]
    surface = design @ coefficients
    residual = (patch - surface).mean(axis=2)
    sigma = max(
        1e-7, float(np.median(np.abs(residual[annulus] - np.median(residual[annulus])))) * 1.4826
    )
    return LocalBackground(surface, design, inverse, support, residual, sigma)


def aperture_errors(
    weights: F64, background: LocalBackground, growth: float, large_flux: float
) -> tuple[float, float]:
    """传播嵌套孔径和背景面的共同噪声，返回大孔径通量及孔径比的1σ。

    从背景环估计±4像素协方差，在频域投影到非负功率谱。对孔径积分与
    背景面估计使用同一影响核，保留小 / 大孔径相关性。只估计背景噪声；
    没有传感器增益时，不声称包含星点自身全部泊松噪声。

    Args:
        weights: (2, h, w) float64，嵌套孔径分数权重。
        background: 同一ROI的局部背景估计。
        growth: 小 / 大孔径灰度通量比。
        large_flux: 大孔径RGB平均通量。
    """
    height, width = background.residual.shape
    size = 1 << (2 * max(height, width) - 1).bit_length()
    covariance = np.zeros((size, size))
    leverage = np.zeros_like(covariance)
    centered = background.residual - np.median(background.residual[background.support])
    centered = np.clip(centered, -4 * background.sigma, 4 * background.sigma)
    covariance[0, 0] = background.sigma**2
    selected_design = background.design[background.support]
    leverage[0, 0] = float(
        np.mean(np.einsum("nk,nk->n", selected_design @ background.inverse, selected_design))
    )
    # 小背景环不能支持过多协方差滞后，避免去趋势修正接近奇异。
    lag = min(4, max(1, int((np.sqrt(np.sum(background.support) / 6) - 1) / 2)))
    for dy in range(-lag, lag + 1):
        for dx in range(-lag, lag + 1):
            if dy < 0 or (dy == 0 and dx <= 0):
                continue
            y0, y1 = max(0, -dy), min(height, height - dy)
            x0, x1 = max(0, -dx), min(width, width - dx)
            good = (
                background.support[y0:y1, x0:x1]
                & background.support[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            )
            if np.sum(good) < 50:
                continue
            left = centered[y0:y1, x0:x1][good]
            right = centered[y0 + dy : y1 + dy, x0 + dx : x1 + dx][good]
            denominator = max(1e-20, float(np.sqrt(np.mean(left**2) * np.mean(right**2))))
            correlation = float(np.clip(np.mean(left * right) / denominator, -1, 1))
            value = correlation * background.sigma**2
            covariance[dy % size, dx % size] = value
            covariance[-dy % size, -dx % size] = value
            left_design = background.design[y0:y1, x0:x1][good]
            right_design = background.design[y0 + dy : y1 + dy, x0 + dx : x1 + dx][good]
            trend_loss = float(
                np.mean(np.einsum("nk,nk->n", left_design @ background.inverse, right_design))
            )
            leverage[dy % size, dx % size] = trend_loss
            leverage[-dy % size, -dx % size] = trend_loss
    # 同一背景环拟合平面会移除低频噪声；用其帽子矩阵修正短滞后偏差。
    # 对局部平稳噪声，以零频协方差和估计平面系数方差；不是任意放大σ。
    denominator = max(0.25, 1 - float(np.sum(leverage)))
    low_frequency = max(background.sigma**2, float(np.sum(covariance)) / denominator)
    covariance += low_frequency * leverage
    # 有限环样本的协方差可能不是半正定；投影只增加负功率处的噪声底。
    power = np.maximum(np.fft.rfft2(covariance).real, 0)
    totals = np.einsum("nhw,hwk->nk", weights, background.design)
    fitted = np.einsum("hwk,nk->nhw", background.design, totals @ background.inverse)
    kernels = weights - fitted * background.support[None]
    transform = np.fft.rfft2(kernels, s=(size, size))
    half_weights = np.full(size // 2 + 1, 2.0)
    half_weights[[0, -1]] = 1
    weighted_power = power * half_weights[None] / size**2
    flux_variance = float(np.sum(weighted_power * np.abs(transform[1]) ** 2))
    ratio_kernel = (transform[0] - growth * transform[1]) / max(1e-12, large_flux)
    growth_variance = float(np.sum(weighted_power * np.abs(ratio_kernel) ** 2))
    return float(np.sqrt(max(1e-20, flux_variance))), float(np.sqrt(max(1e-20, growth_variance)))
