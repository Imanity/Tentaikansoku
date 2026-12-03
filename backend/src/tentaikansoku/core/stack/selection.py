"""仅在地景区域评价细节、噪声与相对基准的运动，不使用星点质量。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.align.translation import estimate_translation, highpass
from tentaikansoku.core.errors import InvalidInputError


@dataclass(frozen=True)
class GroundQuality:
    sharpness: float
    noise: float
    level: float
    correlation: float
    shift_px: float


def ground_quality(
    image: npt.NDArray[np.float32],
    sky_mask: npt.NDArray[np.float32],
    reference: npt.NDArray[np.float32],
) -> GroundQuality | None:
    """评价代理图的地景，有效地景区域过少时返回 None。

    Args:
        image: (H, W, 3) float32 linear，建议长边不超过 768。
        sky_mask: (H, W) float32，1 为天空，0 为地景。
        reference: 同尺寸的 float32 RGB 基准代理图。

    Returns:
        亮度归一化的去噪声带通能量、相对噪声、地景亮度与平移相关性。
        此评分用于序列内排序，不是绝对清晰度或运动分割。
    """
    if image.ndim != 3 or image.shape != reference.shape or image.shape[:2] != sky_mask.shape:
        raise InvalidInputError("地景评分需要同尺寸 RGB 图像、基准图与天空蒙版")
    # 留 8px 避免高斯核跨过天空 / 地景边界，星点不能提高地景评分。
    region = cv2.erode((sky_mask < 0.01).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    pairs = region[:-1, :-1] & region[1:, :-1] & region[:-1, 1:] & region[1:, 1:]
    if np.count_nonzero(pairs) < 256:
        return None
    lum = np.asarray(image.mean(axis=2), dtype=np.float32)
    level = max(float(np.median(lum[region])), 1e-6)
    # 2×2 对角差抵消一阶亮度坡度；归一化后独立噪声增益为 1。
    hh = (lum[:-1, :-1] - lum[1:, :-1] - lum[:-1, 1:] + lum[1:, 1:]) * 0.5
    samples = hh[pairs]
    sigma = float(np.median(np.abs(samples - np.median(samples)))) * 1.4826
    # 固定核使带通滤波的噪声增益可精确计算，避免把噪声当作细节。
    g1 = cv2.getGaussianKernel(17, 1.0)
    g2 = cv2.getGaussianKernel(17, 2.0)
    kernel = g1 @ g1.T - g2 @ g2.T
    band = cv2.filter2D(lum, cv2.CV_32F, kernel)
    energy = float(np.mean(np.square(band[region]), dtype=np.float64))
    corrected = max(0.0, energy - sigma**2 * float(np.sum(kernel**2)))
    ref_lum = np.asarray(reference.mean(axis=2), dtype=np.float32)
    ref_hp = np.where(region, highpass(ref_lum), 0.0).astype(np.float32)
    cur_hp = np.where(region, highpass(lum), 0.0).astype(np.float32)
    shift = estimate_translation(ref_hp, cur_hp)
    return GroundQuality(
        corrected / level**2, sigma / level, level, shift.response, shift.magnitude
    )
