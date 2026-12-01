"""缩星（algorithms.md §9.2）：只缩小小尺度的亮结构（星点），保护银河、星云等大结构。

1. **星点蒙版**：在工作域（线性或 asinh 拉伸）的亮度上做形态学白顶帽（原图 − 开运算），
   开运算的结构元直径为 ``max_size``：比它小的亮结构（星点）留在顶帧里，银河等大结构被开运算
   保留、不进入顶帧。顶帧按噪声 σ 取阈值，略微膨胀后羽化成软蒙版；
2. **收缩**：灰度腐蚀（3 × 3 最小值滤波，``iterations`` 次）让星点每次缩小约 1 像素半径；
   腐蚀结果不低于开运算得到的背景面（否则星点处会被拉到噪声最小值，留下黑洞），
   在蒙版内按 ``strength`` 与原图混合。

最小值滤波与单调的拉伸可交换，两种工作域的区别在于星点蒙版（拉伸后暗星也能检出）
和混合（拉伸域中按“看起来”的亮度混合）。
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.errors import InvalidInputError

Float32Array = npt.NDArray[np.float32]
StarDomain = Literal["asinh", "linear"]

_ERODE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def halo(max_size: int, iterations: int, feather: float) -> int:
    """按条带处理时，每侧需要多读的行数（开运算、腐蚀、羽化的影响范围）。"""
    return int(max_size + iterations + 3 * feather + 4)


def _forward(image: Float32Array, domain: StarDomain, beta: float) -> Float32Array:
    if domain == "linear":
        return image
    return np.arcsinh(image / np.float32(beta)).astype(np.float32)


def _inverse(data: Float32Array, domain: StarDomain, beta: float) -> Float32Array:
    if domain == "linear":
        return data
    return (np.sinh(data) * np.float32(beta)).astype(np.float32)


def star_mask(
    lum: Float32Array,
    *,
    max_size: int,
    k_sigma: float = 3.0,
    sigma: float | None = None,
    grow: int = 1,
    feather: float = 1.0,
) -> Float32Array:
    """星点软蒙版。

    Args:
        lum: ``(h, w)`` float32 工作域亮度。
        max_size: 视为星点的最大直径（像素）。更大的亮结构受保护。
        k_sigma: 顶帧超过噪声 σ 的多少倍算星点。
        sigma: 顶帧的阈值（见 :func:`tophat_threshold`）；按条带处理时应由整幅图估计后传入，
            避免各条带阈值不同。
        grow: 二值蒙版膨胀的像素数（覆盖星点暗弱的外围）。
        feather: 羽化的高斯 σ（像素）。

    Returns:
        ``(h, w)`` float32，0–1。
    """
    if lum.ndim != 2:
        raise InvalidInputError("亮度应为 (h, w)")
    tophat = tophat_of(lum, max_size)
    threshold = tophat_threshold(tophat, k_sigma) if sigma is None else sigma
    stars = (tophat > threshold).astype(np.uint8)
    if grow > 0:
        element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)
        stars = np.asarray(cv2.dilate(stars, element), dtype=np.uint8)
    soft = stars.astype(np.float32)
    if feather > 0:
        soft = np.asarray(cv2.GaussianBlur(soft, (0, 0), feather), dtype=np.float32)
        soft = np.clip(soft * 1.5, 0.0, 1.0)  # 羽化后中心仍为 1
    return soft


def tophat_threshold(tophat: Float32Array, k_sigma: float) -> float:
    """星点阈值：顶帧的中值 + k × 稳健 σ。顶帧大部分是噪声（非负、近似对称地分布在中值附近），
    星点是长尾；星点密集的银河中，中值略升高，阈值随之升高，不会把整片区域当成星点。"""
    values = tophat[np.isfinite(tophat)].ravel()
    if values.size == 0:
        return float("inf")
    sample = values[:: max(1, values.size // 500_000)]
    med = float(np.median(sample))
    sigma = 1.4826 * float(np.median(np.abs(sample - med)))
    return med + k_sigma * max(sigma, 1e-9)


def tophat_of(lum: Float32Array, max_size: int) -> Float32Array:
    """白顶帧：亮度减去开运算（结构元直径 ``max_size``）。先轻微平滑，减少单像素噪声。"""
    size = max(3, int(max_size) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    smooth = np.asarray(cv2.GaussianBlur(lum, (0, 0), 0.8), dtype=np.float32)
    opened = np.asarray(cv2.morphologyEx(smooth, cv2.MORPH_OPEN, kernel), dtype=np.float32)
    result: Float32Array = smooth - opened
    return result


def reduce_stars(
    image: Float32Array,
    *,
    strength: float,
    iterations: int = 1,
    max_size: int = 15,
    domain: StarDomain = "asinh",
    beta: float = 0.01,
    k_sigma: float = 3.0,
    sigma: float | None = None,
    feather: float = 1.0,
) -> tuple[Float32Array, Float32Array]:
    """缩小星点。

    Args:
        image: ``(h, w, 3)`` float32 线性。
        strength: 0–1，与腐蚀结果混合的比例。
        iterations: 腐蚀次数（每次约缩小 1 像素半径）。
        max_size: 视为星点的最大直径（像素）。
        domain: 工作域：``asinh``（先做可逆的 asinh 拉伸）或 ``linear``。
        beta: asinh 拉伸的软化系数（约为天空背景电平），越小拉伸越强。
        k_sigma: 星点检测阈值。
        sigma: 工作域顶帧的噪声 σ（见 :func:`star_mask`）。
        feather: 星点蒙版的羽化。

    Returns:
        ``(result, mask)``：``(h, w, 3)`` float32 线性结果与 ``(h, w)`` 星点蒙版。
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise InvalidInputError("图像应为 (h, w, 3)")
    work = _forward(image, domain, beta)
    lum = work.mean(axis=2)
    mask = star_mask(lum, max_size=max_size, k_sigma=k_sigma, sigma=sigma, feather=feather)
    eroded = work
    for _ in range(max(1, iterations)):
        eroded = np.asarray(cv2.erode(eroded, _ERODE), dtype=np.float32)
    # 腐蚀会把星点拉到邻域噪声的最小值，低于背景，留下黑洞：不低于开运算（去掉星点后的背景面）
    size = max(3, int(max_size) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    floor = np.asarray(
        cv2.morphologyEx(cv2.GaussianBlur(work, (0, 0), 0.8), cv2.MORPH_OPEN, kernel),
        dtype=np.float32,
    )
    eroded = np.maximum(eroded, floor)
    blended = work + np.float32(np.clip(strength, 0.0, 1.0)) * mask[..., None] * (eroded - work)
    return _inverse(blended.astype(np.float32), domain, beta), mask
