"""星点检测（sep，SExtractor 算法，ADR-0005）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import sep

from tentaikansoku.core.errors import InvalidInputError

_GAUSS_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))  # σ → FWHM
_OBJ_TRUNC = 2  # sep：目标被图像边缘截断
_OBJ_SINGU = 8  # sep：矩计算奇异
_PIXSTACK = 3_000_000
_MAX_RETRIES = 3

STAR_DTYPE = np.dtype(
    [
        ("x", np.float32),
        ("y", np.float32),
        ("flux", np.float32),
        ("peak", np.float32),
        ("fwhm", np.float32),
        ("ecc", np.float32),
        ("theta", np.float32),
    ]
)
"""星表结构：坐标为像素中心整数坐标系；``fwhm`` 为像素；``ecc`` 为离心率 [0, 1)；
``peak`` 为去背景后的峰值；``theta`` 为长轴方向（弧度，x 轴起逆时针）。"""


@dataclass(frozen=True)
class StarDetection:
    """一帧的检测结果。"""

    stars: npt.NDArray[np.void]
    """:data:`STAR_DTYPE` 结构化数组，按 ``flux`` 降序。"""
    background: float
    """全局背景电平（与输入同单位）。"""
    noise: float
    """全局背景噪声 σ（与输入同单位）。"""


def detect_stars(
    image: npt.NDArray[np.float32],
    *,
    threshold_sigma: float = 5.0,
    min_area: int = 5,
    background_cell: int = 64,
) -> StarDetection:
    """检测星点。

    流程：sep 网格背景估计 → 背景相减 → 以 ``threshold_sigma × σ`` 为阈值提取源 →
    二阶矩得到 FWHM（按高斯近似）与离心率。

    Args:
        image: ``(H, W)`` float32 线性亮度。
        threshold_sigma: 检测阈值（背景 σ 的倍数）。
        min_area: 最少像素数。
        background_cell: 背景网格边长（像素）。

    Returns:
        :class:`StarDetection`。
    """
    if image.ndim != 2:
        raise InvalidInputError(f"detect_stars 需要 (H, W) 图像，得到形状 {image.shape}")
    data = np.ascontiguousarray(image, dtype=np.float32)
    bkg = sep.Background(data, bw=background_cell, bh=background_cell, fw=3, fh=3)
    subtracted = data - bkg.back()
    noise = float(bkg.globalrms)
    objects = _extract(subtracted, threshold_sigma, noise, min_area)

    flags = objects["flag"]
    a = objects["a"].astype(np.float64)
    b = objects["b"].astype(np.float64)
    keep = ((flags & (_OBJ_TRUNC | _OBJ_SINGU)) == 0) & (a > 0) & (b > 0) & np.isfinite(a)
    objects, a, b = objects[keep], a[keep], b[keep]

    fwhm = _GAUSS_FWHM * np.sqrt((a * a + b * b) / 2.0)
    x, y = _refine_positions(subtracted, objects["x"], objects["y"], fwhm)

    stars = np.zeros(len(objects), dtype=STAR_DTYPE)
    stars["x"] = x
    stars["y"] = y
    stars["flux"] = objects["flux"]
    stars["peak"] = objects["peak"]
    stars["fwhm"] = fwhm
    stars["ecc"] = np.sqrt(np.clip(1.0 - (b / a) ** 2, 0.0, 1.0))
    stars["theta"] = objects["theta"]
    order = np.argsort(-stars["flux"], kind="stable")
    return StarDetection(stars=stars[order], background=float(bkg.globalback), noise=noise)


def _refine_positions(
    data: npt.NDArray[np.float32],
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    fwhm: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """窗口化质心（SExtractor XWIN / YWIN）：比等照度重心更不受阈值截断与噪声影响。

    精修失败或偏移过大（> 2 px，多为相邻源干扰）时保留原坐标。
    """
    if x.size == 0:
        return x, y
    sig = np.clip(fwhm / _GAUSS_FWHM, 0.5, 10.0)
    xw, yw, flag = sep.winpos(data, x, y, sig)
    shift = np.hypot(xw - x, yw - y)
    ok = (flag == 0) & np.isfinite(xw) & np.isfinite(yw) & (shift < 2.0)
    return np.where(ok, xw, x), np.where(ok, yw, y)


def _extract(
    data: npt.NDArray[np.float32], threshold: float, noise: float, min_area: int
) -> npt.NDArray[np.void]:
    """sep.extract，遇到内部缓冲区不足时扩大缓冲区重试。"""
    pixstack = _PIXSTACK
    for _ in range(_MAX_RETRIES):
        sep.set_extract_pixstack(pixstack)
        try:
            result: npt.NDArray[np.void] = sep.extract(
                data, threshold, err=noise, minarea=min_area, deblend_cont=0.005
            )
            return result
        except Exception as exc:
            if "pixel buffer full" not in str(exc):
                raise
            pixstack *= 4
    raise InvalidInputError("星点检测缓冲区不足：检测到的源过多，请提高阈值")


def to_full_resolution(stars: npt.NDArray[np.void], binning: int) -> npt.NDArray[np.void]:
    """把合并图（``binning × binning``）上的星表换算到全分辨率坐标与尺度。"""
    out = stars.copy()
    offset = (binning - 1) / 2.0
    out["x"] = stars["x"] * binning + offset
    out["y"] = stars["y"] * binning + offset
    out["fwhm"] = stars["fwhm"] * binning
    return out
