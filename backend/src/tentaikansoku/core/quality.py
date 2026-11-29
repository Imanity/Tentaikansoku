"""帧质量指标、异常标记与基准帧推荐（algorithms.md §3）。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from tentaikansoku.core.stars.detect import StarDetection

QualityFlag = Literal["few_stars", "blurry", "trailed", "bright_background"]

_MAD_TO_SIGMA = 1.4826
_Z_LIMIT = 3.0
_MIN_FRAMES_FOR_FLAGS = 3
_MAX_STAR_FWHM = 20.0  # 像素（全分辨率）：更大的多为地景亮斑或云
_MAX_STAR_ECC = 0.9  # 更扁的多为地景边缘、飞机 / 卫星轨迹
_SATURATION = 0.9  # 归一化峰值 + 背景超过它视为饱和，不参与 FWHM 统计
_SHAPE_SAMPLE = 300  # 用最亮的若干颗不饱和星统计形状


@dataclass(frozen=True)
class FrameMetrics:
    """单帧质量指标。长度类指标以全分辨率像素计。"""

    star_count: int
    fwhm: float | None
    eccentricity: float | None
    background: float
    noise: float


@dataclass(frozen=True)
class FrameAssessment:
    """序列内的相对评价。"""

    score: float
    """综合得分（稳健 z 分数加权和，越高越好；序列中位数附近约为 0）。"""
    flags: tuple[QualityFlag, ...]


def frame_metrics(detection: StarDetection, *, pixel_scale: float = 1.0) -> FrameMetrics:
    """由检测结果计算单帧指标。

    Args:
        detection: 星点检测结果（坐标与 FWHM 为检测图像的像素）。
        pixel_scale: 检测图像一个像素对应的全分辨率像素数（例如 2×2 合并时为 2）。
    """
    stars = detection.stars
    fwhm = stars["fwhm"] * pixel_scale
    plausible = (fwhm < _MAX_STAR_FWHM) & (stars["ecc"] < _MAX_STAR_ECC)
    unsaturated = plausible & (stars["peak"] + detection.background < _SATURATION)
    shape = np.flatnonzero(unsaturated)[:_SHAPE_SAMPLE]  # stars 已按亮度降序
    return FrameMetrics(
        star_count=int(plausible.sum()),
        fwhm=float(np.median(fwhm[shape])) if shape.size else None,
        eccentricity=float(np.median(stars["ecc"][shape])) if shape.size else None,
        background=detection.background,
        noise=detection.noise,
    )


def _robust_z(values: Sequence[float | None]) -> npt.NDArray[np.float64]:
    """稳健 z 分数：(v - 中位数) / (1.4826·MAD)；缺失值记 0。

    尺度下限取中位数绝对值的 2%，避免序列非常一致时微小差异被放大。
    """
    arr = np.array([np.nan if v is None else v for v in values], dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape)
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median))) * _MAD_TO_SIGMA
    scale = max(mad, abs(median) * 0.02, 1e-12)
    z = (arr - median) / scale
    return np.where(np.isfinite(z), z, 0.0)


def assess_frames(metrics: Sequence[FrameMetrics]) -> list[FrameAssessment]:
    """在序列内对比各帧，给出得分与异常标记。

    得分 = z(星数) − z(FWHM) − 0.5·z(离心率) − 0.5·z(背景)。
    标记（帧数 ≥ 3 时）：

    - ``few_stars``：星数低于中位数的一半（云、雾、镜头结露）；
    - ``blurry``：FWHM 稳健 z > 3 且大于中位数的 1.3 倍（失焦、抖动）；
    - ``trailed``：离心率稳健 z > 3 且 > 0.5（拖线）；
    - ``bright_background``：背景稳健 z > 3 且高于中位数 20%（云反光、晨昏、车灯）。
    """
    n = len(metrics)
    if n == 0:
        return []
    stars = [float(m.star_count) for m in metrics]
    fwhm = [m.fwhm for m in metrics]
    ecc = [m.eccentricity for m in metrics]
    bg = [m.background for m in metrics]
    z_stars, z_fwhm, z_ecc, z_bg = (_robust_z(v) for v in (stars, fwhm, ecc, bg))
    score = z_stars - z_fwhm - 0.5 * z_ecc - 0.5 * z_bg

    med_stars = float(np.median(stars))
    med_fwhm = _median(fwhm)
    med_bg = float(np.median(bg))
    result: list[FrameAssessment] = []
    for i, m in enumerate(metrics):
        flags: list[QualityFlag] = []
        if n >= _MIN_FRAMES_FOR_FLAGS:
            if m.star_count < 0.5 * med_stars:
                flags.append("few_stars")
            if (
                m.fwhm is not None
                and med_fwhm is not None
                and z_fwhm[i] > _Z_LIMIT
                and m.fwhm > 1.3 * med_fwhm
            ):
                flags.append("blurry")
            if m.eccentricity is not None and z_ecc[i] > _Z_LIMIT and m.eccentricity > 0.5:
                flags.append("trailed")
            if z_bg[i] > _Z_LIMIT and m.background > 1.2 * med_bg:
                flags.append("bright_background")
        result.append(FrameAssessment(score=round(float(score[i]), 4), flags=tuple(flags)))
    return result


def _median(values: Sequence[float | None]) -> float | None:
    finite = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.median(finite)) if finite else None


def recommend_reference(
    assessments: Sequence[FrameAssessment], times: Sequence[float | None]
) -> int | None:
    """推荐基准帧：在无异常标记的帧中取得分前 20%，再选拍摄时间最接近序列中点者。

    基准帧居中可使其他帧相对旋转最小、边缘覆盖损失最小。时间缺失时按序号取中点。

    Args:
        assessments: :func:`assess_frames` 的结果。
        times: 每帧拍摄时间（秒，任意零点），可为 ``None``。

    Returns:
        推荐帧的下标；序列为空时返回 ``None``。
    """
    n = len(assessments)
    if n == 0:
        return None
    candidates = [i for i, a in enumerate(assessments) if not a.flags] or list(range(n))
    ranked = sorted((assessments[i].score for i in candidates), reverse=True)
    cutoff = ranked[max(1, math.ceil(len(candidates) * 0.2)) - 1]
    top = [i for i in candidates if assessments[i].score >= cutoff]  # 并列的都算入

    known = [t for t in times if t is not None]
    if len(known) == n:
        middle = float(np.median(np.asarray(known)))
        return min(top, key=lambda i: (abs(float(times[i] or 0.0) - middle), i))
    mid_index = (n - 1) / 2.0
    return min(top, key=lambda i: (abs(i - mid_index), i))
