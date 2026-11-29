from __future__ import annotations

import numpy as np
import pytest

from tentaikansoku.core.quality import (
    FrameAssessment,
    FrameMetrics,
    assess_frames,
    frame_metrics,
    recommend_reference,
)
from tentaikansoku.core.stars.detect import STAR_DTYPE, StarDetection


def _m(stars: int = 1000, fwhm: float = 3.0, ecc: float = 0.3, bg: float = 0.02) -> FrameMetrics:
    return FrameMetrics(star_count=stars, fwhm=fwhm, eccentricity=ecc, background=bg, noise=0.001)


def _sequence(n: int = 9) -> list[FrameMetrics]:
    rng = np.random.default_rng(0)
    return [
        _m(
            stars=int(1000 + rng.integers(-30, 30)),
            fwhm=3.0 + float(rng.normal(0, 0.05)),
            ecc=0.3 + float(rng.normal(0, 0.01)),
            bg=0.02 + float(rng.normal(0, 0.0005)),
        )
        for _ in range(n)
    ]


def test_normal_sequence_has_no_flags() -> None:
    assert all(not a.flags for a in assess_frames(_sequence()))


def test_flags_bad_frames() -> None:
    seq = _sequence()
    seq[2] = _m(stars=300, bg=0.05)  # 云
    seq[5] = _m(fwhm=6.0)  # 失焦 / 抖动
    seq[7] = _m(ecc=0.8)  # 拖线
    result = assess_frames(seq)
    assert set(result[2].flags) == {"few_stars", "bright_background"}
    assert result[5].flags == ("blurry",)
    assert result[7].flags == ("trailed",)
    good = [a.score for i, a in enumerate(result) if i not in (2, 5, 7)]
    assert max(result[i].score for i in (2, 5, 7)) < min(good)


def test_too_few_frames_never_flagged() -> None:
    assert all(not a.flags for a in assess_frames([_m(), _m(stars=10)]))
    assert assess_frames([]) == []


def test_reference_prefers_middle_of_good_frames() -> None:
    assessments = [FrameAssessment(score=s, flags=()) for s in (1, 1, 1, 1, 1, 1, 1, 1, 1, 1)]
    times = [float(t) for t in range(10)]
    assert recommend_reference(assessments, times) in (4, 5)
    flagged = [
        FrameAssessment(score=5.0 if i == 4 else 0.0, flags=("blurry",) if i == 4 else ())
        for i in range(10)
    ]
    assert recommend_reference(flagged, times) != 4
    assert recommend_reference([], []) is None


def test_reference_without_times_uses_index() -> None:
    assessments = [FrameAssessment(score=0.0, flags=()) for _ in range(5)]
    assert recommend_reference(assessments, [None] * 5) == 2


def test_frame_metrics_filters_implausible_sources() -> None:
    stars = np.zeros(4, dtype=STAR_DTYPE)
    stars["fwhm"] = [1.5, 1.6, 40.0, 1.5]  # 第 3 个是地景亮斑
    stars["ecc"] = [0.2, 0.3, 0.1, 0.95]  # 第 4 个是线状目标
    stars["peak"] = [0.95, 0.1, 0.1, 0.1]  # 第 1 个饱和
    det = StarDetection(stars=stars, background=0.02, noise=0.001)
    m = frame_metrics(det, pixel_scale=2)
    assert m.star_count == 2
    # 只用不饱和的第 2 颗，FWHM × 2
    assert m.fwhm == pytest.approx(3.2)
    assert m.eccentricity == pytest.approx(0.3)
