"""analyze：星点检测、逐帧质量指标、异常标记与基准帧推荐（algorithms.md §3）。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import ClassVar

import numpy as np
from pydantic import BaseModel, Field

from tentaikansoku.core.io import load_luminance
from tentaikansoku.core.quality import (
    FrameMetrics,
    assess_frames,
    frame_metrics,
    recommend_reference,
)
from tentaikansoku.core.stars.detect import detect_stars, to_full_resolution
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import FrameAnalysis, FrameIndex, FrameInfo, FrameQuality
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input

_MAX_SAVED_FWHM = 20.0  # 全分辨率像素；更大的源（地景亮斑等）不存入星表
_MAX_SAVED_ECC = 0.9


class AnalyzeParams(BaseModel):
    threshold_sigma: float = Field(
        5.0,
        ge=2.0,
        le=30.0,
        title="检测阈值（σ）",
        description="星点检测阈值，为背景噪声标准差的倍数。调低可检出更暗的星，但误检增多。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "slider", "step": 0.5}},
    )
    min_area: int = Field(
        5, ge=1, le=100, title="最小面积", description="星点至少包含的像素数（在合并后的图上）。"
    )
    binning: int = Field(
        2,
        ge=1,
        le=4,
        title="合并倍数",
        description="分析前做 N×N 像素合并。RAW 直接在 CFA 数据上合并，2 兼顾速度与精度；"
        "1 为全分辨率（更慢）。",
    )
    max_stars: int = Field(
        2000,
        ge=100,
        le=20000,
        title="星表上限",
        description="每帧保存的最亮星点数量上限（用于叠加显示与后续对齐）。",
    )


def _analyze_one(
    frame: FrameInfo,
    *,
    out_dir: str,
    threshold_sigma: float,
    min_area: int,
    binning: int,
    max_stars: int,
) -> tuple[FrameMetrics, str]:
    """计算进程中执行：合并亮度 → 星点检测 → 指标；星表写入 ``stars/<id>.npy``。"""
    lum = load_luminance(Path(frame.source), binning=binning)
    detection = detect_stars(lum, threshold_sigma=threshold_sigma, min_area=min_area)
    metrics = frame_metrics(detection, pixel_scale=binning)
    stars = to_full_resolution(detection.stars, binning)
    plausible = stars[(stars["fwhm"] < _MAX_SAVED_FWHM) & (stars["ecc"] < _MAX_SAVED_ECC)]
    rel = f"stars/{frame.id}.npy"
    (Path(out_dir) / "stars").mkdir(exist_ok=True)
    np.save(Path(out_dir) / rel, plausible[:max_stars])
    workers.log(
        "debug",
        "星点检测完成",
        frame_id=frame.id,
        stars=metrics.star_count,
        fwhm=None if metrics.fwhm is None else round(metrics.fwhm, 2),
    )
    return metrics, rel


def _timestamp(frame: FrameInfo) -> float | None:
    meta = frame.metadata
    raw = meta.captured_utc or meta.captured_local
    if raw is None:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class AnalyzeOperator(Operator[AnalyzeParams]):
    id: ClassVar[str] = "analyze"
    version: ClassVar[int] = 1
    title: ClassVar[str] = "质量分析"
    description: ClassVar[str] = (
        "逐帧检测星点并计算质量指标（星数、FWHM、离心率、背景），标记可疑帧"
        "（云、模糊、拖线、背景过亮），并推荐基准帧。"
    )
    params_model = AnalyzeParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {"frames": FrameIndex}
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"analysis": FrameAnalysis}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: AnalyzeParams
    ) -> Mapping[str, Artifact]:
        index = get_input(inputs, "frames", FrameIndex)
        frames = index.frames
        ctx.log.info("开始质量分析", frames=len(frames), threshold_sigma=params.threshold_sigma)
        results = ctx.map(
            _analyze_one,
            frames,
            label="星点检测",
            out_dir=str(ctx.workdir),
            threshold_sigma=params.threshold_sigma,
            min_area=params.min_area,
            binning=params.binning,
            max_stars=params.max_stars,
        )
        metrics = [m for m, _ in results]
        assessments = assess_frames(metrics)
        ref = recommend_reference(assessments, [_timestamp(f) for f in frames])

        qualities: list[FrameQuality] = []
        for frame, (m, stars_rel), a in zip(frames, results, assessments, strict=True):
            qualities.append(
                FrameQuality(
                    id=frame.id,
                    star_count=m.star_count,
                    fwhm=m.fwhm,
                    eccentricity=m.eccentricity,
                    background=m.background,
                    noise=m.noise,
                    score=a.score,
                    flags=list(a.flags),
                    stars=stars_rel,
                )
            )
            ctx.metric("star_count", m.star_count, frame_id=frame.id)
            if m.fwhm is not None:
                ctx.metric("fwhm", m.fwhm, frame_id=frame.id)
            ctx.metric("background", m.background, frame_id=frame.id)
            if a.flags:
                ctx.log.warning(
                    "可疑帧", frame_id=frame.id, file=Path(frame.source).name, flags=list(a.flags)
                )

        flagged = sum(1 for q in qualities if q.flags)
        reference = frames[ref].id if ref is not None else None
        ctx.metric("flagged_count", flagged)
        ctx.log.info(
            "质量分析完成",
            frames=len(frames),
            flagged=flagged,
            reference=None if ref is None else Path(frames[ref].source).name,
        )
        return {"analysis": FrameAnalysis(frames=qualities, recommended_reference=reference)}
