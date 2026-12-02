"""scenario：场景识别（PRE-09，algorithms.md §4）——固定机位 / 赤道仪跟踪 / 全景，推荐模板。

只读代理图与星表，不依赖天地分离与对齐，导入分析后即可给出建议；结果不参与后续处理。
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from typing import ClassVar

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.align.translation import estimate_translation, highpass
from tentaikansoku.core.scenario import (
    ScenarioEvidence,
    classify_scenario,
    median_or_none,
    star_motion,
)
from tentaikansoku.pipeline.alignment import FrameSelectionInput
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import (
    FrameAnalysis,
    FrameIndex,
    FrameQuality,
    ProxyFrame,
    ProxyFrames,
    ScenarioResult,
)
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input, get_optional_input

_STARS = 300  # 每帧参与匹配的最亮星数
_MATCH_RADIUS = 0.03  # 最近邻匹配的最大距离（画宽的比例）
_GROUND_BAND = 0.25  # 取画面下部这个比例的行估计地景平移
_JUMP_WIDTH = 256  # 估计整幅跳变时缩小到的宽度
_TEMPLATES = {"fixed": "fixed", "tracking": "tracking"}


class ScenarioParams(BaseModel):
    max_pairs: int = Field(
        8,
        ge=2,
        le=64,
        title="比较的帧对数",
        description="从相邻帧中均匀抽取多少对比较星点运动与画面跳变。",
    )


class ScenarioOperator(Operator[ScenarioParams]):
    id: ClassVar[str] = "scenario"
    version: ClassVar[int] = 2  # 场景与准备审核跟随用户选帧变化
    title: ClassVar[str] = "场景识别"
    description: ClassVar[str] = (
        "判断序列是固定机位、赤道仪跟踪还是全景：比较相邻帧的星点位移、首尾两帧地景的平移，"
        "以及整幅画面是否大幅跳变。只给出建议（检查视图中可一键切换模板），不影响处理结果。"
    )
    params_model = ScenarioParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "frames": FrameIndex,
        "proxies": ProxyFrames,
        "analysis": FrameAnalysis,
        "selection": FrameSelectionInput,
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset({"selection"})
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"scenario": ScenarioResult}
    reviewable: ClassVar[bool] = True

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: ScenarioParams
    ) -> Mapping[str, Artifact]:
        index = get_input(inputs, "frames", FrameIndex)
        proxies = get_input(inputs, "proxies", ProxyFrames)
        analysis = get_input(inputs, "analysis", FrameAnalysis)
        selection = get_optional_input(inputs, "selection", FrameSelectionInput)
        excluded = set(selection.excluded) if selection is not None else set()
        frames = [f for f in index.frames if f.id not in excluded]
        width = max((f.width for f in frames), default=0)
        if len(frames) < 2 or width == 0:
            ctx.log.info("帧数太少，无法识别场景")
            return {"scenario": ScenarioResult(scene="unknown", confidence=0.0)}
        quality = {q.id: q for q in analysis.frames}
        proxy = {p.id: p for p in proxies.frames}
        pairs = list(itertools.pairwise(frames))
        picks = sorted(
            {
                round(i * (len(pairs) - 1) / max(1, params.max_pairs - 1))
                for i in range(min(len(pairs), params.max_pairs))
            }
        )
        motions: list[float | None] = []
        jumps = 0
        for k in picks:
            a, b = pairs[k]
            motions.append(self._star_motion(analysis, quality, a.id, b.id, width))
            if a.id in proxy and b.id in proxy and self._jumped(proxies, proxy[a.id], proxy[b.id]):
                jumps += 1
        shift, response = self._ground_shift(proxies, proxy, frames[0].id, frames[-1].id)
        evidence = ScenarioEvidence(
            width=width,
            star_motion_px=median_or_none(motions),
            ground_shift_px=shift,
            ground_response=response,
            panel_jumps=jumps,
            pairs=len(picks),
        )
        guess = classify_scenario(evidence)
        result = ScenarioResult(
            scene=guess.kind,
            confidence=round(guess.confidence, 2),
            reasons=list(guess.reasons),
            recommended_template=_TEMPLATES.get(guess.kind),
            star_motion_px=evidence.star_motion_px,
            ground_shift_px=evidence.ground_shift_px,
            panel_jumps=jumps,
        )
        ctx.metric("scenario_confidence", result.confidence)
        if evidence.star_motion_px is not None:
            ctx.metric("star_motion_px", evidence.star_motion_px)
        ctx.log.info(
            "场景识别", kind=guess.kind, confidence=result.confidence, reasons=guess.reasons
        )
        return {"scenario": result}

    @staticmethod
    def _star_motion(
        analysis: FrameAnalysis, quality: Mapping[str, FrameQuality], a: str, b: str, width: int
    ) -> float | None:
        tables = []
        for fid in (a, b):
            q = quality.get(fid)
            stars_file = q.stars if q is not None else None
            if not stars_file:
                return None
            table = np.load(analysis.path(stars_file))
            tables.append(np.stack([table["x"][:_STARS], table["y"][:_STARS]], axis=1))
        return star_motion(tables[0], tables[1], max_distance=_MATCH_RADIUS * width)

    @staticmethod
    def _luminance(proxies: ProxyFrames, file: str) -> npt.NDArray[np.float32]:
        rgb = np.load(proxies.path(file))
        lum: npt.NDArray[np.float32] = (
            rgb.mean(axis=2, dtype=np.float32) / np.float32(65535.0)
        ).astype(np.float32)
        return lum

    def _jumped(self, proxies: ProxyFrames, a: ProxyFrame, b: ProxyFrame) -> bool:
        """相邻两帧整幅画面是否大幅平移（换了面板）。"""
        la = self._luminance(proxies, a.file)
        lb = self._luminance(proxies, b.file)
        scale = _JUMP_WIDTH / la.shape[1]
        size = (_JUMP_WIDTH, max(8, round(la.shape[0] * scale)))
        sa = np.asarray(cv2.resize(la, size, interpolation=cv2.INTER_AREA), np.float32)
        sb = np.asarray(cv2.resize(lb, size, interpolation=cv2.INTER_AREA), np.float32)
        t = estimate_translation(highpass(sa, 2.0), highpass(sb, 2.0))
        moved = math.hypot(t.dx, t.dy) / _JUMP_WIDTH
        return moved > 0.15 or t.response < 0.1

    def _ground_shift(
        self, proxies: ProxyFrames, proxy: Mapping[str, ProxyFrame], first: str, last: str
    ) -> tuple[float | None, float | None]:
        """首尾两帧画面下部的平移（全分辨率像素）与相关系数。"""
        if first not in proxy or last not in proxy:
            return None, None
        a, b = proxy[first], proxy[last]
        la = self._luminance(proxies, a.file)
        lb = self._luminance(proxies, b.file)
        y0 = int(la.shape[0] * (1 - _GROUND_BAND))
        t = estimate_translation(highpass(la[y0:]), highpass(lb[y0:]))
        return math.hypot(t.dx, t.dy) / float(a.scale), t.response
