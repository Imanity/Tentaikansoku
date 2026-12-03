"""流星相关产物：候选列表（meteor_detect）、审核结果（项目输入）、流星图层（meteor_paste）。"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

from tentaikansoku.core.meteors import Streak
from tentaikansoku.pipeline.artifacts import Artifact, register_artifact
from tentaikansoku.storage.project_file import MeteorDecision, MeteorEdit

MeteorKind = Literal["meteor", "plane", "satellite", "other"]
RejectSegment = tuple[float, float, float, float, float]
"""``(x0, y0, x1, y1, 半宽)``，全分辨率基准帧坐标。"""


class MeteorFeatures(BaseModel):
    """可复测的中间数值特征；帧号是可用帧顺序，坐标为代理像素，不含源文件路径。"""

    schema_version: Literal[1] = 1
    proxy_width: int
    proxy_height: int
    association_tolerance: float
    streaks: list[Streak]


class MeteorCandidate(BaseModel):
    """一条线状候选。几何同时给出所在帧的坐标（``fx0…``，检测、裁剪、按地景对齐贴回用）
    与对齐后的基准帧坐标（``x0…``，天空堆栈剔除、按星空对齐贴回用），均为全分辨率像素。"""

    id: str = Field(description="由帧 ID 与几何生成的稳定 ID；审核结果按它记录")
    frame_id: str
    frame_index: int = Field(description="在帧列表中的序号（按拍摄时间，从 0 开始）")
    kind: MeteorKind
    confidence: float
    track: int | None = Field(None, description="跨帧关联的移动目标编号（飞机 / 卫星）")
    accept_default: bool = Field(description="没有人工审核时是否贴回（高置信度的流星）")
    fx0: float = Field(description="线段端点（所在帧的像素坐标，未对齐）")
    fy0: float
    fx1: float
    fy1: float
    x0: float | None = Field(
        None, description="端点在基准帧中的坐标；离基准帧太远、换算不了时为 None"
    )
    y0: float | None = None
    x1: float | None = None
    y1: float | None = None
    in_view: bool = Field(
        True, description="线段是否落在基准帧画面内（按星空对齐贴回时只有这些贴得上）"
    )
    width: float = Field(description="线宽（全分辨率像素）")
    snr: float
    peak_snr: float
    reasons: list[str] = Field(default_factory=list)
    crop: str | None = Field(None, description="审核用的裁剪图（该帧原图，相对产物目录）")

    @model_validator(mode="before")
    @classmethod
    def _legacy(cls, data: Any) -> Any:
        """M5 之前的产物只有基准帧坐标（当时只检测基准帧附近的帧，两者几乎相同）。"""
        if isinstance(data, dict) and "fx0" not in data and data.get("x0") is not None:
            data = {
                **data,
                "fx0": data["x0"],
                "fy0": data["y0"],
                "fx1": data["x1"],
                "fy1": data["y1"],
            }
        return data

    @property
    def frame_segment(self) -> tuple[float, float, float, float]:
        return (self.fx0, self.fy0, self.fx1, self.fy1)

    @property
    def reference_segment(self) -> tuple[float, float, float, float] | None:
        if self.x0 is None or self.y0 is None or self.x1 is None or self.y1 is None:
            return None
        return (self.x0, self.y0, self.x1, self.y1)

    def reject_segment(self) -> RejectSegment | None:
        """堆栈时剔除的带状区域（基准帧坐标）：线宽的 1.5 倍，至少 6 像素半宽。"""
        seg = self.reference_segment
        if seg is None:
            return None
        return (*seg, max(6.0, 1.5 * self.width))


def candidate_id(frame_id: str, x0: float, y0: float, x1: float, y1: float) -> str:
    """稳定 ID：端点按坐标排序后取整到 8 像素，避免方向符号与亚像素差异导致变化。"""
    a, b = sorted([(round(x0 / 8), round(y0 / 8)), (round(x1 / 8), round(y1 / 8))])
    key = f"{frame_id}:{a[0]},{a[1]}:{b[0]},{b[1]}"
    return hashlib.blake2b(key.encode(), digest_size=6).hexdigest()


@register_artifact
class MeteorCandidates(Artifact):
    """``meteor_detect`` 的输出：全部线状候选（含分类与置信度）。"""

    kind: ClassVar[str] = "meteor_candidates"
    width: int = Field(description="基准帧全分辨率宽度")
    height: int
    frames_checked: int = Field(0, description="参与检测的帧数")
    candidates: list[MeteorCandidate] = Field(default_factory=list)
    features_file: str | None = Field(
        None, description="中间线特征 JSON（可用帧序号、代理坐标与剖面），供只读复测；旧缓存可为空"
    )

    def rejections(self) -> dict[str, list[RejectSegment]]:
        """各帧要从天空堆栈中剔除的区域：全部候选（任何类别），与审核结果无关。"""
        out: dict[str, list[RejectSegment]] = {}
        for c in self.candidates:
            seg = c.reject_segment()
            if seg is not None:
                out.setdefault(c.frame_id, []).append(seg)
        return out

    def accepted(
        self, decisions: Mapping[str, MeteorDecision], *, auto_accept: bool
    ) -> list[MeteorCandidate]:
        """要贴回的流星：人工接受的，加上（``auto_accept`` 时）未被否决的高置信度流星。"""
        out = []
        for c in self.candidates:
            decision = decisions.get(c.id)
            if decision == "accept" or (decision is None and auto_accept and c.accept_default):
                out.append(c)
        return out


@register_artifact
class MeteorReviewInput(Artifact):
    """项目输入 ``project.meteor_review``：用户对候选的接受 / 否决（候选 ID → 决定）。"""

    kind: ClassVar[str] = "meteor_review"
    decisions: dict[str, MeteorDecision] = Field(default_factory=dict)


class MeteorPatch(BaseModel):
    """贴回的一颗流星：基准帧坐标中的外接框与对应的图像块文件。"""

    candidate: str
    x: int
    y: int
    width: int
    height: int
    file: str
    gain: float = 1.0
    segment: tuple[float, float, float, float] | None = None


@register_artifact
class MeteorRefinementInput(Artifact):
    """项目输入 project.meteor_refinement：逐颗显隐和亮度，不影响源片提取。"""

    kind: ClassVar[str] = "meteor_refinement"
    edits: dict[str, MeteorEdit] = Field(default_factory=dict)


@register_artifact
class MeteorLayer(Artifact):
    """``meteor_paste`` 的流星图层：只保存各流星的图像块（线性 RGB，背景为 0），导出时拼成整幅。"""

    kind: ClassVar[str] = "meteor_layer"
    width: int
    height: int
    gain: float = Field(1.0, description="贴回时的亮度倍数（图层 = 图像块 × gain）")
    patches: list[MeteorPatch] = Field(default_factory=list)
