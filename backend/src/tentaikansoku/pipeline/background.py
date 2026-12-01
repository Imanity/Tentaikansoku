"""背景梯度去除的项目输入：排除区域笔刷（algorithms.md §9.1）。"""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from tentaikansoku.core.segment import Stroke
from tentaikansoku.pipeline.artifacts import Artifact, register_artifact
from tentaikansoku.storage.project_file import ExclusionStroke


@register_artifact
class GradientExclusionsInput(Artifact):
    """项目输入 ``project.gradient_exclusions``：不参与背景取样的区域（画在合成结果上）。"""

    kind: ClassVar[str] = "gradient_exclusions"
    strokes: list[ExclusionStroke] = Field(default_factory=list)

    def to_core(self) -> list[Stroke]:
        return [
            Stroke(label=s.label, radius=s.radius, points=tuple(s.points)) for s in self.strokes
        ]
