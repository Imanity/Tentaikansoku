"""天地分离产物：蒙版笔刷（项目输入）与天空蒙版（代理分辨率，下游按需上采样到全分辨率）。"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import numpy.typing as npt
from pydantic import Field

from tentaikansoku.core.segment import Stroke
from tentaikansoku.pipeline.artifacts import Artifact, register_artifact
from tentaikansoku.storage.project_file import MaskStroke


@register_artifact
class MaskStrokesInput(Artifact):
    """项目输入 ``project.mask_strokes``：用户在蒙版上画的「加天空 / 加地景 / 橡皮」笔刷。"""

    kind: ClassVar[str] = "mask_strokes"
    strokes: list[MaskStroke] = Field(default_factory=list)

    def to_core(self) -> list[Stroke]:
        return [
            Stroke(label=s.label, radius=s.radius, points=tuple(s.points)) for s in self.strokes
        ]


@register_artifact
class SkyMask(Artifact):
    """``segment`` 的输出。固定机位下全序列共用一张蒙版（相机坐标系，未对齐）。

    蒙版以 uint8（0–255，255 = 天空）存于代理分辨率；``width`` / ``height`` 为对应的全分辨率尺寸，
    下游用 :func:`tentaikansoku.core.segment.mask_rows` / ``sample_mask`` 换算。
    """

    kind: ClassVar[str] = "sky_mask"
    file: str = Field(description="蒙版 .npy（uint8，(h, w)），相对产物目录")
    overlay: str | None = Field(None, description="界面叠加用的 RGBA PNG（地景着色）")
    width: int
    height: int
    mask_width: int
    mask_height: int
    has_ground: bool
    confidence: float = Field(
        description="0–1 分割评分：经典方法为类间可分程度，AI 为模型确定程度；不是正确概率"
    )
    method: str = "classic"
    model_id: str | None = None
    model_sha256: str | None = None
    device: str | None = None

    def load(self) -> npt.NDArray[np.float32]:
        """``(mask_height, mask_width)`` float32，1 = 天空。"""
        data = np.load(self.path(self.file))
        mask: npt.NDArray[np.float32] = (data.astype(np.float32) / 255.0).astype(np.float32)
        return mask

    def ground_top(self, margin: int = 16) -> int:
        """全分辨率下地景最高处所在行（减去余量）；没有地景时返回 ``height``。"""
        if not self.has_ground:
            return self.height
        mask = self.load()
        rows = np.flatnonzero((mask < 0.99).any(axis=1))
        if rows.size == 0:
            return self.height
        top = int(rows[0] * self.height / self.mask_height)
        return max(0, top - margin)
