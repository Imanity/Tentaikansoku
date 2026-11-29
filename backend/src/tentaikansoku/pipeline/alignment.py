"""对齐相关产物：帧选择（项目输入）、变换集合，以及它们与 core 对象的互相转换。"""

from __future__ import annotations

from typing import ClassVar, Literal

import numpy as np
from pydantic import BaseModel, Field

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.align.transform import HomographyTransform, RotationTransform, Transform
from tentaikansoku.pipeline.artifacts import Artifact, register_artifact

AlignModel = Literal["homography", "rotation3d"]
AlignStatus = Literal["reference", "ok", "failed", "excluded"]


@register_artifact
class FrameSelectionInput(Artifact):
    """项目输入 ``project.selection``：用户剔除的帧与指定的基准帧（帧 ID）。"""

    kind: ClassVar[str] = "frame_selection"
    excluded: list[str] = Field(default_factory=list)
    reference: str | None = None


class CameraSpec(BaseModel):
    width: int
    height: int
    focal_px: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0

    @classmethod
    def from_core(cls, cam: CameraModel) -> CameraSpec:
        return cls(
            width=cam.width,
            height=cam.height,
            focal_px=cam.focal_px,
            cx=cam.cx,
            cy=cam.cy,
            k1=cam.k1,
            k2=cam.k2,
        )

    def to_core(self) -> CameraModel:
        return CameraModel(
            self.width, self.height, self.focal_px, self.cx, self.cy, self.k1, self.k2
        )


class TransformSpec(BaseModel):
    """一帧到基准帧的变换（algorithms.md §6.5）。``matrix`` 为 3×3：单应 H 或旋转 R。"""

    model: AlignModel
    matrix: list[list[float]]

    def to_core(self, camera: CameraSpec | None) -> Transform:
        m = np.asarray(self.matrix, dtype=np.float64)
        if self.model == "homography":
            return HomographyTransform(m)
        if camera is None:
            raise ValueError("rotation3d 变换需要相机参数")
        return RotationTransform(camera.to_core(), m)


class FrameAlignment(BaseModel):
    id: str
    status: AlignStatus
    matched: int = Field(0, description="参与拟合的匹配星数")
    rms_px: float | None = Field(None, description="匹配星的重投影误差 RMS（像素）")
    max_px: float | None = None
    transform: TransformSpec | None = None
    reason: str | None = None


@register_artifact
class TransformSet(Artifact):
    """``align`` 的输出：每帧到基准帧的变换与质量。"""

    kind: ClassVar[str] = "transform_set"
    reference: str
    model: AlignModel
    camera: CameraSpec | None = None
    width: int
    height: int
    frames: list[FrameAlignment]

    def usable(self) -> list[FrameAlignment]:
        """可参与堆栈的帧（基准帧 + 对齐成功的帧），保持原顺序。"""
        return [f for f in self.frames if f.status in ("reference", "ok")]
