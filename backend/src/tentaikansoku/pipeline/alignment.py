"""对齐相关产物：帧选择（项目输入）、变换集合，以及它们与 core 对象的互相转换。"""

from __future__ import annotations

from typing import ClassVar, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.align.residual import ResidualGrid
from tentaikansoku.core.align.transform import (
    HomographyTransform,
    ResidualTransform,
    RotationTransform,
    Transform,
)
from tentaikansoku.core.errors import InvalidInputError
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


class ResidualGridSpec(BaseModel):
    """基准坐标中的小幅局部修正；旧变换无此字段，按原全局模型读取。"""

    width: int = Field(ge=2)
    height: int = Field(ge=2)
    offsets: list[list[tuple[float, float]]]

    @model_validator(mode="after")
    def validate_grid(self) -> ResidualGridSpec:
        if not 2 <= len(self.offsets) <= 17:
            raise ValueError("残差网格行数无效")
        nx = len(self.offsets[0])
        if not 2 <= nx <= 17 or any(len(row) != nx for row in self.offsets):
            raise ValueError("残差网格列数无效")
        a = np.asarray(self.offsets, dtype=np.float64)
        if not np.isfinite(a).all() or np.linalg.norm(a, axis=2).max() > 3.000001:
            raise ValueError("残差网格必须为不超过 3px 的有限修正")
        try:
            self.to_core()
        except InvalidInputError as exc:
            raise ValueError(str(exc)) from exc
        return self

    def to_core(self) -> ResidualGrid:
        return ResidualGrid(self.width, self.height, np.asarray(self.offsets, dtype=np.float64))


class TransformSpec(BaseModel):
    """一帧到基准帧的变换（algorithms.md §6.5）。``matrix`` 为 3×3：单应 H 或旋转 R。"""

    model: AlignModel
    matrix: list[list[float]]
    residual_grid: ResidualGridSpec | None = None

    def to_core(self, camera: CameraSpec | None) -> Transform:
        m = np.asarray(self.matrix, dtype=np.float64)
        base: Transform
        if self.model == "homography":
            base = HomographyTransform(m)
        else:
            if camera is None:
                raise ValueError("rotation3d 变换需要相机参数")
            base = RotationTransform(camera.to_core(), m)
        return ResidualTransform(base, self.residual_grid.to_core()) if self.residual_grid else base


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
