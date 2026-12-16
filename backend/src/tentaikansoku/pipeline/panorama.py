"""全量天空全景的产物（algorithms.md §12.6–12.7）。

- :class:`PanoramaViewInput`：项目输入 ``project.panorama``（用户在结果页选的视角）；
- :class:`SkyAtlas`：``sky_atlas`` 的输出——逐帧背景、云蒙版、天空转动时钟与代理分辨率的天空图；
- :class:`PanoramaView`：``panorama_view`` 解析出的输出几何（尺寸、焦距、主点、朝向、显示时刻）。
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.align.transform import Transform
from tentaikansoku.core.align.view import (
    GroundViewTransform,
    Projection,
    SkyClock,
    ViewGeometry,
    sky_view_transform,
)
from tentaikansoku.core.sky_background import BackgroundField, Vignetting
from tentaikansoku.pipeline.alignment import CameraSpec, TransformSpec
from tentaikansoku.pipeline.artifacts import Artifact, register_artifact
from tentaikansoku.storage.project_file import PanoramaSettings

Matrix3 = list[list[float]]


@register_artifact
class PanoramaViewInput(Artifact):
    """项目输入 ``project.panorama``：视角几何（投影、时刻、朝向、比例、范围）。

    ``settings.ground`` 恒为默认值：是否贴回地景只影响合成（见 :class:`PanoramaOutputInput`），
    不应改变视角与天空堆栈的缓存键。
    """

    kind: ClassVar[str] = "panorama_view_input"
    settings: PanoramaSettings = Field(default_factory=PanoramaSettings)

    @model_serializer(mode="wrap")
    def _omit_unset_level(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """未校平时不写 ``level``：缓存键与加入校平之前一致，旧项目不必重新堆栈。"""
        data: dict[str, Any] = handler(self)
        settings = data.get("settings")
        if isinstance(settings, dict) and settings.get("level") is None:
            settings.pop("level", None)
        return data


@register_artifact
class PanoramaOutputInput(Artifact):
    """项目输入 ``project.panorama_output``：只影响合成的输出选项，切换时只重算合成及其下游。"""

    kind: ClassVar[str] = "panorama_output_input"
    ground: bool = Field(True, description="是否贴回地景；关闭时只输出天空（地景处透明）")


class ViewSpec(BaseModel):
    """一个输出视角的序列化形式（见 :class:`tentaikansoku.core.align.view.ViewGeometry`）。"""

    projection: Projection
    width: int
    height: int
    focal: float
    cx: float
    cy: float
    rotation: Matrix3 = Field(default_factory=lambda: np.eye(3).tolist())

    @classmethod
    def from_core(cls, view: ViewGeometry) -> ViewSpec:
        return cls(
            projection=view.projection,
            width=view.width,
            height=view.height,
            focal=view.focal,
            cx=view.cx,
            cy=view.cy,
            rotation=np.asarray(view.rotation).tolist(),
        )

    def to_core(self, camera: CameraModel) -> ViewGeometry:
        return ViewGeometry(
            self.projection,
            self.width,
            self.height,
            self.focal,
            self.cx,
            self.cy,
            camera,
            np.asarray(self.rotation, dtype=np.float64),
        )


class SkyFrameModel(BaseModel):
    """全序列天空中的一帧：拍摄时刻、到锚点的旋转、相机坐标中的平滑背景与云量。"""

    id: str
    time_s: float = Field(description="拍摄时间（Unix 秒；没有 EXIF 时间时为序号）")
    rotation: Matrix3 | None = Field(None, description="R_f：本帧相机方向 → 锚点方向")
    background: list[list[float]] = Field(
        default_factory=list, description="平滑背景多项式系数 (项数, 3)，全分辨率归一化坐标"
    )
    cloud_fraction: float = Field(0.0, description="天空中被判为云的比例")
    transparency: float = Field(1.0, description="星点透明度中位数（无云约为 1）")


@register_artifact
class SkyAtlas(Artifact):
    """``sky_atlas`` 的输出。

    文件（相对产物目录）：

    - ``valid``：``(N, h, w)`` uint8，各帧可用天空（255 = 可用，0 = 云 / 地景），模型分辨率，
      顺序同 ``frames``；
    - ``atlas``：``(H, W, 3)`` float32 线性，扣除背景后的共识天空（``atlas_view`` 视角，锚点时刻）；
    - ``atlas_coverage``：``(H, W)`` uint16，每个天空图像素的可用帧数；
    - ``ground``：``(h, w, 3)`` float32 线性，静止相机坐标中的地景（全序列时间中值，供预览）；
    - ``static``：``(h, w, 3)`` float32 线性，模型分辨率的相机静止残差（扣除逐帧背景后仍固定在
      相机里的光：地平线上方的光害、角落色偏）。堆栈时逐帧扣除，合成时按地景坐标加回。
    """

    kind: ClassVar[str] = "sky_atlas"
    anchor: str
    anchor_time_s: float
    width: int = Field(description="全分辨率宽度")
    height: int
    camera: CameraSpec | None = None
    order: int = 2
    model_width: int
    model_height: int
    omega: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vignetting: tuple[float, float] = Field(
        (0.0, 0.0),
        description="径向暗角 (a, b)：V(ρ) = exp(a·ρ² + b·ρ⁴)，ρ 为到主点距离 / 半对角线",
    )
    frames: list[SkyFrameModel] = Field(default_factory=list)
    valid: str | None = None
    atlas: str | None = None
    atlas_coverage: str | None = None
    atlas_view: ViewSpec | None = None
    ground: str | None = None
    static: str | None = None

    @property
    def supported(self) -> bool:
        """有相机模型（rotation3d）时才能改变视角与显示时刻。"""
        return self.camera is not None

    def clock(self) -> SkyClock:
        timed = [f for f in self.frames if f.rotation is not None]
        return SkyClock(
            np.asarray([f.time_s for f in timed], dtype=np.float64),
            np.asarray([f.rotation for f in timed], dtype=np.float64).reshape(-1, 3, 3),
            np.asarray(self.omega, dtype=np.float64),
            self.anchor_time_s,
        )

    def background(self, index: int) -> BackgroundField | None:
        coeffs = self.frames[index].background
        if not coeffs:
            return None
        return BackgroundField(
            self.order, self.width, self.height, np.asarray(coeffs, dtype=np.float64)
        )

    def vignetting_model(self) -> Vignetting | None:
        """估计的暗角；没有相机模型或估计为 0 时为 None。"""
        a, b = self.vignetting
        if self.camera is None or (a == 0 and b == 0):
            return None
        camera = self.camera
        return Vignetting(a, b, camera.cx, camera.cy, math.hypot(camera.width, camera.height) / 2)

    def gain_image(self, width: int, height: int) -> npt.NDArray[np.float32] | None:
        """暗角校正增益（乘到帧上）按像素中心换算到 ``(height, width)``；没有时为 None。"""
        v = self.vignetting_model()
        return None if v is None else v.gain_image(width, height, (self.width, self.height))

    def static_image(self, width: int, height: int) -> npt.NDArray[np.float32] | None:
        """相机静止残差按像素中心换算到 ``(height, width, 3)``；没有时为 None。"""
        if self.static is None:
            return None
        data = np.load(self.path(self.static)).astype(np.float32)
        out = cv2.resize(data, (width, height), interpolation=cv2.INTER_LINEAR)
        return np.asarray(out, dtype=np.float32).reshape(height, width, 3)

    def frame_index(self) -> dict[str, int]:
        return {f.id: i for i, f in enumerate(self.frames)}

    def load_valid(self, index: int) -> npt.NDArray[np.uint8] | None:
        if self.valid is None:
            return None
        data: npt.NDArray[np.uint8] = np.load(self.path(self.valid), mmap_mode="r")[index]
        return np.asarray(data)


@register_artifact
class PanoramaView(Artifact):
    """``panorama_view`` 的输出：解析后的输出几何。

    ``native`` 表示与原相机画面完全一致（尺寸、畸变、朝向、显示时刻都相同），此时各步骤沿用原有的
    坐标与计算路径。``canvas`` 是该时刻全部覆盖范围（含相机画幅）在投影平面中的外接框，供界面裁切。
    """

    kind: ClassVar[str] = "panorama_view"
    camera: CameraSpec | None = None
    view: ViewSpec
    sky: Matrix3 = Field(default_factory=lambda: np.eye(3).tolist())
    time_s: float
    anchor: str
    native: bool
    canvas: tuple[float, float, float, float] | None = None
    scale_limited: bool = Field(False, description="输出尺寸超过上限、已自动缩小比例")

    @property
    def width(self) -> int:
        return self.view.width

    @property
    def height(self) -> int:
        return self.view.height

    def geometry(self) -> ViewGeometry | None:
        if self.camera is None:
            return None
        return self.view.to_core(self.camera.to_core())

    def sky_rotation(self) -> npt.NDArray[np.float64]:
        return np.asarray(self.sky, dtype=np.float64)

    def sky_transform(self, spec: TransformSpec, camera: CameraSpec | None) -> Transform:
        """视角像素 ↔ 该帧像素（天空，按星空对齐）。"""
        frame = spec.to_core(camera)
        geometry = self.geometry()
        if self.native or geometry is None:
            return frame
        return sky_view_transform(geometry, frame, self.sky_rotation())

    def ground_transform(self) -> Transform | None:
        """视角像素 ↔ 静止相机像素（地景、蒙版）；原相机视角时为 None（恒等）。"""
        geometry = self.geometry()
        if self.native or geometry is None:
            return None
        return GroundViewTransform(geometry)
