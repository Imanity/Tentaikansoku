"""校准相关产物：项目输入 ``project.calibration`` 与主校准帧 ``MasterFrames``（IMP-07），
以及 lensfun 镜头校正（IMP-08）。"""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, Field

from tentaikansoku.core.calibration import CalibrationFrames
from tentaikansoku.pipeline.artifacts import Artifact, register_artifact
from tentaikansoku.pipeline.frames import SourceFile


@register_artifact
class CalibrationInput(Artifact):
    """项目输入 ``project.calibration``：用户选定的暗场、平场、偏置文件（只读引用）。"""

    kind: ClassVar[str] = "calibration_input"
    darks: list[SourceFile] = Field(default_factory=list)
    flats: list[SourceFile] = Field(default_factory=list)
    biases: list[SourceFile] = Field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.darks or self.flats or self.biases)


class MasterInfo(BaseModel):
    file: str = Field(description="主校准帧 .npy（float32，ADU；平场为归一化增益），相对产物目录")
    frames: int = Field(description="参与合并的帧数")
    exposure_s: float | None = Field(None, description="曝光时间（各帧中位数）")
    iso: int | None = None


class LensInfo(BaseModel):
    """lensfun 数据库中匹配到的相机与镜头。"""

    camera: str = Field(description="lensfun 中的相机（新机身退回到同厂商、同画幅的机身）")
    lens: str = Field(description="lensfun 中的镜头")
    exact_camera: bool = Field(description="相机型号是否在数据库中精确匹配")
    focal_mm: float
    aperture: float | None = None


@register_artifact
class MasterFrames(Artifact):
    """``calibrate`` 的输出：主暗场 / 偏置 / 平场（传感器方向有效区内的 CFA）、暗场中的热像素，
    以及镜头校正（暗角增益图、换算到对齐相机模型的畸变系数）。"""

    kind: ClassVar[str] = "master_frames"
    sensor_width: int = 0
    sensor_height: int = 0
    dark: MasterInfo | None = None
    bias: MasterInfo | None = None
    flat: MasterInfo | None = None
    hot_pixels: str | None = Field(None, description="主暗场中的热像素坐标 .npy（(K, 2) int32）")
    hot_pixel_count: int = 0
    lens: LensInfo | None = Field(None, description="匹配到的镜头；None 表示未启用或数据库中没有")
    vignetting: str | None = Field(
        None, description="暗角校正增益图 .npy（float32，显示方向，低分辨率，中心为 1）"
    )
    distortion: tuple[float, float] | None = Field(
        None, description="lensfun 畸变换算到对齐相机模型的 (k1, k2)，作为对齐的初值"
    )

    @property
    def empty(self) -> bool:
        """是否没有任何主校准帧（暗场 / 偏置 / 平场）。"""
        return self.dark is None and self.bias is None and self.flat is None

    def frames(self) -> CalibrationFrames | None:
        """解码时应用的校准（主校准帧与暗角增益）；都没有时返回 ``None``。"""
        if self.empty and self.vignetting is None:
            return None
        return CalibrationFrames(
            sensor_shape=(self.sensor_height, self.sensor_width),
            dark=str(self.path(self.dark.file)) if self.dark else None,
            bias=str(self.path(self.bias.file)) if self.bias else None,
            flat=str(self.path(self.flat.file)) if self.flat else None,
            vignetting=str(self.path(self.vignetting)) if self.vignetting else None,
        )
