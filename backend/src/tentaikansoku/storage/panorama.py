"""天空全景设置：选源参数与独立的结果取景输入。"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tentaikansoku.core.panorama import Projection


class PanoramaView(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    mode: Literal["view", "panorama"] = Field(
        "view", title="输出范围", description="时间轴取景或完整天空全景。"
    )
    projection: Projection = Field(
        "rectilinear",
        title="投影",
        description="取景支持直线、柱面、等距柱状；完整全景采用等距柱状。",
    )
    width: int = Field(
        4096, ge=128, le=65536, title="输出宽度", description="正式输出像素宽度；代理预览自动缩小。"
    )
    height: int = Field(
        2730, ge=128, le=65536, title="输出高度", description="正式输出像素高度；总像素最多10亿。"
    )
    fov_degrees: float = Field(
        100, ge=5, le=360, title="水平视场", description="水平覆盖角度，独立于输出像素数量。"
    )
    yaw_degrees: float = Field(
        0, ge=-180, le=180, title="水平取景", description="相对原相机方向水平转动的角度。"
    )
    pitch_degrees: float = Field(
        0, ge=-90, le=90, title="垂直取景", description="相对原相机方向向上转动的角度。"
    )
    roll_degrees: float = Field(
        0, ge=-180, le=180, title="画面旋转", description="输出取景的旋转角度。"
    )
    time_seconds: float = Field(
        0, title="显示时间", description="相对天空全景内部时间锚点的秒数，不改变原片选源。"
    )
    ground_frame: str | None = Field(
        None,
        pattern=r"^[0-9a-f]{16}$",
        title="基准地景",
        description="可选源帧ID；不选时输出纯天空，缺失区透明。完整全景不叠加单张地景。",
    )

    @model_validator(mode="after")
    def validate_view(self) -> Self:
        if self.width * self.height > 1_000_000_000:
            raise ValueError("输出不能超过10亿像素")
        if self.mode == "view":
            if self.projection == "rectilinear" and self.fov_degrees >= 180:
                raise ValueError("直线投影水平视场必须小于180度")
            if (
                self.projection == "equirectangular"
                and self.fov_degrees * self.height / self.width > 180
            ):
                raise ValueError("等距柱状垂直视场不能超过180度")
        return self


class PanoramaSettings(BaseModel):
    photometric: Literal["none", "offset", "quadratic", "shared"] = Field(
        "offset",
        title="天空背景匹配",
        description="offset默认常量；quadratic为逐帧二维场，shared为共享相机背景（实验），空间验证不足回退常量；none保留原始背景。",
    )
    focal_35mm: float = Field(
        0, ge=0, le=2000, title="35mm等效焦距", description="0自动读取EXIF；无EXIF时手动填写。"
    )
    max_frames: int = Field(
        1,
        ge=1,
        le=32,
        title="每处最多帧数",
        description="每个天球位置独立选择最多N张有效源片，默认1；覆盖不足时使用实际数量。",
    )
    fusion: Literal["select", "feather", "graph_cut"] = Field(
        "select",
        title="拼接融合",
        description="select局部最多N帧；feather至少混合两源；graph_cut优化单源接缝，仅支持max_frames=1。",
    )
    view: PanoramaView = Field(
        default_factory=PanoramaView,
        title="最终取景",
        description="独立于天空底图缓存的显示时间、投影、地景与输出尺寸。",
    )

    @model_validator(mode="after")
    def validate_fusion(self) -> Self:
        if self.fusion == "graph_cut" and self.max_frames != 1:
            raise ValueError("图割接缝每处只选一张，请将每处最多帧数设为1")
        return self
