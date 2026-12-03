"""请求体模型。响应模型直接复用 services.models / services.events。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from tentaikansoku.pipeline.operator import Scale
from tentaikansoku.pipeline.templates import DEFAULT_TEMPLATE
from tentaikansoku.storage.project_file import MAX_STROKES, ExclusionStroke, MaskStroke, MeteorEdit


class CreateProjectRequest(BaseModel):
    parent_dir: str = Field(description="项目将创建在此目录下：<parent_dir>/<name>.tkproj")
    name: str
    template: str = DEFAULT_TEMPLATE


class OpenProjectRequest(BaseModel):
    path: str = Field(description=".tkproj 目录或其中的 project.json")


class RunRequest(BaseModel):
    target: str | None = Field(None, description="目标步骤；为空表示运行全部步骤")
    scale: Scale = "full"
    force: bool = Field(False, description="目标步骤即使命中缓存也重新计算")


class SystemInfo(BaseModel):
    version: str
    dev: bool
    max_workers: int
    data_dir: str


class Health(BaseModel):
    status: str = "ok"


class SetSourcesRequest(BaseModel):
    paths: list[str] = Field(
        description="文件或文件夹（文件夹不递归）的绝对路径；以此替换源文件列表"
    )
    prefer_raw: bool = Field(
        True, description="同一文件夹中同名的 RAW 与 JPEG / TIFF 只保留 RAW（RAW+JPG 同时拍摄时）"
    )


class SetTemplateRequest(BaseModel):
    template: str = Field(description="场景模板 ID（见 GET /templates），如 fixed / tracking")


class SetReviewPolicyRequest(BaseModel):
    policy: Literal["smart", "always", "never"] = Field(
        description="smart：只在结果需要审核时暂停；always：每个可审核步骤都暂停；never：从不暂停"
    )


class SetMeteorReviewRequest(BaseModel):
    decisions: dict[str, Literal["accept", "reject"]] = Field(
        default_factory=dict,
        description="候选 ID → accept / reject；整体替换，没有记录的候选按自动规则处理",
    )


class SetMeteorRefinementRequest(BaseModel):
    edits: dict[str, MeteorEdit] = Field(
        default_factory=dict,
        max_length=20_000,
        description="候选 ID → 显隐与亮度，整体替换；不改变流星审核。空记录表示使用原始亮度。",
    )


class ResultPreviewRequest(BaseModel):
    edits: dict[str, MeteorEdit] | None = Field(
        None, max_length=20_000, description="草稿精修；省略沿用已保存设置"
    )
    gain: float | None = Field(None, ge=0, le=3, description="整体流星亮度；省略使用已保存设置")
    strength: float | None = Field(
        None, ge=0, le=1, description="缩星强度；其余高级参数沿用已保存设置"
    )
    candidate: str | None = Field(
        None, pattern=r"^[0-9a-f]{12}$", description="局部预览中心流星；省略查看天空中央"
    )
    expected_key: str | None = Field(
        None, pattern=r"^[0-9a-f]{32}$", description="当前正式结果键，防止预览错配旧结果"
    )


class SetGroundFramesRequest(BaseModel):
    frames: list[str] = Field(
        default_factory=list, description="地景帧 ID；为空表示地景来自序列本身"
    )


class SetCalibrationRequest(BaseModel):
    darks: list[str] = Field(default_factory=list, description="暗场：文件或文件夹（不递归）")
    flats: list[str] = Field(default_factory=list, description="平场：文件或文件夹（不递归）")
    biases: list[str] = Field(default_factory=list, description="偏置：文件或文件夹（不递归）")


class CleanCacheRequest(BaseModel):
    scope: Literal["unused", "tiles", "all"] = Field(
        "unused",
        description="unused：不再使用的产物与临时文件；tiles：查看用瓦片；all：全部缓存（之后需要重新处理）",
    )


class SavePresetRequest(BaseModel):
    title: str = Field(min_length=1, max_length=60, description="预设名")
    description: str = Field("", max_length=500)


class SetPresetRequest(BaseModel):
    preset: str = Field(description="预设 ID，须适用于项目的模板（见 GET /presets）")


class SetGradientExclusionsRequest(BaseModel):
    strokes: list[ExclusionStroke] = Field(
        default_factory=list,
        max_length=MAX_STROKES,
        description="全部排除区域笔刷（按绘制顺序），整体替换；空列表表示清除",
    )


class SetMaskStrokesRequest(BaseModel):
    strokes: list[MaskStroke] = Field(
        default_factory=list,
        max_length=MAX_STROKES,
        description="全部蒙版笔刷（按绘制顺序），整体替换；空列表表示清除",
    )


class SetSelectionRequest(BaseModel):
    excluded: list[str] = Field(default_factory=list, description="剔除的帧 ID")
    reference: str | None = Field(None, description="指定的基准帧 ID；为空表示使用推荐值")
