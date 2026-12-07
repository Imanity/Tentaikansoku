"""服务层对外数据模型（同时作为 API 响应模型）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from tentaikansoku.core.io import SourceKind
from tentaikansoku.core.quality import QualityFlag
from tentaikansoku.pipeline.alignment import AlignStatus
from tentaikansoku.pipeline.frames import FrameMetadata, SkippedSource
from tentaikansoku.pipeline.observer import StepStatus
from tentaikansoku.pipeline.operator import Scale
from tentaikansoku.services.events import JobStatus
from tentaikansoku.storage.project_file import ExclusionStroke, MaskStroke, MeteorEdit


def preview_url(project_id: str, cache_key: str, name: str) -> str:
    return f"/api/projects/{project_id}/previews/{cache_key}/{name}.png"


class TemplateInfo(BaseModel):
    id: str
    title: str
    description: str


class OperatorInfo(BaseModel):
    id: str
    version: int
    title: str
    description: str
    params_schema: dict[str, Any] = Field(description="参数的 JSON Schema（含 x-ui 扩展）")
    inputs: dict[str, str] = Field(description="输入名 → 产物类型")
    outputs: dict[str, str] = Field(description="输出名 → 产物类型")


class PreviewInfo(BaseModel):
    name: str
    url: str


class StepInfo(BaseModel):
    id: str
    operator: str
    title: str
    status: StepStatus
    cache_key: str
    depends_on: list[str]
    previews: list[PreviewInfo]
    error: str | None = None
    error_hint: str | None = Field(None, description="失败时的可能原因与建议操作")
    duration_s: float | None = None
    reviewable: bool = Field(False, description="可审核步骤（一键处理可能在此暂停）")
    review_reason: str | None = Field(
        None, description="算子请求审核的原因（结果可能不可靠）；已批准或无请求时为空"
    )


class JobInfo(BaseModel):
    id: str
    project_id: str
    target: str | None = Field(description="目标步骤；None 表示运行全部步骤")
    scale: Scale
    force: bool
    status: JobStatus
    plan: list[str]
    created_at: datetime
    finished_at: datetime | None = None
    error: str | None = None


class PresetInfo(BaseModel):
    id: str
    template: str
    title: str
    description: str
    params: dict[str, dict[str, Any]] = Field(description="步骤 ID → 参数覆盖")
    max_focal_35mm: float | None = Field(
        None, description="推荐条件：35mm 等效焦距不超过此值（None 表示不限）"
    )
    builtin: bool = Field(True, description="内置预设（只读）；False 为用户自定义预设")


class ProjectSummary(BaseModel):
    id: str
    name: str
    path: str
    template: TemplateInfo
    steps: list[StepInfo]
    active_job: JobInfo | None = None
    last_seq: int = Field(description="当前最新事件序号；前端据此订阅事件流")
    preset: str | None = Field(None, description="当前预设 ID")
    preset_auto: bool = Field(False, description="预设是否按焦距自动推荐（用户未手动选择）")
    preset_focal_35mm: float | None = Field(None, description="自动推荐时依据的等效焦距")
    review_policy: Literal["smart", "always", "never"] = Field(
        "always", description="处理的暂停策略，默认每个可审核步骤都暂停"
    )


class StepParams(BaseModel):
    step: str
    operator: str
    values: dict[str, Any] = Field(description="生效的完整参数（默认值 ← 预设 ← 覆盖项）")
    overrides: dict[str, Any] = Field(description="与预设值不同的参数（用户覆盖项）")


class RecentProject(BaseModel):
    path: str
    name: str
    opened_at: datetime
    exists: bool


# ---------------------------------------------------------------- 源文件与帧（M1）
class SourceFileInfo(BaseModel):
    path: str
    name: str
    size: int


class SourcesInfo(BaseModel):
    files: list[SourceFileInfo]
    total_size: int


class CalibrationInfo(BaseModel):
    """校准帧（暗场 / 平场 / 偏置）。"""

    darks: list[SourceFileInfo] = Field(default_factory=list)
    flats: list[SourceFileInfo] = Field(default_factory=list)
    biases: list[SourceFileInfo] = Field(default_factory=list)


class FrameQualityInfo(BaseModel):
    star_count: int
    fwhm: float | None = Field(None, description="星点 FWHM 中位数（全分辨率像素）")
    eccentricity: float | None = None
    background: float
    noise: float
    score: float
    flags: list[QualityFlag]


class FrameAlignmentInfo(BaseModel):
    status: AlignStatus
    matched: int
    rms_px: float | None = None
    reason: str | None = None


class FrameEntry(BaseModel):
    id: str
    index: int
    name: str
    source: str
    kind: SourceKind
    width: int
    height: int
    metadata: FrameMetadata
    thumbnail_url: str | None = None
    view_url: str | None = Field(None, description="显示用拉伸图（代理分辨率）")
    stars_url: str | None = None
    quality: FrameQualityInfo | None = None
    alignment: FrameAlignmentInfo | None = None
    excluded: bool = False


class FrameSelectionInfo(BaseModel):
    excluded: list[str]
    reference: str | None


class CacheUsage(BaseModel):
    """项目缓存占用（字节）。源文件与导出目录不计入。"""

    total_bytes: int
    in_use_bytes: int = Field(description="当前参数与最近一次结果所用的产物")
    unused_bytes: int = Field(description="不再使用的产物（旧参数的结果），可以清理")
    unused_artifacts: int = 0
    tiles_bytes: int = Field(description="全分辨率查看用的瓦片，需要时会重新生成")
    temp_bytes: int = Field(description="未提交的临时文件（异常退出时残留）")


class MeteorEntry(BaseModel):
    id: str
    frame_id: str
    frame_name: str
    frame_index: int
    kind: Literal["meteor", "plane", "satellite", "other"]
    confidence: float
    track: int | None = None
    accept_default: bool
    fx0: float = Field(description="线段端点（所在帧的像素坐标）")
    fy0: float
    fx1: float
    fy1: float
    x0: float | None = Field(None, description="端点在基准帧中的坐标；换算不了时为 null")
    y0: float | None = None
    x1: float | None = None
    y1: float | None = None
    in_view: bool = Field(True, description="是否落在基准帧画面内（按星空对齐时贴得上）")
    width: float
    snr: float
    peak_snr: float
    reasons: list[str] = Field(default_factory=list)
    decision: Literal["accept", "reject"] | None = Field(None, description="人工审核结果")
    accepted: bool = Field(description="生效的结果：是否贴回（人工审核优先，其次按自动接受规则）")
    crop_url: str | None = None


class MeteorList(BaseModel):
    candidates: list[MeteorEntry] = Field(default_factory=list)
    frames_checked: int = 0
    fresh: bool = Field(False, description="是否为当前参数下的识别结果")
    auto_accept: bool = Field(True, description="流星贴回是否自动接受高置信度流星")
    decisions_count: int = 0


class MeteorReviewInfo(BaseModel):
    decisions: dict[str, Literal["accept", "reject"]]


class MeteorRefinementInfo(BaseModel):
    edits: dict[str, MeteorEdit] = Field(default_factory=dict)


class MaskStrokesInfo(BaseModel):
    strokes: list[MaskStroke] = Field(description="蒙版笔刷（按绘制顺序），归一化坐标")


class GradientExclusionsInfo(BaseModel):
    strokes: list[ExclusionStroke] = Field(description="梯度排除区域笔刷（按绘制顺序），归一化坐标")


class FrameList(BaseModel):
    frames: list[FrameEntry]
    skipped: list[SkippedSource]
    selection: FrameSelectionInfo
    recommended_reference: str | None = None
    ingested: bool = Field(description="帧列表是否来自当前参数下的导入结果（否则可能已过期或为空）")
    decoded: bool
    analyzed: bool
    aligned: bool = False
    aligned_reference: str | None = Field(None, description="对齐实际使用的基准帧")
    mask_overlay_url: str | None = Field(
        None, description="天空蒙版叠加图（代理分辨率 RGBA PNG，地景着色）；与帧显示图同尺寸"
    )
    mask_fresh: bool = False
    ground_frames: list[str] = Field(
        default_factory=list, description="指定的地景帧（帧 ID）；为空表示地景来自序列本身"
    )


class ScenarioInfo(BaseModel):
    """场景识别（PRE-09）：识别结果、推荐模板与当前模板。"""

    scene: Literal["fixed", "tracking", "panorama", "unknown"] = "unknown"
    confidence: float = 0.0
    reasons: list[str] = Field(default_factory=list)
    recommended_template: str | None = None
    current_template: str
    fresh: bool = False
    star_motion_px: float | None = None
    ground_shift_px: float | None = None


class GroundFramesInfo(BaseModel):
    frames: list[str]


class StarsInfo(BaseModel):
    """一帧的星表（全分辨率坐标，像素中心为整数，按亮度降序）。"""

    x: list[float]
    y: list[float]
    fwhm: list[float]
    flux: list[float]


# ---------------------------------------------------------------- 结果（M2）
ResultLayerName = Literal["compose", "sky", "ground", "halpha"]


class ResultImage(BaseModel):
    layer: ResultLayerName = Field(description="compose 合成结果 / sky 天空堆栈 / ground 地景堆栈")
    key: str
    width: int
    height: int
    dzi_url: str = Field(description="全分辨率 DZI（自动拉伸显示），首次请求时生成瓦片")
    fresh: bool


class ExportFileInfo(BaseModel):
    name: str
    format: str
    size: int
    url: str


class ResultMeteor(BaseModel):
    """可在结果页精修的已提取流星；坐标与最终结果一致。"""

    candidate: str
    x: int
    y: int
    width: int
    height: int


class ResultPreviewJob(BaseModel):
    job: JobInfo
    cache_key: str


class ResultPreviewInfo(BaseModel):
    x: int
    y: int
    width: int
    height: int
    before_url: str
    result_url: str


class ResultsInfo(BaseModel):
    image: ResultImage | None = Field(
        None, description="最终结果：有合成结果时为合成，否则为天空堆栈"
    )
    layers: list[ResultImage] = Field(default_factory=list, description="可单独查看的各层")
    exports: list[ExportFileInfo] = Field(default_factory=list)
    exports_fresh: bool = False
    meteors: list[ResultMeteor] = Field(default_factory=list)
    meteors_fresh: bool = Field(False, description="流星提取是否新鲜；过期时须先重新处理再精修")
