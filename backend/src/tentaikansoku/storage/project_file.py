"""project.json：人可读、可 diff 的项目定义。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

FORMAT_VERSION = 1


class ProjectFileError(ValueError):
    """project.json 无法读取或版本不兼容。"""


class SourceEntry(BaseModel):
    """一个源文件。``size`` / ``mtime_ns`` 在添加时记录，参与缓存键，用于发现文件变化。"""

    path: str
    size: int
    mtime_ns: int


class CalibrationEntry(BaseModel):
    """结构化用户输入：暗场、平场、偏置文件（只读引用，参与缓存键）。"""

    darks: list[SourceEntry] = Field(default_factory=list)
    flats: list[SourceEntry] = Field(default_factory=list)
    biases: list[SourceEntry] = Field(default_factory=list)


class FrameSelection(BaseModel):
    """结构化用户输入（AGENTS.md §11）：剔除的帧与指定的基准帧（帧 ID）。"""

    excluded: list[str] = Field(default_factory=list)
    reference: str | None = None


MAX_STROKES = 1000
MAX_STROKE_POINTS = 5000
_COORD_MARGIN = 0.25  # 允许笔刷略超出画面，便于涂到边缘


MeteorDecision = Literal["accept", "reject"]


class MeteorEdit(BaseModel):
    """结果页逐颗精修；独立于识别审核，不改变提取图层和天空堆栈。"""

    enabled: bool = Field(True, title="保留流星", description="关闭后不合成此流星，仍可恢复。")
    gain: float = Field(
        1.0, ge=0, le=3, title="单颗亮度", description="与整体流星亮度相乘，1 为原始亮度。"
    )


def migrate_meteor_params(
    params: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """旧项目 / 自定义预设的提取参数移至 extract，保留 paste 的亮度及显式新参数。"""
    result = {step: dict(values) for step, values in params.items()}
    paste = result.get("paste", {})
    moved: dict[str, Any] = {
        key: paste.pop(key) for key in ("auto_accept", "feather", "placement") if key in paste
    }
    if moved:
        result["extract"] = {**moved, **result.get("extract", {})}
    return result


class _BrushStroke(BaseModel):
    """笔刷的一笔。坐标归一化：``x`` 除以宽度、``y`` 除以高度，原点为图像左上角，与分辨率无关。"""

    radius: float = Field(gt=0, le=0.25, description="笔刷半径，占图像宽度的比例")
    points: list[tuple[float, float]] = Field(
        min_length=1, max_length=MAX_STROKE_POINTS, description="笔迹点 (x, y)，归一化坐标"
    )

    @field_validator("points")
    @classmethod
    def _inside(cls, points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        lo, hi = -_COORD_MARGIN, 1.0 + _COORD_MARGIN
        if any(not (lo <= x <= hi and lo <= y <= hi) for x, y in points):
            raise ValueError(f"笔迹点坐标应在 [{lo}, {hi}] 内（归一化坐标）")
        return points


class MaskStroke(_BrushStroke):
    """蒙版笔刷的一笔（结构化用户输入，algorithms.md §5 人工修正）。"""

    label: Literal["sky", "ground", "erase"] = Field(
        description="sky：加天空；ground：加地景；erase：擦除此前笔刷的约束"
    )


class ExclusionStroke(_BrushStroke):
    """背景梯度排除区域的一笔（结构化用户输入，algorithms.md §9.1）：画在合成结果上，
    被覆盖的天空不参与背景取样（星云、银河核心等真实的弥漫光）。"""

    label: Literal["exclude", "erase"] = Field(
        description="exclude：不在此处取样；erase：擦除此前画的排除区域"
    )


class HalphaSettings(BaseModel):
    """外部观测融合设置；默认关闭，旧项目保持原处理图。"""

    enabled: bool = False
    strength: float = Field(0.35, ge=0, le=1)
    directory: str | None = Field(None, max_length=4096)
    clear_above: float = Field(0.65, ge=0, le=1, description="画面上部允许增强的高度比例")
    exclusions: list[ExclusionStroke] = Field(default_factory=list, max_length=MAX_STROKES)

    @property
    def active(self) -> bool:
        """没有强度或作用范围时沿用原始处理图。"""
        return self.enabled and self.strength > 0 and self.clear_above > 0


PanoramaProjection = Literal[
    "camera",
    "rectilinear",
    "equirectangular",
    "cylindrical",
    "mercator",
    "stereographic",
    "fisheye",
]
PanoramaFrame = Literal["auto", "camera", "custom"]


class HorizonLevel(BaseModel):
    """地平线校平（algorithms.md §12.6）：相机相对真实地平线的姿态，由预览上点的地平线求得。"""

    elevation_deg: float = Field(0.0, ge=-90, le=90, description="相机光轴高出地平线的角度")
    tilt_deg: float = Field(
        0.0, ge=-180, le=180, description="相机绕光轴的倾斜；> 0 时原画面中的地平线右端偏高"
    )


class PanoramaSettings(BaseModel):
    """全景视角（algorithms.md §12.6）：投影、显示时刻、朝向、比例与裁切，以及是否贴回地景。

    ``projection = camera`` + ``frame = camera`` + 其余为默认值时，与原相机画面完全一致
    （旧的「基准帧画幅」结果）。
    """

    projection: PanoramaProjection = Field(
        "stereographic", description="输出投影；camera 为原镜头成像方式（含畸变）"
    )
    time_s: float | None = Field(
        None, description="显示时刻（拍摄时间的 Unix 秒）；None 表示基准帧拍摄时刻"
    )
    level: HorizonLevel | None = Field(
        None,
        description="地平线校平；设置后转向 / 俯仰 / 旋转都相对真实地平线（转向时地平线保持水平），"
        "None 时相对相机光轴",
    )
    yaw_deg: float = Field(0.0, ge=-180, le=180, description="视角中心向右转的角度")
    pitch_deg: float = Field(0.0, ge=-90, le=90, description="视角中心向上抬的角度")
    roll_deg: float = Field(0.0, ge=-45, le=45, description="画面旋转（校平地平线）")
    scale: float = Field(1.0, ge=0.1, le=4.0, description="中心比例：输出焦距 / 相机焦距")
    frame: PanoramaFrame = Field(
        "auto", description="auto：全部覆盖范围；camera：原相机画幅；custom：按 crop 裁切"
    )
    crop: tuple[float, float, float, float] | None = Field(
        None, description="frame = custom 时投影平面中的裁切框 (x0, y0, x1, y1)，单位同投影平面"
    )
    ground: bool = Field(True, description="是否贴回地景；关闭时只输出天空（地景处透明）")

    @field_validator("crop")
    @classmethod
    def _valid_crop(
        cls, value: tuple[float, float, float, float] | None
    ) -> tuple[float, float, float, float] | None:
        if value is not None:
            x0, y0, x1, y1 = value
            if not (x1 > x0 and y1 > y0) or max(abs(v) for v in value) > 50:
                raise ValueError("裁切框无效")
        return value


def native_panorama() -> PanoramaSettings:
    """原相机画幅：旧项目沿用它，结果与改版前同一几何。"""
    return PanoramaSettings(projection="camera", frame="camera")


class ProjectFile(BaseModel):
    format_version: int = FORMAT_VERSION
    workflow_version: int = Field(
        3,
        description="工作流默认策略版本；2：旧智能策略升级为逐步审核；3：默认输出全量天空全景",
    )
    id: str
    name: str
    created_at: datetime
    template: str
    preset: str | None = Field(None, description="当前预设 ID；None 表示只用算子默认值")
    preset_auto: bool = Field(
        True, description="预设是否由程序按焦距自动选择（用户手动选过后为 False，不再自动更改）"
    )
    preset_focal_35mm: float | None = Field(None, description="自动推荐预设时依据的等效焦距")
    preset_params: dict[str, dict[str, Any]] | None = Field(
        None,
        description="选用用户预设时复制的参数（项目自包含：预设被删除或换电脑打开都不受影响）",
    )
    params: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="步骤 ID → 与预设值不同的参数（用户覆盖项）"
    )
    sources: list[SourceEntry] = Field(
        default_factory=list, description="源文件（只读引用，按文件名排序）"
    )
    ground_frames: list[str] = Field(
        default_factory=list, description="指定的地景帧（帧 ID）；为空表示地景来自序列本身"
    )
    calibration: CalibrationEntry = Field(
        default_factory=CalibrationEntry, description="校准帧（暗场 / 平场 / 偏置）"
    )
    selection: FrameSelection = Field(
        default_factory=lambda: FrameSelection(), description="用户对帧的人工选择"
    )
    review_policy: Literal["smart", "always", "never"] = Field(
        "always",
        description="处理的暂停策略：默认 always，每个可审核步骤都暂停；smart 只在需要审核时暂停",
    )
    approved_reviews: list[str] = Field(
        default_factory=list, description="用户审核通过的步骤结果（缓存键），按时间先后"
    )
    meteor_review: dict[str, MeteorDecision] = Field(
        default_factory=dict, description="流星候选的人工审核：候选 ID → accept / reject"
    )
    meteor_refinement: dict[str, MeteorEdit] = Field(
        default_factory=dict, description="结果页逐颗流星显隐与亮度；候选 ID → 精修设置"
    )
    mask_strokes: list[MaskStroke] = Field(
        default_factory=list,
        max_length=MAX_STROKES,
        description="天空蒙版的人工修正笔刷（按绘制顺序）",
    )
    gradient_exclusions: list[ExclusionStroke] = Field(
        default_factory=list,
        max_length=MAX_STROKES,
        description="背景梯度去除的排除区域笔刷（按绘制顺序）",
    )

    halpha: HalphaSettings = Field(default_factory=HalphaSettings)
    panorama: PanoramaSettings = Field(default_factory=PanoramaSettings)

    def save(self, path: Path) -> None:
        """原子写入：先写临时文件再替换。"""
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> ProjectFile:
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ProjectFileError(f"无法读取项目文件：{path}") from exc
        data = json.loads(raw)
        project = cls.model_validate(data)
        project.params = migrate_meteor_params(project.params)
        if project.preset_params is not None:
            project.preset_params = migrate_meteor_params(project.preset_params)
        if "workflow_version" not in data or project.workflow_version < 2:
            if project.review_policy == "smart":
                project.review_policy = "always"
            project.workflow_version = 2
        if project.workflow_version < 3:
            if "panorama" not in data:
                project.panorama = native_panorama()
            project.workflow_version = 3
        if project.format_version > FORMAT_VERSION:
            raise ProjectFileError(
                f"项目格式版本 {project.format_version} 高于本程序支持的 "
                f"{FORMAT_VERSION}，请升级程序"
            )
        # 未来在此按 format_version 逐级迁移
        return project
