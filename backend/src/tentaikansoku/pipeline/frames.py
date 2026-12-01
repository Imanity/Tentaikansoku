"""帧相关产物：源文件列表（项目输入）、帧索引、代理图、帧分析。

它们在多个算子之间流转，服务层也读取它们来提供 ``/frames`` 等 API。
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import ClassVar, Literal

import numpy as np
from pydantic import BaseModel, Field

from tentaikansoku.core.calibration import CalibrationFrames
from tentaikansoku.core.hotpixels import HotPixelMap
from tentaikansoku.core.io import ImageMetadata, SourceKind
from tentaikansoku.core.quality import QualityFlag
from tentaikansoku.pipeline.artifacts import Artifact, register_artifact

WhiteBalance = Literal["camera", "daylight"]


class SourceFile(BaseModel):
    """一个源文件（只读引用，铁律 3）。"""

    path: str = Field(description="绝对路径")
    size: int = Field(description="字节数")
    mtime_ns: int = Field(description="修改时间（纳秒时间戳），用于发现文件变化")


@register_artifact
class SourceList(Artifact):
    """项目输入 ``project.sources``：用户选定的源文件，按文件名排序。"""

    kind: ClassVar[str] = "source_list"
    files: list[SourceFile] = Field(default_factory=list)


@register_artifact
class ScenarioResult(Artifact):
    """``scenario`` 的输出：场景识别结果与推荐的模板（PRE-09）。"""

    kind: ClassVar[str] = "scenario_result"
    scene: str = Field(description="fixed / tracking / panorama / unknown")
    confidence: float = 0.0
    reasons: list[str] = Field(default_factory=list)
    recommended_template: str | None = Field(None, description="推荐的模板；None 表示无建议")
    star_motion_px: float | None = Field(None, description="相邻帧星点位移中位数（全分辨率像素）")
    ground_shift_px: float | None = Field(None, description="首尾两帧地景的平移（全分辨率像素）")
    panel_jumps: int = 0


@register_artifact
class GroundFramesInput(Artifact):
    """项目输入 ``project.ground_frames``：指定的地景帧（帧 ID）。为空表示地景来自序列本身。

    用途：蓝调时刻拍的低噪声地景帧（STK-11）；跟踪模式中未跟踪拍摄的地景帧（STK-10）。
    """

    kind: ClassVar[str] = "ground_frames"
    frames: list[str] = Field(default_factory=list)


class FrameMetadata(BaseModel):
    """拍摄信息（EXIF）。字段含义见 :class:`tentaikansoku.core.io.ImageMetadata`。"""

    make: str | None = None
    model: str | None = None
    lens: str | None = None
    focal_length_mm: float | None = None
    focal_length_35mm: float | None = None
    f_number: float | None = None
    exposure_s: float | None = None
    iso: int | None = None
    captured_local: str | None = None
    utc_offset: str | None = None
    captured_utc: str | None = None

    @classmethod
    def from_core(cls, meta: ImageMetadata) -> FrameMetadata:
        return cls(
            make=meta.make,
            model=meta.model,
            lens=meta.lens,
            focal_length_mm=meta.focal_length_mm,
            focal_length_35mm=meta.focal_length_35mm,
            f_number=meta.f_number,
            exposure_s=meta.exposure_s,
            iso=meta.iso,
            captured_local=meta.captured_local,
            utc_offset=meta.utc_offset,
            captured_utc=meta.captured_utc,
        )


class FrameInfo(BaseModel):
    """导入后的一帧。``index`` 为按拍摄时间排序后的序号（从 0 开始）。"""

    id: str = Field(description="帧 ID：源文件采样内容哈希前 16 位（AGENTS.md §6）")
    index: int
    source: str
    kind: SourceKind
    width: int = Field(description="全分辨率宽度（显示方向）")
    height: int = Field(description="全分辨率高度（显示方向）")
    metadata: FrameMetadata
    thumbnail: str | None = Field(None, description="缩略图（相对产物目录）")


class SkippedSource(BaseModel):
    path: str
    reason: str


@register_artifact
class FrameIndex(Artifact):
    """``ingest`` 的输出：帧列表与缩略图。"""

    kind: ClassVar[str] = "frame_index"
    frames: list[FrameInfo]
    skipped: list[SkippedSource] = Field(default_factory=list)


class HotPixelInfo(BaseModel):
    """``decode`` 从序列中检测到的坏点表（algorithms.md §2.1）。"""

    file: str = Field(
        description="坏点坐标 .npy（(K, 2) int32，(y, x)，传感器方向有效区内），相对产物目录"
    )
    sensor_width: int = Field(description="有效区宽度（传感器方向）")
    sensor_height: int = Field(description="有效区高度（传感器方向）")
    count: int = Field(description="坏点数")
    frames: int = Field(description="参与检测的帧数")


class CalibrationFiles(BaseModel):
    """主校准帧文件（相对产物目录，传感器方向有效区内的 CFA，float32）。"""

    sensor_width: int
    sensor_height: int
    dark: str | None = None
    bias: str | None = None
    flat: str | None = None
    vignetting: str | None = Field(None, description="镜头暗角校正增益图（显示方向，中心为 1）")


class DecodeSettings(BaseModel):
    """解码选项。代理图与下游全分辨率解码使用同一份，保证一致（ADR-0006）。"""

    white_balance: WhiteBalance = "camera"
    hot_pixels: HotPixelInfo | None = Field(None, description="坏点表；None 表示未检测或不修复")
    calibration: CalibrationFiles | None = Field(
        None, description="主校准帧（硬链接到本产物目录）；None 表示不校准"
    )


class ProxyFrame(BaseModel):
    id: str
    file: str = Field(description="代理图 .npy（uint16 线性 RGB），相对产物目录")
    view: str = Field(description="显示用 JPEG（自动拉伸），相对产物目录")
    width: int
    height: int
    scale: float = Field(description="代理图像素 / 全分辨率像素")


@register_artifact
class ProxyFrames(Artifact):
    """``decode`` 的输出：每帧的代理图与显示图。"""

    kind: ClassVar[str] = "proxy_frames"
    settings: DecodeSettings
    frames: list[ProxyFrame]

    def hot_pixel_map(self) -> HotPixelMap | None:
        """读取坏点表，供全分辨率解码在去马赛克前修复；没有时返回 ``None``。"""
        info = self.settings.hot_pixels
        if info is None or info.count == 0:
            return None
        coords = np.load(self.path(info.file)).astype(np.int32)
        return HotPixelMap(coords=coords, sensor_shape=(info.sensor_height, info.sensor_width))

    def calibration_frames(self) -> CalibrationFrames | None:
        """主校准帧（绝对路径），供全分辨率解码在去马赛克前校准；没有时返回 ``None``。"""
        cal = self.settings.calibration
        if cal is None:
            return None
        frames = CalibrationFrames(
            sensor_shape=(cal.sensor_height, cal.sensor_width),
            dark=str(self.path(cal.dark)) if cal.dark else None,
            bias=str(self.path(cal.bias)) if cal.bias else None,
            flat=str(self.path(cal.flat)) if cal.flat else None,
            vignetting=str(self.path(cal.vignetting)) if cal.vignetting else None,
        )
        return frames if frames else None


class FrameQuality(BaseModel):
    id: str
    star_count: int
    fwhm: float | None = Field(None, description="星点 FWHM 中位数（全分辨率像素）")
    eccentricity: float | None = Field(None, description="星点离心率中位数，> 0.5 提示拖线")
    background: float = Field(description="背景电平（满量程为 1）")
    noise: float = Field(description="背景噪声 σ（满量程为 1）")
    score: float = Field(description="序列内综合得分，越高越好")
    flags: list[QualityFlag] = Field(default_factory=list)
    stars: str | None = Field(None, description="星表 .npy（全分辨率坐标），相对产物目录")


@register_artifact
class FrameAnalysis(Artifact):
    """``analyze`` 的输出：逐帧质量与推荐基准帧。"""

    kind: ClassVar[str] = "frame_analysis"
    frames: list[FrameQuality]
    recommended_reference: str | None = None


def capture_seconds(frame: FrameInfo) -> float | None:
    """拍摄时间（秒）。优先 UTC；没有时区时用本地时间（同一序列内一致即可）。"""
    raw = frame.metadata.captured_utc or frame.metadata.captured_local
    if not raw:
        return None
    try:
        moment = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.timestamp()


def time_window(
    frames: Sequence[FrameInfo], center: FrameInfo | None, minutes: float
) -> set[str] | None:
    """拍摄时间在 ``center`` 前后各 ``minutes / 2`` 分钟内的帧 ID（含 ``center``）。

    ``minutes`` ≤ 0、没有 ``center`` 或它没有拍摄时间时返回 ``None``（不限）；没有拍摄时间的帧
    无法判断，算在窗口内。
    """
    if minutes <= 0 or center is None:
        return None
    t0 = capture_seconds(center)
    if t0 is None:
        return None
    half = minutes * 30.0
    out = set()
    for f in frames:
        t = capture_seconds(f)
        if t is None or abs(t - t0) <= half:
            out.add(f.id)
    return out


def median_time_frame(frames: Sequence[FrameInfo]) -> FrameInfo | None:
    """拍摄时间最接近序列中点（时间中位数）的帧；都没有时间时取列表中间的帧。"""
    if not frames:
        return None
    timed = [(t, f) for f in frames if (t := capture_seconds(f)) is not None]
    if not timed:
        return frames[len(frames) // 2]
    middle = float(np.median([t for t, _ in timed]))
    return min(timed, key=lambda item: abs(item[0] - middle))[1]
