"""独立恒星通量诊断的结构化结果；不参与天空合成。"""

from typing import ClassVar

from pydantic import BaseModel, Field

from tentaikansoku.core.panorama_gain import ApertureRejections, GainFit
from tentaikansoku.pipeline.artifacts import Artifact, register_artifact


class PanoramaGainReport(BaseModel):
    fit: GainFit
    anchor: str = ""
    aperture_radii: tuple[float, float, float, float] = (6, 10, 14, 20)
    isolation_pixels: float = 22
    photometry_method: str = "ring_median"
    growth_filter: str = "fixed_span"
    frame_ids: list[str]
    candidates: list[int]
    measured: list[int]
    rejections: list[ApertureRejections] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)
    applied: bool = False


@register_artifact
class PanoramaGainDiagnostic(Artifact):
    kind: ClassVar[str] = "panorama_gain_diagnostic"
    report: PanoramaGainReport
