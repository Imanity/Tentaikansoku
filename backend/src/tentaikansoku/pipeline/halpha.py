"""外部 Hα 的结构化输入、物理投影与无强度增强层。"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, Field

from tentaikansoku.pipeline.artifacts import Artifact, register_artifact
from tentaikansoku.pipeline.frames import SourceFile
from tentaikansoku.storage.project_file import ExclusionStroke

SURVEY_URL = "https://lambda.gsfc.nasa.gov/product/foreground/fg_halpha_info.html"
LICENSE_URL = "https://amundsen.swarthmore.edu/ack.html"
SURVEY_FILES = ("Halpha_map.fits", "Halpha_error.fits", "Halpha_mask.fits")


@register_artifact
class HalphaSurveyInput(Artifact):
    kind: ClassVar[str] = "halpha_survey_input"
    files: list[SourceFile] = Field(default_factory=list)
    source: str = "Finkbeiner v1.1 (WHAM / VTSS / SHASSA), 6 arcmin FWHM"
    url: str = SURVEY_URL
    license_url: str = LICENSE_URL


@register_artifact
class HalphaRegionsInput(Artifact):
    kind: ClassVar[str] = "halpha_regions_input"
    clear_above: float = 0.65
    strokes: list[ExclusionStroke] = Field(default_factory=list)


@register_artifact
class HalphaEnhancement(Artifact):
    """(H,W) float32 RGB 线性亮度尺度，应用时乘强度与固定显示配色。"""

    kind: ClassVar[str] = "halpha_enhancement"
    file: str
    width: int
    height: int
    baseline: float
    normalizer: float
    rgb_scale: float
    source_hashes: dict[str, str] = Field(default_factory=dict)
    strength: float = 1.0
    provenance_file: str = "provenance.json"


class FrozenArtifact(BaseModel):
    key: str
    kind: str
    data: dict[str, Any]


@register_artifact
class HalphaSnapshotInput(Artifact):
    kind: ClassVar[str] = "halpha_snapshot_input"
    artifacts: dict[str, FrozenArtifact]
