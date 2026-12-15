"""天空全景的结构化快照、天球几何与缓存产物。"""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, Field, field_validator

from tentaikansoku.core.panorama import SphereBounds
from tentaikansoku.core.panorama_validation import RegionalBackgroundReport
from tentaikansoku.pipeline.alignment import CameraSpec, TransformSpec
from tentaikansoku.pipeline.artifacts import Artifact, artifact_type, register_artifact
from tentaikansoku.pipeline.frames import FrameInfo, ProxyFrames
from tentaikansoku.storage.panorama import PanoramaView


class FrozenPanoramaArtifact(BaseModel):
    key: str
    kind: str
    data: dict[str, object]


@register_artifact
class PanoramaSources(Artifact):
    kind: ClassVar[str] = "panorama_sources"
    frames: FrozenPanoramaArtifact
    proxies: FrozenPanoramaArtifact
    analysis: FrozenPanoramaArtifact
    mask: FrozenPanoramaArtifact
    excluded: list[str] = Field(default_factory=list)

    def resolve(self, name: str) -> Artifact:
        """从不可变缓存快照读取输入；根目录只绑定在运行时。"""
        frozen: FrozenPanoramaArtifact = getattr(self, name)
        return artifact_type(frozen.kind).model_validate(frozen.data).bind(self.path(frozen.key))


class PanoramaFrame(BaseModel):
    frame: FrameInfo
    rotation: TransformSpec
    seconds: float
    quality: float = 0

    @field_validator("rotation", mode="before")
    @classmethod
    def legacy_rotation(cls, value: object) -> object:
        """兼容首版开发期间保存的旋转列表，统一转为TransformSpec。"""
        return {"model": "rotation3d", "matrix": value} if isinstance(value, list) else value


class SphericalExtent(BaseModel):
    longitude: float
    latitude: float
    longitude_span: float
    latitude_span: float

    def to_core(self) -> SphereBounds:
        return SphereBounds(**self.model_dump())


@register_artifact
class PanoramaGeometry(Artifact):
    kind: ClassVar[str] = "panorama_geometry"
    camera: CameraSpec
    frames: list[PanoramaFrame]
    anchor: str
    epoch: float
    axis_rate: list[float]
    rms_px: float
    matched_edges: int
    skipped: list[str] = Field(default_factory=list)


class SharedBackgroundValidation(BaseModel):
    constant_valid: bool = False
    constant_error: float = 0
    constant_chroma: float = 0
    spatial_error: float = 0
    spatial_reason: str | None = None
    chosen_chroma: float | None = None
    regional: RegionalBackgroundReport | None = None
    regional_model: str | None = None


@register_artifact
class PanoramaPhotometry(Artifact):
    kind: ClassVar[str] = "panorama_photometry"
    frame_ids: list[str]
    offsets: list[list[float]]
    connected: list[str] = Field(default_factory=list)
    applied: bool = False
    validation_before: float = 0
    validation_after: float = 0
    samples: int = 0
    shadow_limited_frames: int = 0
    model: str = "offset"
    coefficients: list[list[list[float]]] = Field(default_factory=list)
    floors: list[list[float]] = Field(default_factory=list)
    spatial_fallback: bool = False
    shared_coefficients: list[list[float]] = Field(default_factory=list)
    shared_fallback: bool = False
    shared_reason: str | None = None
    shared_rank: int = 0
    shared_constraint_refined: bool = False
    shared_candidate_peak: float = 0
    shared_peak: float = 0
    pedestal: float = Field(0, ge=0, le=0.2)
    output_scale: float = Field(1, gt=0, le=1)
    shared_validation: SharedBackgroundValidation | None = None


class PanoramaSeamStats(BaseModel):
    total_pairs: int = 0
    pairs: int = 0
    changed_pairs: int = 0
    limited_pairs: int = 0
    changed_fraction: float = 0
    energy_before: float = 0
    energy_after: float = 0


@register_artifact
class SkyPanorama(Artifact):
    kind: ClassVar[str] = "sky_panorama"
    file: str = "sky.npy"
    coverage_file: str = "coverage.npy"
    source_file: str = "source.npy"
    width: int
    height: int
    extent: SphericalExtent
    geometry: PanoramaGeometry
    proxies: ProxyFrames
    mask_file: str = "mask.npy"
    max_frames: int
    fusion: str
    used_frames: list[str]
    valid_fraction: float
    photometry: PanoramaPhotometry | None = None
    seam: PanoramaSeamStats | None = None


@register_artifact
class PanoramaRenderInput(Artifact):
    kind: ClassVar[str] = "panorama_render_input"
    atlas_key: str
    atlas: SkyPanorama
    view: PanoramaView

    def resolve(self) -> SkyPanorama:
        """绑定本次取景引用的天空缓存。"""
        return self.atlas.bind(self.path(self.atlas_key))


@register_artifact
class PanoramaRender(Artifact):
    kind: ClassVar[str] = "panorama_render"
    file: str = "view.npy"
    alpha_file: str = "alpha.npy"
    width: int
    height: int
    view: PanoramaView
    valid_fraction: float
