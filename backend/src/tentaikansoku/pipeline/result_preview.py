"""结果草稿预览的临时项目输入：引用已提交缓存，不改变项目正式设置。"""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer, register_artifact
from tentaikansoku.pipeline.halpha import HalphaEnhancement
from tentaikansoku.pipeline.meteors import MeteorLayer
from tentaikansoku.pipeline.segmentation import SkyMask
from tentaikansoku.storage.project_file import MeteorEdit


@register_artifact
class PreviewImageInput(Artifact):
    kind: ClassVar[str] = "preview_image_input"
    cache_key: str
    image: ImageLayer

    def resolve(self) -> ImageLayer:
        return self.image.model_copy().bind(self.path(self.cache_key))


@register_artifact
class PreviewMaskInput(Artifact):
    kind: ClassVar[str] = "preview_mask_input"
    cache_key: str
    mask: SkyMask

    def resolve(self) -> SkyMask:
        return self.mask.model_copy().bind(self.path(self.cache_key))


@register_artifact
class PreviewMeteorsInput(Artifact):
    kind: ClassVar[str] = "preview_meteors_input"
    cache_key: str
    layer: MeteorLayer

    def resolve(self) -> MeteorLayer:
        return self.layer.model_copy().bind(self.path(self.cache_key))


@register_artifact
class ResultDraftInput(Artifact):
    kind: ClassVar[str] = "result_draft_input"
    edits: dict[str, MeteorEdit] = Field(default_factory=dict)
    candidate: str | None = None


@register_artifact
class PreviewStarStats(Artifact):
    kind: ClassVar[str] = "preview_star_stats"
    beta: float
    threshold: float | None = None
    size: int


@register_artifact
class PreviewRegion(Artifact):
    kind: ClassVar[str] = "result_preview_region"
    x: int
    y: int
    width: int
    height: int


@register_artifact
class PreviewHalphaInput(Artifact):
    kind: ClassVar[str] = "preview_halpha_input"
    cache_key: str
    layer: HalphaEnhancement
    strength: float

    def resolve(self) -> HalphaEnhancement:
        return self.layer.model_copy().bind(self.path(self.cache_key))
