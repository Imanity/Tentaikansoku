"""内置算子。新增算子后加入 :data:`BUILTIN_OPERATORS`。"""

from __future__ import annotations

from typing import Any

from tentaikansoku.pipeline.operator import Operator
from tentaikansoku.pipeline.operators.align import AlignOperator
from tentaikansoku.pipeline.operators.analyze import AnalyzeOperator
from tentaikansoku.pipeline.operators.calibrate import CalibrateOperator
from tentaikansoku.pipeline.operators.compose import ComposeOperator
from tentaikansoku.pipeline.operators.decode import DecodeOperator
from tentaikansoku.pipeline.operators.demo import DemoGenerateOperator, DemoStackOperator
from tentaikansoku.pipeline.operators.export import ExportOperator
from tentaikansoku.pipeline.operators.gradient import GradientRemoveOperator
from tentaikansoku.pipeline.operators.ground import StackGroundOperator
from tentaikansoku.pipeline.operators.halpha import (
    HalphaApply,
    HalphaCompare,
    HalphaExport,
    HalphaLayer,
    HalphaProject,
    HalphaSnapshot,
    HalphaSolve,
)
from tentaikansoku.pipeline.operators.ingest import IngestOperator
from tentaikansoku.pipeline.operators.meteor_detect import MeteorDetectOperator
from tentaikansoku.pipeline.operators.meteor_extract import MeteorExtractOperator
from tentaikansoku.pipeline.operators.meteor_paste import MeteorPasteOperator
from tentaikansoku.pipeline.operators.panorama import (
    PanoramaExportOperator,
    PanoramaGeometryOperator,
    PanoramaRenderOperator,
    SkyPanoramaOperator,
)
from tentaikansoku.pipeline.operators.panorama_gain import PanoramaGainDiagnosticOperator
from tentaikansoku.pipeline.operators.panorama_photometry import PanoramaPhotometryOperator
from tentaikansoku.pipeline.operators.result_preview import (
    ResultPreviewOperator,
    ResultStatsOperator,
)
from tentaikansoku.pipeline.operators.scenario import ScenarioOperator
from tentaikansoku.pipeline.operators.segment import SegmentOperator
from tentaikansoku.pipeline.operators.stack import StackSkyOperator
from tentaikansoku.pipeline.operators.star_reduce import StarReduceOperator

BUILTIN_OPERATORS: list[type[Operator[Any]]] = [
    PanoramaGainDiagnosticOperator,
    PanoramaGeometryOperator,
    PanoramaPhotometryOperator,
    SkyPanoramaOperator,
    PanoramaRenderOperator,
    PanoramaExportOperator,
    HalphaSolve,
    HalphaProject,
    HalphaLayer,
    HalphaApply,
    HalphaExport,
    HalphaSnapshot,
    HalphaCompare,
    IngestOperator,
    CalibrateOperator,
    DecodeOperator,
    AnalyzeOperator,
    ScenarioOperator,
    SegmentOperator,
    AlignOperator,
    MeteorDetectOperator,
    StackSkyOperator,
    StackGroundOperator,
    ComposeOperator,
    GradientRemoveOperator,
    StarReduceOperator,
    MeteorExtractOperator,
    MeteorPasteOperator,
    ResultStatsOperator,
    ResultPreviewOperator,
    ExportOperator,
    DemoGenerateOperator,
    DemoStackOperator,
]
