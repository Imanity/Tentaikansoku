"""内置算子。新增算子后加入 :data:`BUILTIN_OPERATORS`。"""

from __future__ import annotations

from typing import Any

from tentaikansoku.pipeline.operator import Operator
from tentaikansoku.pipeline.operators.align import AlignOperator
from tentaikansoku.pipeline.operators.analyze import AnalyzeOperator
from tentaikansoku.pipeline.operators.compose import ComposeOperator
from tentaikansoku.pipeline.operators.decode import DecodeOperator
from tentaikansoku.pipeline.operators.demo import DemoGenerateOperator, DemoStackOperator
from tentaikansoku.pipeline.operators.export import ExportOperator
from tentaikansoku.pipeline.operators.ground import StackGroundOperator
from tentaikansoku.pipeline.operators.ingest import IngestOperator
from tentaikansoku.pipeline.operators.segment import SegmentOperator
from tentaikansoku.pipeline.operators.stack import StackSkyOperator

BUILTIN_OPERATORS: list[type[Operator[Any]]] = [
    IngestOperator,
    DecodeOperator,
    AnalyzeOperator,
    SegmentOperator,
    AlignOperator,
    StackSkyOperator,
    StackGroundOperator,
    ComposeOperator,
    ExportOperator,
    DemoGenerateOperator,
    DemoStackOperator,
]
