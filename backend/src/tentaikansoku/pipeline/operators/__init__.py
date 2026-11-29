"""内置算子。新增算子后加入 :data:`BUILTIN_OPERATORS`。"""

from __future__ import annotations

from typing import Any

from tentaikansoku.pipeline.operator import Operator
from tentaikansoku.pipeline.operators.analyze import AnalyzeOperator
from tentaikansoku.pipeline.operators.decode import DecodeOperator
from tentaikansoku.pipeline.operators.demo import DemoGenerateOperator, DemoStackOperator
from tentaikansoku.pipeline.operators.ingest import IngestOperator

BUILTIN_OPERATORS: list[type[Operator[Any]]] = [
    IngestOperator,
    DecodeOperator,
    AnalyzeOperator,
    DemoGenerateOperator,
    DemoStackOperator,
]
