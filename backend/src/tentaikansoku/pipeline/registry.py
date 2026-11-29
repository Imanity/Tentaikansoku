"""算子注册表。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from tentaikansoku.pipeline.operator import Operator

OperatorClass = type[Operator[Any]]


class UnknownOperatorError(KeyError):
    """引用了未注册的算子。"""


class OperatorRegistry:
    """算子 ID → 算子类。由服务层显式构建，避免全局可变状态。"""

    def __init__(self) -> None:
        self._ops: dict[str, OperatorClass] = {}

    def register(self, op: OperatorClass) -> OperatorClass:
        for attr in ("id", "version", "title", "params_model", "outputs"):
            if not hasattr(op, attr):
                raise TypeError(f"算子 {op.__name__} 缺少类属性 {attr}")
        if not issubclass(op.params_model, BaseModel):
            raise TypeError(f"算子 {op.id} 的 params_model 必须是 Pydantic 模型")
        if op.id in self._ops and self._ops[op.id] is not op:
            raise ValueError(f"算子 ID 重复：{op.id}")
        self._ops[op.id] = op
        return op

    def get(self, op_id: str) -> OperatorClass:
        try:
            return self._ops[op_id]
        except KeyError:
            raise UnknownOperatorError(op_id) from None

    def all(self) -> list[OperatorClass]:
        return sorted(self._ops.values(), key=lambda op: op.id)

    def __contains__(self, op_id: object) -> bool:
        return op_id in self._ops


def build_default_registry() -> OperatorRegistry:
    """注册全部内置算子。"""
    from tentaikansoku.pipeline.operators import BUILTIN_OPERATORS  # 延迟导入，保持包轻量

    registry = OperatorRegistry()
    for op in BUILTIN_OPERATORS:
        registry.register(op)
    return registry
