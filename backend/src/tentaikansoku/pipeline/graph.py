"""管线模板与 DAG。

模板按顺序列出步骤，每个步骤只能引用**排在它之前**的步骤的输出，
因此模板顺序天然就是一个拓扑序，不会出现环。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from tentaikansoku.pipeline.cache import compute_cache_key, output_ref
from tentaikansoku.pipeline.operator import Scale
from tentaikansoku.pipeline.registry import OperatorClass, OperatorRegistry, UnknownOperatorError


class GraphError(ValueError):
    """模板或参数不合法。"""


class StepSpec(BaseModel):
    """模板中的一个步骤。"""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    operator: str
    inputs: dict[str, str] = Field(default_factory=dict, description="输入名 → '上游步骤ID.输出名'")


class PipelineTemplate(BaseModel):
    """场景模板：fixed / tracking / panorama / startrail……"""

    id: str
    title: str
    description: str = ""
    steps: list[StepSpec]


@dataclass(frozen=True)
class InputRef:
    step: str
    output: str


@dataclass(frozen=True)
class GraphNode:
    id: str
    operator: OperatorClass
    params: BaseModel
    inputs: Mapping[str, InputRef]


class Graph:
    """项目实例化后的 DAG：模板 + 参数覆盖。"""

    def __init__(self, template: PipelineTemplate, nodes: dict[str, GraphNode], order: list[str]):
        self.template = template
        self.nodes = nodes
        self.order = order

    @classmethod
    def build(
        cls,
        template: PipelineTemplate,
        overrides: Mapping[str, Mapping[str, Any]],
        registry: OperatorRegistry,
    ) -> Graph:
        nodes: dict[str, GraphNode] = {}
        order: list[str] = []
        for spec in template.steps:
            if spec.id in nodes:
                raise GraphError(f"步骤 ID 重复：{spec.id}")
            try:
                op = registry.get(spec.operator)
            except UnknownOperatorError:
                raise GraphError(f"步骤 {spec.id} 引用了未知算子 {spec.operator}") from None

            expected, given = set(op.inputs), set(spec.inputs)
            if expected != given:
                raise GraphError(
                    f"步骤 {spec.id} 的输入不匹配："
                    f"算子需要 {sorted(expected)}，模板给出 {sorted(given)}"
                )
            refs: dict[str, InputRef] = {}
            for name, raw_ref in spec.inputs.items():
                ref = _parse_ref(spec.id, raw_ref)
                upstream = nodes.get(ref.step)
                if upstream is None:
                    raise GraphError(f"步骤 {spec.id} 引用了尚未定义的步骤 {ref.step}")
                produced = upstream.operator.outputs.get(ref.output)
                if produced is None:
                    raise GraphError(f"步骤 {ref.step} 没有输出 {ref.output}")
                if not issubclass(produced, op.inputs[name]):
                    raise GraphError(
                        f"步骤 {spec.id} 输入 {name} 需要 {op.inputs[name].__name__}，"
                        f"上游提供 {produced.__name__}"
                    )
                refs[name] = ref

            try:
                params = op.parse_params(overrides.get(spec.id, {}))
            except ValidationError as exc:
                raise GraphError(f"步骤 {spec.id} 参数不合法：{exc}") from exc
            nodes[spec.id] = GraphNode(id=spec.id, operator=op, params=params, inputs=refs)
            order.append(spec.id)
        return cls(template, nodes, order)

    def plan(self, target: str) -> list[str]:
        """运行到 ``target`` 需要执行的步骤（含祖先），按拓扑序排列。"""
        if target not in self.nodes:
            raise GraphError(f"未知步骤：{target}")
        needed: set[str] = set()
        stack = [target]
        while stack:
            step = stack.pop()
            if step in needed:
                continue
            needed.add(step)
            stack.extend(ref.step for ref in self.nodes[step].inputs.values())
        return [s for s in self.order if s in needed]

    def upstream(self, step: str) -> list[str]:
        """直接上游步骤（去重，保持拓扑序）。"""
        direct = {ref.step for ref in self.nodes[step].inputs.values()}
        return [s for s in self.order if s in direct]

    def cache_keys(self, scale: Scale) -> dict[str, str]:
        """静态计算全部步骤的缓存键（不需要运行）。"""
        keys: dict[str, str] = {}
        for step in self.order:
            node = self.nodes[step]
            keys[step] = compute_cache_key(
                op_id=node.operator.id,
                op_version=node.operator.version,
                params=node.params.model_dump(mode="json"),
                inputs={
                    name: output_ref(keys[ref.step], ref.output)
                    for name, ref in node.inputs.items()
                },
                scale=scale,
            )
        return keys

    @property
    def last_step(self) -> str:
        return self.order[-1]


def _parse_ref(step_id: str, raw: str) -> InputRef:
    upstream, sep, output = raw.partition(".")
    if not sep or not upstream or not output:
        raise GraphError(f"步骤 {step_id} 的输入引用格式应为 '步骤ID.输出名'，得到 {raw!r}")
    return InputRef(step=upstream, output=output)
