"""算子（Operator）基类与运行时上下文协议。

新增一个处理步骤的套路：

1. 在 ``core/`` 写纯函数（numpy 进 numpy 出）；
2. 在 ``pipeline/operators/`` 定义参数模型与算子类，薄封装 core；
3. 加入 ``operators.BUILTIN_OPERATORS`` 与相应模板。

改变算子计算结果时必须递增 ``version``，使旧缓存失效（AGENTS.md 铁律 4）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol, cast

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel

from tentaikansoku.pipeline.artifacts import Artifact

Scale = Literal["proxy", "full"]
"""处理分辨率级别：``proxy`` 代理分辨率用于交互预览，``full`` 用于最终渲染。"""

LogLevel = Literal["debug", "info", "warning", "error"]


class Cancelled(Exception):  # noqa: N818 —— 语义是「已取消」信号而非错误
    """任务被用户取消。算子不应捕获它。"""


class StepLogger(Protocol):
    """算子使用的结构化日志接口：``ctx.log.info("消息", frame=3, rms=0.2)``。"""

    def debug(self, msg: str, **data: Any) -> None: ...
    def info(self, msg: str, **data: Any) -> None: ...
    def warning(self, msg: str, **data: Any) -> None: ...
    def error(self, msg: str, **data: Any) -> None: ...


class OpContext(Protocol):
    """算子运行时能力。由执行器提供，算子只通过它与外界交互。"""

    @property
    def step_id(self) -> str: ...
    @property
    def scale(self) -> Scale: ...
    @property
    def workdir(self) -> Path:
        """本次运行的产物目录；输出文件写到这里，成功后整体提交进缓存。"""
        ...

    @property
    def log(self) -> StepLogger: ...

    @property
    def parallelism(self) -> int:
        """可同时运行的计算进程数（串行模式为 1）。"""
        ...

    @property
    def memory_budget(self) -> int:
        """结合用户预算与整机可用 RAM 的数组预算（字节）；不是总进程 RSS 上限。"""
        ...

    def release_workers(self) -> None:
        """释放空闲工作进程及其 CUDA context；其他项目忙时延后，不打断在途任务。"""
        ...

    def progress(
        self, current: int, total: int, message: str = "", *, fraction: float | None = None
    ) -> None:
        """上报进度（内部节流，可频繁调用）。"""
        ...

    def metric(self, name: str, value: float, *, frame_id: str | None = None) -> None:
        """上报机器可读指标（供图表与 AI 使用）。"""
        ...

    def preview(self, name: str, image: npt.NDArray[np.uint8]) -> None:
        """发布预览图：``(H, W)`` 灰度或 ``(H, W, 3)`` RGB 的 uint8 数组。"""
        ...

    def check_cancelled(self) -> None:
        """若任务已被取消则抛出 :class:`Cancelled`。长循环中应定期调用。"""
        ...

    def request_review(self, reason: str) -> None:
        """结果可能不可靠，请求人工审核（一键处理按暂停策略决定是否停下，product.md §6）。

        只对 ``reviewable = True`` 的算子生效。``reason`` 直接显示给用户：说明问题与建议操作。
        """
        ...

    def map[T, R](
        self,
        fn: Callable[..., R],
        items: Sequence[T],
        *,
        label: str,
        max_parallel: int | None = None,
        on_result: Callable[[int, R], None] | None = None,
        progress_range: tuple[float, float] | None = None,
        in_process: bool = False,
        **kwargs: Any,
    ) -> list[R]:
        """并行执行 ``fn(item, **kwargs)``，按输入顺序返回结果，自动上报进度并响应取消。

        ``fn`` 必须是模块级函数，参数与返回值可 pickle；大数组请经文件传递。
        ``max_parallel`` 限制同时在途的任务数（单任务内存大时用它控制峰值）。
        ``on_result(序号, 结果)`` 在主进程中、每完成一项时调用（完成顺序），可用于渐进预览。
        ``in_process`` 在 JobManager 的任务线程中逐项执行，供 GPU 共用单一 CUDA context；
        仍按项上报进度、检查取消和传递日志，不阻塞 API 线程。
        工作函数内可用 :func:`tentaikansoku.pipeline.workers.log` 记录日志。
        """
        ...


class Operator[P: BaseModel](ABC):
    """处理单元基类。子类以类属性声明元信息，以 :meth:`run` 实现处理。"""

    id: ClassVar[str]
    version: ClassVar[int]
    title: ClassVar[str]
    description: ClassVar[str] = ""
    params_model: ClassVar[type[BaseModel]]
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {}
    optional_inputs: ClassVar[frozenset[str]] = frozenset()
    """``inputs`` 中模板可以不接的输入（如跟踪模式才用到的地景帧）。

    算子用 :func:`get_optional_input` 取，没有接时为 ``None``。
    """
    outputs: ClassVar[Mapping[str, type[Artifact]]]
    reviewable: ClassVar[bool] = False
    """可审核步骤：一键处理的暂停策略为「总是」时在此暂停；「智能」时仅在请求审核时暂停。"""

    @abstractmethod
    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: P
    ) -> Mapping[str, Artifact]:
        """执行处理，返回与 ``outputs`` 声明一致的产物。"""

    @classmethod
    def parse_params(cls, raw: Mapping[str, Any]) -> P:
        """校验并构造参数对象（缺省字段使用默认值）。"""
        return cast(P, cls.params_model.model_validate(dict(raw)))


def get_optional_input[A: Artifact](
    inputs: Mapping[str, Artifact], name: str, typ: type[A]
) -> A | None:
    """取出可选输入；模板没有接这个输入时返回 ``None``。"""
    if name not in inputs:
        return None
    return get_input(inputs, name, typ)


def get_input[A: Artifact](inputs: Mapping[str, Artifact], name: str, typ: type[A]) -> A:
    """取出指定名称的输入产物并检查类型。"""
    artifact = inputs[name]
    if not isinstance(artifact, typ):
        raise TypeError(f"输入 {name} 应为 {typ.__name__}，实际为 {type(artifact).__name__}")
    return artifact
