"""演示算子（M0）：用合成星场验证管线框架、任务、事件、日志与预览。

M1 起由真实算子（ingest / decode / analyze …）取代，演示模板保留用于开发调试。
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.stats import estimate_noise
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer, register_artifact
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.testing.synthetic import RenderOptions, SequenceSpec, sequence_frame


@register_artifact
class SyntheticFrames(Artifact):
    """合成帧序列：每帧一个 ``.npy``（(H, W) float32 线性）。"""

    kind: ClassVar[str] = "synthetic_frames"
    files: list[str]
    width: int
    height: int


# ------------------------------------------------------------------ demo_generate


class DemoGenerateParams(BaseModel):
    frames: int = Field(
        12,
        ge=2,
        le=64,
        title="帧数",
        description="生成的合成帧数量。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "slider"}},
    )
    rotation_deg: float = Field(
        0.0,
        ge=-2.0,
        le=2.0,
        title="每帧旋转（度）",
        description="模拟天球旋转。非 0 时平均叠加会拖尾，可改用 max 叠加生成星轨。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "slider", "step": 0.05}},
    )
    noise: float = Field(
        0.02,
        ge=0.0,
        le=0.2,
        title="读出噪声",
        description="每帧高斯读出噪声的标准差（满量程为 1）。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "slider", "step": 0.005}},
    )
    width: int = Field(960, ge=256, le=4096, title="宽度", description="帧宽度（像素）。")
    height: int = Field(640, ge=256, le=4096, title="高度", description="帧高度（像素）。")
    stars: int = Field(800, ge=10, le=20000, title="星点数", description="星场中的星点数量。")
    delay_ms: int = Field(
        120,
        ge=0,
        le=2000,
        title="每帧延迟（毫秒）",
        description="人为放慢处理以便观察进度与取消，仅用于演示。",
    )
    seed: int = Field(42, title="随机种子", description="相同种子生成相同的星场与噪声。")


def _generate_frame(index: int, *, out_dir: str, spec: dict[str, Any], delay_ms: int) -> str:
    """计算进程中执行：生成第 ``index`` 帧并写入 ``out_dir``，返回相对文件名。"""
    if delay_ms:
        time.sleep(delay_ms / 1000.0)
    frame, _ = sequence_frame(index, SequenceSpec.from_dict(spec))
    rel = f"frame_{index:04d}.npy"
    np.save(Path(out_dir) / rel, frame)
    workers.log("debug", "已生成合成帧", frame=index)
    return rel


class DemoGenerateOperator(Operator[DemoGenerateParams]):
    id: ClassVar[str] = "demo_generate"
    version: ClassVar[int] = 1
    title: ClassVar[str] = "生成合成序列"
    description: ClassVar[str] = "生成带噪声的合成星场序列（可模拟天球旋转），用于演示与测试。"
    params_model = DemoGenerateParams
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"frames": SyntheticFrames}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: DemoGenerateParams
    ) -> Mapping[str, Artifact]:
        spec = SequenceSpec(
            width=params.width,
            height=params.height,
            n_stars=params.stars,
            rotation_deg_per_frame=params.rotation_deg,
            seed=params.seed,
            render=RenderOptions(read_noise=params.noise),
        )
        ctx.log.info(
            "开始生成合成序列",
            frames=params.frames,
            size=f"{params.width}x{params.height}",
            rotation_deg=params.rotation_deg,
        )
        files = ctx.map(
            _generate_frame,
            list(range(params.frames)),
            label="生成合成帧",
            out_dir=str(ctx.workdir),
            spec=asdict(spec),
            delay_ms=params.delay_ms,
        )
        first = np.load(ctx.workdir / files[0])
        ctx.preview("first_frame", auto_stretch(first))
        ctx.metric("noise_single", estimate_noise(first))
        ctx.log.info("合成序列生成完成", frames=len(files))
        return {"frames": SyntheticFrames(files=files, width=params.width, height=params.height)}


# ------------------------------------------------------------------ demo_stack

StackMethod = Literal["mean", "median", "max"]


def _combine(stack: npt.NDArray[np.float32], method: StackMethod) -> npt.NDArray[np.float32]:
    match method:
        case "mean":
            return stack.mean(axis=0, dtype=np.float32)
        case "median":
            return np.median(stack, axis=0).astype(np.float32)
        case "max":
            return stack.max(axis=0)


class DemoStackParams(BaseModel):
    method: StackMethod = Field(
        "mean",
        title="合并方式",
        description="mean 平均（降噪最强）、median 中值（抗异常）、max 最大值（星轨）。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "select"}},
    )
    delay_ms: int = Field(
        60,
        ge=0,
        le=2000,
        title="每帧延迟（毫秒）",
        description="人为放慢处理以便观察进度与取消，仅用于演示。",
    )


class DemoStackOperator(Operator[DemoStackParams]):
    id: ClassVar[str] = "demo_stack"
    version: ClassVar[int] = 1
    title: ClassVar[str] = "叠加"
    description: ClassVar[str] = "把合成序列逐像素合并为一张图（不做对齐）。"
    params_model = DemoStackParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {"frames": SyntheticFrames}
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: DemoStackParams
    ) -> Mapping[str, Artifact]:
        frames = get_input(inputs, "frames", SyntheticFrames)
        n = len(frames.files)
        stack = np.empty((n, frames.height, frames.width), dtype=np.float32)
        for i, rel in enumerate(frames.files):
            ctx.check_cancelled()
            stack[i] = np.load(frames.path(rel))
            if params.delay_ms:
                time.sleep(params.delay_ms / 1000.0)
            ctx.progress(i + 1, n, "读取帧")

        ctx.log.info("开始合并", method=params.method, frames=n)
        result = _combine(stack, params.method)

        noise_single = estimate_noise(stack[0])
        noise_stacked = estimate_noise(result)
        gain = noise_single / max(noise_stacked, 1e-12)
        ctx.metric("noise_single", noise_single)
        ctx.metric("noise_stacked", noise_stacked)
        ctx.metric("snr_gain", gain)
        ctx.log.info("合并完成", method=params.method, snr_gain=round(gain, 2))

        np.save(ctx.workdir / "result.npy", result)
        ctx.preview("result", auto_stretch(result))
        return {
            "image": ImageLayer(
                file="result.npy", width=frames.width, height=frames.height, channels=1
            )
        }
