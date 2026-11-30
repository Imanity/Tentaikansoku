"""stack_ground：固定机位的地景堆栈（algorithms.md §8.2）。

地景不随天球转动，各帧同一像素即同一景物，无需对齐：只取地景所在的行（地平线以下），
全分辨率解码后直接写入临时 zarr，再逐块合并。默认 κσ 裁剪可去掉车灯、手电等瞬时光。
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import numpy as np
import zarr
from pydantic import BaseModel, Field
from zarr.codecs import BloscCodec

from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.hotpixels import HotPixelMap
from tentaikansoku.core.io import load_linear_u16
from tentaikansoku.core.stack.combine import StackMethod, resolve_method
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.alignment import FrameSelectionInput
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.frames import FrameIndex, ProxyFrames, WhiteBalance
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.operators.stack import (
    Normalization,
    choose_tile_size,
    downscale,
    normalization_terms,
    stack_tile,
)
from tentaikansoku.pipeline.segmentation import SkyMask

_DECODE_BYTES_PER_PIXEL = 16  # 只解码不重采样，比天空堆栈省（实测 + 余量）
_PREVIEW_LONG_EDGE = 2048


class GroundParams(BaseModel):
    method: StackMethod = Field(
        "auto",
        title="合并方式",
        description="与天空堆栈相同；帧数较多时用 σ 裁剪，可去掉车灯、手电等瞬时光。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "select"}},
    )
    kappa: float = Field(
        2.5,
        ge=1.0,
        le=5.0,
        title="裁剪阈值 κ",
        description="σ 裁剪时偏离中值超过 κ 倍标准差的样本被剔除。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 0.1}},
    )
    normalization: Normalization = Field(
        "none",
        title="归一化",
        description="地景一般无需归一化（none）；光照随时间变化明显时可选 additive。",
    )
    tile_size: int = Field(
        0, ge=0, le=2048, title="分块大小", description="合并阶段每块的边长；0 表示自动。"
    )


def _read_ground(
    item: tuple[int, str],
    *,
    store: str,
    top: int,
    chunk: int,
    white_balance: WhiteBalance,
    hot_pixels: HotPixelMap | None = None,
) -> None:
    """计算进程中执行：解码一帧（修复热像素），把地平线以下的行写入 zarr 的第 ``index`` 层。"""
    index, source = item
    image = load_linear_u16(Path(source), white_balance=white_balance, hot_pixels=hot_pixels)
    arr = zarr.open_array(store, mode="r+")
    rows = image.shape[0] - top
    for y in range(0, rows, chunk):
        block = image[top + y : top + min(rows, y + chunk)]
        arr[index, y : y + block.shape[0]] = np.maximum(block, 1)  # 0 保留为「无效」
    workers.log("debug", "已读取地景", frame=Path(source).name)


class StackGroundOperator(Operator[GroundParams]):
    id: ClassVar[str] = "stack_ground"
    version: ClassVar[int] = 2  # 解码时修复热像素（地景不对齐，σ 裁剪去不掉）
    title: ClassVar[str] = "地景堆栈"
    description: ClassVar[str] = (
        "固定机位下地景静止，直接逐像素合并（不对齐）以降噪，并去除车灯等瞬时光。"
        "只处理地平线以下的部分；没有地景时跳过。"
    )
    params_model = GroundParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "frames": FrameIndex,
        "proxies": ProxyFrames,
        "mask": SkyMask,
        "selection": FrameSelectionInput,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer, "coverage": ImageLayer}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: GroundParams
    ) -> Mapping[str, Artifact]:
        index = get_input(inputs, "frames", FrameIndex)
        proxies = get_input(inputs, "proxies", ProxyFrames)
        mask = get_input(inputs, "mask", SkyMask)
        selection = get_input(inputs, "selection", FrameSelectionInput)
        excluded = set(selection.excluded)
        frames = [f for f in index.frames if f.id not in excluded]
        if not frames:
            raise ValueError("没有可堆栈的帧")
        width, height = mask.width, mask.height
        top = mask.ground_top()
        result_path = ctx.workdir / "result.npy"
        coverage_path = ctx.workdir / "coverage.npy"
        np.lib.format.open_memmap(
            result_path, mode="w+", dtype=np.float32, shape=(height, width, 3)
        ).flush()
        np.lib.format.open_memmap(
            coverage_path, mode="w+", dtype=np.uint16, shape=(height, width)
        ).flush()
        outputs = {
            "image": ImageLayer(file="result.npy", width=width, height=height, channels=3),
            "coverage": ImageLayer(file="coverage.npy", width=width, height=height, channels=1),
        }
        if top >= height:
            ctx.log.info("没有地景，跳过地景堆栈")
            return outputs

        n = len(frames)
        rows = height - top
        method = resolve_method(params.method, n)
        tile = choose_tile_size(params.tile_size, ctx, n)
        parallel = max(1, int(ctx.memory_budget // (width * height * _DECODE_BYTES_PER_PIXEL)))
        ctx.log.info("开始地景堆栈", frames=n, method=method, rows=f"{top}–{height}", tile=tile)
        store = ctx.workdir / "_ground.zarr"
        zarr.create_array(
            store=str(store),
            shape=(n, rows, width, 3),
            chunks=(1, tile, tile, 3),
            dtype="uint16",
            fill_value=0,
            compressors=[BloscCodec(cname="zstd", clevel=1, shuffle="bitshuffle")],
        )
        try:
            ctx.map(
                _read_ground,
                [(i, f.source) for i, f in enumerate(frames)],
                label="解码地景",
                max_parallel=parallel,
                store=str(store),
                top=top,
                chunk=tile,
                white_balance=proxies.settings.white_balance,
                hot_pixels=proxies.hot_pixel_map(),
            )
            ground_region = mask.load() <= 0.1
            reference = frames[len(frames) // 2].id
            scales, offsets = normalization_terms(
                proxies, [f.id for f in frames], reference, params.normalization, ground_region
            )
            tiles = [
                (y, min(rows, y + tile), x, min(width, x + tile))
                for y in range(0, rows, tile)
                for x in range(0, width, tile)
            ]
            ctx.map(
                stack_tile,
                tiles,
                label="合并地景",
                store=str(store),
                scales=scales,
                offsets=offsets,
                method=method,
                kappa=params.kappa,
                result_path=str(result_path),
                coverage_path=str(coverage_path),
                row_offset=top,
            )
        finally:
            shutil.rmtree(store, ignore_errors=True)

        result = np.load(result_path, mmap_mode="r")
        ground_view = np.asarray(result[top:], dtype=np.float32)
        ctx.preview("ground", auto_stretch(downscale(ground_view, _PREVIEW_LONG_EDGE)))
        ctx.metric("frames_stacked", n)
        ctx.log.info("地景堆栈完成", frames=n, method=method)
        return outputs
