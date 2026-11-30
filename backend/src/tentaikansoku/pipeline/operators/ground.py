"""stack_ground：固定机位的地景堆栈（algorithms.md §8.2）。

地景不随天球转动，各帧同一像素即同一景物：只取地景所在的行（地平线以下），全分辨率解码后
写入临时 zarr，再逐块合并。默认 κσ 裁剪可去掉车灯、手电等瞬时光。

三脚架微动、快门震动会让整幅画面平移零点几到几个像素：先在代理图上估计每帧地景相对中间帧的
平移（平移微对齐），超过阈值的帧在全分辨率解码后平移对齐。
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import numpy as np
import numpy.typing as npt
import zarr
from pydantic import BaseModel, Field
from zarr.codecs import BloscCodec

from tentaikansoku.core.align.translation import estimate_translation, highpass, shift_image
from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.hotpixels import HotPixelMap
from tentaikansoku.core.io import load_linear_u16
from tentaikansoku.core.stack.combine import StackMethod, resolve_method
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.alignment import FrameSelectionInput
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.frames import FrameIndex, FrameInfo, ProxyFrames, WhiteBalance
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.operators.stack import (
    Normalization,
    choose_tile_size,
    downscale,
    normalization_terms,
    stack_tile,
)
from tentaikansoku.pipeline.segmentation import SkyMask

_DECODE_BYTES_PER_PIXEL = 22  # 解码 + 平移副本，不重采样，比天空堆栈省（实测 + 余量）
_PREVIEW_LONG_EDGE = 2048
_MIN_SHIFT_PX = 0.3  # 小于此平移（全分辨率像素）不做，避免插值带来的轻微模糊
_MIN_RESPONSE = 0.3  # 相关系数低于此值：地景纹理不足或变化太大，平移不可信
_MAX_SHIFT_FRACTION = 0.05  # 超过画宽 5% 的平移视为相机被移动，不做微对齐
_MIN_GROUND_ROWS = 32  # 代理图上可用于估计的地景行数下限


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
    micro_align: bool = Field(
        True,
        title="平移微对齐",
        description="估计每帧地景相对中间帧的整体平移（三脚架微动、快门震动），超过 0.3 像素的帧"
        "先平移对齐再合并。地景纹理太少时自动跳过。",
        json_schema_extra={"x-ui": {"basic": True}},
    )


def ground_shift(
    item: tuple[str, str], *, reference: str, y0: int, y1: int
) -> tuple[str, float, float, float]:
    """计算进程中执行：代理图上估计一帧地景相对参考帧的平移（代理像素）。"""
    frame_id, proxy = item
    rgb = np.load(proxy, mmap_mode="r")[y0:y1]
    lum = (np.asarray(rgb, dtype=np.float32).mean(axis=2) / 65535.0).astype(np.float32)
    t = estimate_translation(np.load(reference), highpass(lum))
    return frame_id, t.dx, t.dy, t.response


def _ground_rows(mask: npt.NDArray[np.float32]) -> tuple[int, int] | None:
    """代理图上整行都是地景的最下方连续行段 ``[y0, y1)``；太少时返回 None。"""
    full = (mask <= 0.1).mean(axis=1) >= 0.95
    rows = np.flatnonzero(full)
    if rows.size == 0:
        return None
    y1 = int(rows[-1]) + 1
    y0 = y1
    while y0 > 0 and full[y0 - 1]:
        y0 -= 1
    return (y0, y1) if y1 - y0 >= _MIN_GROUND_ROWS else None


def _read_ground(
    item: tuple[int, str, float, float],
    *,
    store: str,
    top: int,
    chunk: int,
    white_balance: WhiteBalance,
    hot_pixels: HotPixelMap | None = None,
) -> None:
    """计算进程中执行：解码一帧（修复热像素），按需平移对齐，把地平线以下的行写入 zarr。

    ``item`` 为 ``(层号, 源文件, dx, dy)``，平移量为全分辨率像素（0 表示不平移）。
    """
    index, source, dx, dy = item
    image = load_linear_u16(Path(source), white_balance=white_balance, hot_pixels=hot_pixels)
    np.maximum(image, 1, out=image)  # 0 保留为「无效」
    if dx or dy:  # 只平移需要的行（上方多留出平移量的余量）
        start = max(0, top - math.ceil(abs(dy)) - 2)
        band = shift_image(image[start:], dx, dy)[top - start :]
    else:
        band = image[top:]
    arr = zarr.open_array(store, mode="r+")
    for y in range(0, band.shape[0], chunk):
        block = band[y : y + chunk]
        arr[index, y : y + block.shape[0]] = block
    workers.log("debug", "已读取地景", frame=Path(source).name, dx=round(dx, 2), dy=round(dy, 2))


class StackGroundOperator(Operator[GroundParams]):
    id: ClassVar[str] = "stack_ground"
    version: ClassVar[int] = 3  # M3：平移微对齐
    title: ClassVar[str] = "地景堆栈"
    description: ClassVar[str] = (
        "固定机位下地景静止，逐像素合并以降噪，并去除车灯等瞬时光。三脚架微动时先做平移微对齐。"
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
        reference = frames[len(frames) // 2].id
        shifts = (
            self._estimate_shifts(ctx, frames, proxies, mask, reference)
            if params.micro_align
            else {}
        )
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
                [(i, f.source, *shifts.get(f.id, (0.0, 0.0))) for i, f in enumerate(frames)],
                label="解码地景",
                max_parallel=parallel,
                store=str(store),
                top=top,
                chunk=tile,
                white_balance=proxies.settings.white_balance,
                hot_pixels=proxies.hot_pixel_map(),
            )
            ground_region = mask.load() <= 0.1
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
        ctx.log.info("地景堆栈完成", frames=n, method=method, shifted=len(shifts))
        return outputs

    def _estimate_shifts(
        self,
        ctx: OpContext,
        frames: list[FrameInfo],
        proxies: ProxyFrames,
        mask: SkyMask,
        reference: str,
    ) -> dict[str, tuple[float, float]]:
        """平移微对齐：每帧地景相对参考帧的平移（全分辨率像素），只返回需要平移的帧。"""
        band = _ground_rows(mask.load())
        by_id = {p.id: p for p in proxies.frames}
        if band is None or reference not in by_id:
            ctx.log.info("可用于估计的地景太少，跳过平移微对齐")
            return {}
        y0, y1 = band
        ref = by_id[reference]
        ref_rgb = np.load(proxies.path(ref.file), mmap_mode="r")[y0:y1]
        ref_lum = (np.asarray(ref_rgb, dtype=np.float32).mean(axis=2) / 65535.0).astype(np.float32)
        ref_file = ctx.workdir / "_ground_ref.npy"
        np.save(ref_file, highpass(ref_lum))
        try:
            results = ctx.map(
                ground_shift,
                [(f.id, str(proxies.path(by_id[f.id].file))) for f in frames if f.id in by_id],
                label="平移微对齐",
                reference=str(ref_file),
                y0=y0,
                y1=y1,
            )
        finally:
            ref_file.unlink(missing_ok=True)
        shifts: dict[str, tuple[float, float]] = {}
        largest = 0.0
        for frame_id, dx, dy, response in results:
            scale = by_id[frame_id].scale  # 代理宽 / 全分辨率宽
            fx, fy = dx / scale, dy / scale
            size = math.hypot(fx, fy)
            if response < _MIN_RESPONSE:
                ctx.log.debug("地景相关太弱，不做微对齐", frame_id=frame_id, response=response)
                continue
            if size > _MAX_SHIFT_FRACTION * mask.width:
                ctx.log.warning(
                    "地景平移过大（相机可能被移动），未做微对齐",
                    frame_id=frame_id,
                    shift_px=round(size, 1),
                )
                continue
            ctx.metric("ground_shift_px", size, frame_id=frame_id)
            largest = max(largest, size)
            if size >= _MIN_SHIFT_PX:
                shifts[frame_id] = (fx, fy)
        ctx.metric("ground_shift_max_px", largest)
        ctx.metric("ground_shifted_frames", len(shifts))
        if shifts:
            ctx.log.info("地景平移微对齐", frames=len(shifts), max_shift_px=round(largest, 2))
        return shifts
