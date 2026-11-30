"""stack_sky：对齐后的天空堆栈，分块执行（algorithms.md §8，ADR-0006）。

两个阶段：
1. **重采样**（逐帧并行）：全分辨率解码 → 按变换重采样到基准帧 → 写入临时 zarr
   （块 ``(1, T, T, 3)``，uint16，0 表示无效）。同时解码的帧数按内存预算限制。
2. **合并**（逐块并行）：每块读取全部帧的同一区域 ``(N, T, T, 3)`` → 归一化 → 合并 →
   写入结果 memmap。块大小 ``T`` 由内存预算与帧数反推。

临时 zarr 在步骤结束前删除，不进入缓存。M2 尚无天空蒙版，地景会因对齐天空而模糊（M3 解决）。
"""

from __future__ import annotations

import math
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar, Literal

import cv2
import numpy as np
import numpy.typing as npt
import zarr
from pydantic import BaseModel, Field
from zarr.codecs import BloscCodec

from tentaikansoku.core.align.transform import ScaledTransform
from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.hotpixels import HotPixelMap
from tentaikansoku.core.io import load_linear_u16
from tentaikansoku.core.stack.combine import StackMethod, combine, resolve_method
from tentaikansoku.core.stack.warp import warp_strips
from tentaikansoku.core.stats import estimate_noise
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.alignment import (
    CameraSpec,
    FrameAlignment,
    TransformSet,
    TransformSpec,
)
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.frames import FrameIndex, ProxyFrames, WhiteBalance
from tentaikansoku.pipeline.meteors import MeteorCandidates, RejectSegment
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.segmentation import SkyMask

Normalization = Literal["none", "additive", "additive_scale"]
Interpolation = Literal["lanczos4", "cubic", "linear"]

# 每个解码进程的峰值内存 / 像素数。实测 33MP RAW 解码 + 重采样的峰值工作集约 660MB（≈ 20 B/px），
# 再留 10% 余量。
_WARP_BYTES_PER_PIXEL = 22
_TILE_BYTES_PER_SAMPLE = 3 * (2 + 4 + 4 + 4)  # 每帧每像素：uint16 读入 + float32 数据 / 排序 / 裁剪
_PREVIEW_LONG_EDGE = 2048
_INSPECT = 400  # 四角检查图中每格的边长（100% 裁切）


class StackParams(BaseModel):
    method: StackMethod = Field(
        "auto",
        title="合并方式",
        description="auto 按帧数选择：< 5 帧平均、< 10 帧中值、< 15 帧 κσ 裁剪、"
        "更多用 winsorized σ 裁剪（最稳健，能去除飞机 / 卫星轨迹）。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "select"}},
    )
    kappa: float = Field(
        2.5,
        ge=1.0,
        le=5.0,
        title="裁剪阈值 κ",
        description="σ 裁剪时偏离中值超过 κ 倍标准差的样本被剔除。越小剔除越多。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 0.1}},
    )
    normalization: Normalization = Field(
        "additive",
        title="归一化",
        description="合并前把各帧背景对齐到基准帧：additive 只平移背景（抵消天光变化）；"
        "additive_scale 同时缩放；none 不处理。",
    )
    interpolation: Interpolation = Field(
        "lanczos4",
        title="重采样插值",
        description="lanczos4 最锐利；cubic 较快；linear 最快但略软。",
    )
    tile_size: int = Field(
        0,
        ge=0,
        le=2048,
        title="分块大小",
        description="合并阶段每块的边长（像素）；0 表示按内存上限与帧数自动选择。",
    )


def reject_band(
    block: npt.NDArray[np.uint16], y0: int, segments: list[RejectSegment]
) -> npt.NDArray[np.uint16]:
    """把条带 ``[y0, y0 + 块高)`` 中落在剔除区域（线段带，基准帧坐标）内的样本记为无效（0）。"""
    if not segments:
        return block
    h, w = block.shape[:2]
    canvas = np.zeros((h, w), dtype=np.uint8)
    shift = 4
    for x0, ya, x1, yb, half in segments:
        if max(ya, yb) + half < y0 or min(ya, yb) - half >= y0 + h:
            continue
        p0 = (round(x0 * 16), round((ya - y0) * 16))
        p1 = (round(x1 * 16), round((yb - y0) * 16))
        cv2.line(canvas, p0, p1, 1, max(1, round(2 * half)), cv2.LINE_8, shift)
    if canvas.any():
        block = block.copy()
        block[canvas > 0] = 0
    return block


def _warp_frame(
    item: tuple[int, str, TransformSpec, list[RejectSegment]],
    *,
    store: str,
    camera: CameraSpec | None,
    width: int,
    height: int,
    chunk: int,
    white_balance: WhiteBalance,
    interpolation: Interpolation,
    mask_path: str | None = None,
    hot_pixels: HotPixelMap | None = None,
) -> None:
    """计算进程中执行：解码一帧并重采样到基准帧，写入 zarr 的第 ``index`` 层。

    给出 ``mask_path`` 时，源位置落在地景上的样本记为无效（不进入天空堆栈）；
    ``item`` 中的剔除区域（该帧的流星、飞机、卫星等瞬态目标）同样记为无效。
    """
    index, source, spec, rejects = item
    image = load_linear_u16(Path(source), white_balance=white_balance, hot_pixels=hot_pixels)
    transform = spec.to_core(camera)
    mask = None
    if mask_path is not None:
        mask = np.load(mask_path).astype(np.float32) / 255.0
    arr = zarr.open_array(store, mode="r+")
    for y0, y1, block in warp_strips(
        image,
        transform,
        width,
        height,
        strip=chunk,
        interpolation=interpolation,
        source_mask=mask,
    ):
        arr[index, y0:y1] = reject_band(block, y0, rejects)
    workers.log("debug", "已重采样", frame=Path(source).name, rejected=len(rejects))


class ProgressivePreview:
    """渐进预览（STK-09）：每完成一帧，把它的代理图重采样到基准帧（代理分辨率）累加，
    定时发布当前均值。随帧数增加噪声下降、星点变得锐利，用户在全分辨率堆栈完成前就能看到效果。
    """

    def __init__(
        self,
        ctx: OpContext,
        proxies: ProxyFrames,
        frames: list[FrameAlignment],
        camera: CameraSpec | None,
        mask_path: str | None,
        reference: str,
        interval_s: float = 1.0,
    ) -> None:
        self._ctx = ctx
        self._proxies = proxies
        self._frames = frames
        self._camera = camera
        self._by_id = {p.id: p for p in proxies.frames}
        ref = self._by_id.get(reference) or proxies.frames[0]
        self._width, self._height = ref.width, ref.height
        self._mask = None if mask_path is None else np.load(mask_path).astype(np.float32) / 255.0
        self._sum = np.zeros((self._height, self._width, 3), dtype=np.float32)
        self._count = np.zeros((self._height, self._width), dtype=np.float32)
        self._interval = interval_s
        self._last = 0.0
        self._done = 0

    def add(self, index: int, _result: object = None) -> None:
        """``ctx.map`` 的 ``on_result`` 回调：第 ``index`` 帧已完成全分辨率重采样。"""
        frame = self._frames[index]
        proxy = self._by_id.get(frame.id)
        if proxy is None or frame.transform is None:
            return
        image = np.load(self._proxies.path(proxy.file))
        transform = ScaledTransform(frame.transform.to_core(self._camera), proxy.scale)
        for y0, y1, block in warp_strips(
            image,
            transform,
            self._width,
            self._height,
            strip=self._height,
            interpolation="linear",
            source_mask=self._mask,
        ):
            valid = block.min(axis=2) > 0
            self._sum[y0:y1][valid] += block[valid]
            self._count[y0:y1][valid] += 1
        self._done += 1
        now = time.monotonic()
        if now - self._last >= self._interval or self._done == len(self._frames):
            self._last = now
            self._publish()

    def _publish(self) -> None:
        mean = self._sum / np.maximum(self._count, 1)[..., None] / np.float32(65535.0)
        self._ctx.preview("progress", auto_stretch(mean.astype(np.float32)))
        self._ctx.metric("progress_frames", self._done)
        self._ctx.metric("progress_total", len(self._frames))


def stack_tile(
    tile: tuple[int, int, int, int],
    *,
    store: str,
    scales: list[list[float]],
    offsets: list[list[float]],
    method: StackMethod,
    kappa: float,
    result_path: str,
    coverage_path: str,
    row_offset: int = 0,
) -> None:
    """计算进程中执行：合并一块并写入结果文件（memmap，各块互不重叠）。

    ``tile`` 是 zarr 中的坐标；写入结果时行号加 ``row_offset``（地景堆栈只存地景以下的行）。
    """
    y0, y1, x0, x1 = tile
    raw = np.asarray(zarr.open_array(store, mode="r")[:, y0:y1, x0:x1], dtype=np.uint16)
    data = raw.astype(np.float32) / np.float32(65535.0)
    scale = np.asarray(scales, dtype=np.float32)[:, None, None, :]
    offset = np.asarray(offsets, dtype=np.float32)[:, None, None, :]
    data = data * scale + offset
    data[raw == 0] = np.nan
    result, count = combine(data, method, kappa=kappa)
    out = np.load(result_path, mmap_mode="r+")
    out[y0 + row_offset : y1 + row_offset, x0:x1] = result
    out.flush()
    cov = np.load(coverage_path, mmap_mode="r+")
    cov[y0 + row_offset : y1 + row_offset, x0:x1] = count
    cov.flush()


def choose_tile_size(requested: int, ctx: OpContext, n_frames: int) -> int:
    """合并阶段的块边长：``requested`` 非 0 时直接使用，否则按内存上限与帧数反推。"""
    if requested:
        return requested
    per_worker = ctx.memory_budget / max(1, ctx.parallelism)
    side = math.sqrt(per_worker / (n_frames * _TILE_BYTES_PER_SAMPLE))
    # 上限 512：块多一些，各进程负载更均衡
    return int(min(512, max(128, side // 64 * 64)))


def normalization_terms(
    proxies: ProxyFrames,
    ids: list[str],
    reference: str,
    mode: Normalization,
    region: npt.NDArray[np.bool_] | None = None,
) -> tuple[list[list[float]], list[list[float]]]:
    """由代理图估计各帧各通道的背景（中值）与离散度（MAD），对齐到基准帧。

    ``region`` 为代理分辨率的布尔图，只在其中统计（天空堆栈用天空、地景堆栈用地景）。
    """
    by_id = {p.id: p for p in proxies.frames}
    stats: dict[str, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] = {}
    for fid in ids:
        pixels = np.load(proxies.path(by_id[fid].file))
        if region is not None and region.shape == pixels.shape[:2] and region.any():
            pixels = pixels[region]
        data = pixels.reshape(-1, 3).astype(np.float64) / 65535.0
        med = np.median(data, axis=0)
        mad = np.median(np.abs(data - med), axis=0)
        stats[fid] = (med, np.maximum(mad, 1e-7))
    ref_med, ref_mad = stats[reference]
    scales, offsets = [], []
    for fid in ids:
        med, mad = stats[fid]
        scale = ref_mad / mad if mode == "additive_scale" else np.ones(3)
        offset = ref_med - med * scale if mode != "none" else np.zeros(3)
        scales.append(scale.tolist())
        offsets.append(offset.tolist())
    return scales, offsets


def downscale(image: npt.NDArray[np.float32], long_edge: int) -> npt.NDArray[np.float32]:
    h, w = image.shape[:2]
    s = min(1.0, long_edge / max(h, w))
    if s >= 1.0:
        return image
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return np.asarray(cv2.resize(image, size, interpolation=cv2.INTER_AREA), dtype=np.float32)


def corner_inspector(image: npt.NDArray[np.float32]) -> npt.NDArray[np.uint8]:
    """3×3 九宫格：四角、四边中点与中心的 100% 裁切，检查全画面星点形状。"""
    h, w = image.shape[:2]
    c = min(_INSPECT, h // 3, w // 3)
    rows = []
    for cy in (0, (h - c) // 2, h - c):
        cells = []
        for cx in (0, (w - c) // 2, w - c):
            cells.append(np.asarray(image[cy : cy + c, cx : cx + c], dtype=np.float32))
        rows.append(np.concatenate(cells, axis=1))
    mosaic = np.concatenate(rows, axis=0)
    out = auto_stretch(mosaic)
    for k in (1, 2):  # 分隔线
        out[k * c - 1 : k * c + 1, :] = 90
        out[:, k * c - 1 : k * c + 1] = 90
    return out


class StackSkyOperator(Operator[StackParams]):
    id: ClassVar[str] = "stack_sky"
    version: ClassVar[int] = 4  # M4：剔除流星识别找到的瞬态目标
    title: ClassVar[str] = "天空堆栈"
    description: ClassVar[str] = (
        "把对齐成功的帧按全分辨率重采样到基准帧，只用天空样本逐像素合并，提高信噪比。"
        "流星识别找到的流星、飞机、卫星轨迹不参与合并（流星在合成后贴回）。按内存上限分块执行。"
    )
    params_model = StackParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "frames": FrameIndex,
        "proxies": ProxyFrames,
        "transforms": TransformSet,
        "mask": SkyMask,
        "meteors": MeteorCandidates,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer, "coverage": ImageLayer}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: StackParams
    ) -> Mapping[str, Artifact]:
        index = get_input(inputs, "frames", FrameIndex)
        proxies = get_input(inputs, "proxies", ProxyFrames)
        transforms = get_input(inputs, "transforms", TransformSet)
        mask = get_input(inputs, "mask", SkyMask)
        rejects = get_input(inputs, "meteors", MeteorCandidates).rejections()
        ctx.metric("rejected_segments", sum(len(v) for v in rejects.values()))
        mask_path = str(mask.path(mask.file)) if mask.has_ground else None
        sources = {f.id: f.source for f in index.frames}
        usable = [f for f in transforms.usable() if f.id in sources and f.transform is not None]
        if not usable:
            raise ValueError("没有可堆栈的帧")
        n = len(usable)
        width, height = transforms.width, transforms.height
        method = resolve_method(params.method, n)
        tile = choose_tile_size(params.tile_size, ctx, n)
        warp_parallel = max(1, int(ctx.memory_budget // (width * height * _WARP_BYTES_PER_PIXEL)))
        ctx.log.info(
            "开始堆栈",
            frames=n,
            method=method,
            size=f"{width}x{height}",
            tile=tile,
            decode_parallel=min(warp_parallel, ctx.parallelism),
        )

        store = ctx.workdir / "_warped.zarr"
        zarr.create_array(
            store=str(store),
            shape=(n, height, width, 3),
            chunks=(1, tile, tile, 3),
            dtype="uint16",
            fill_value=0,
            compressors=[BloscCodec(cname="zstd", clevel=1, shuffle="bitshuffle")],
        )
        progressive = ProgressivePreview(
            ctx, proxies, usable, transforms.camera, mask_path, transforms.reference
        )
        try:
            ctx.map(
                _warp_frame,
                [
                    (i, sources[f.id], f.transform, rejects.get(f.id, []))
                    for i, f in enumerate(usable)
                    if f.transform
                ],
                label="解码与重采样",
                on_result=progressive.add,
                max_parallel=warp_parallel,
                store=str(store),
                camera=transforms.camera,
                width=width,
                height=height,
                chunk=tile,
                white_balance=proxies.settings.white_balance,
                interpolation=params.interpolation,
                mask_path=mask_path,
                hot_pixels=proxies.hot_pixel_map(),
            )
            ids = [f.id for f in usable]
            sky_region = mask.load() >= 0.9 if mask.has_ground else None
            scales, offsets = normalization_terms(
                proxies, ids, transforms.reference, params.normalization, sky_region
            )
            result_path = ctx.workdir / "result.npy"
            coverage_path = ctx.workdir / "coverage.npy"
            np.lib.format.open_memmap(
                result_path, mode="w+", dtype=np.float32, shape=(height, width, 3)
            ).flush()
            np.lib.format.open_memmap(
                coverage_path, mode="w+", dtype=np.uint16, shape=(height, width)
            ).flush()
            tiles = [
                (y, min(height, y + tile), x, min(width, x + tile))
                for y in range(0, height, tile)
                for x in range(0, width, tile)
            ]
            ctx.map(
                stack_tile,
                tiles,
                label="合并",
                store=str(store),
                scales=scales,
                offsets=offsets,
                method=method,
                kappa=params.kappa,
                result_path=str(result_path),
                coverage_path=str(coverage_path),
            )
            ref_pos = ids.index(transforms.reference) if transforms.reference in ids else 0
            gain = self._noise_gain(store, ref_pos, result_path, width, height, scales, offsets)
        finally:
            shutil.rmtree(store, ignore_errors=True)

        result = np.load(result_path, mmap_mode="r")
        ctx.preview("result", auto_stretch(downscale(np.asarray(result), _PREVIEW_LONG_EDGE)))
        ctx.preview("corners", corner_inspector(np.asarray(result)))
        coverage = np.load(coverage_path, mmap_mode="r")
        cov_small = downscale(np.asarray(coverage, dtype=np.float32), _PREVIEW_LONG_EDGE)
        ctx.preview("coverage", (np.clip(cov_small / n, 0, 1) * 255).astype(np.uint8))
        ctx.metric("frames_stacked", n)
        if gain is not None:
            ctx.metric("snr_gain", gain)
        ctx.log.info(
            "堆栈完成", frames=n, method=method, snr_gain=None if gain is None else round(gain, 2)
        )
        return {
            "image": ImageLayer(file="result.npy", width=width, height=height, channels=3),
            "coverage": ImageLayer(file="coverage.npy", width=width, height=height, channels=1),
        }

    @staticmethod
    def _noise_gain(
        store: Path,
        ref_pos: int,
        result_path: Path,
        width: int,
        height: int,
        scales: list[list[float]],
        offsets: list[list[float]],
    ) -> float | None:
        """在画面上部中央取一块，比较基准单帧与堆栈结果的噪声，估计信噪比提升。"""
        c = min(512, width // 4, height // 4)
        y0, x0 = height // 6, (width - c) // 2
        raw = np.asarray(zarr.open_array(str(store), mode="r")[ref_pos, y0 : y0 + c, x0 : x0 + c])
        if (raw == 0).any():
            return None
        single = raw.astype(np.float32) / 65535.0 * np.float32(scales[ref_pos][1])
        stacked = np.load(result_path, mmap_mode="r")[y0 : y0 + c, x0 : x0 + c]
        n_single = estimate_noise(single[..., 1] + offsets[ref_pos][1])
        n_stacked = estimate_noise(np.asarray(stacked[..., 1], dtype=np.float32))
        return n_single / max(n_stacked, 1e-12)
