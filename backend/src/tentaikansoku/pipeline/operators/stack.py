"""stack_sky：全量天空堆栈到所选视角，分块执行（algorithms.md §8、§12.8，ADR-0006、ADR-0022）。

两个阶段：
1. **重采样**（逐帧并行）：全分辨率解码 → 在源坐标中校正暗角、扣除该帧平滑背景、剔除云与
   流星 / 飞机 / 卫星 → 按「视角像素 → 帧像素」重采样到输出视角（默认是全景，原相机画幅时
   与基准帧坐标相同）→ 写入临时 zarr（块 ``(1, T, T, 3)``，uint16，0 表示无效）。
   同时解码的帧数按内存预算限制。
2. **合并**（逐块并行）：每块读取全部帧的同一区域 ``(N, T, T, 3)`` → 归一化 → 合并 →
   写入结果 memmap。块大小 ``T`` 由内存预算与帧数反推。

临时 zarr 在步骤结束前删除，不进入缓存。M2 尚无天空蒙版，地景会因对齐天空而模糊（M3 解决）。
"""

from __future__ import annotations

import math
import shutil
import time
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

import cv2
import numpy as np
import numpy.typing as npt
import zarr
from pydantic import BaseModel, Field
from zarr.codecs import BloscCodec

from tentaikansoku.core.acceleration import ComputeDevice, resolve_device
from tentaikansoku.core.align.transform import ScaledTransform, Transform
from tentaikansoku.core.align.translation import estimate_translation, highpass
from tentaikansoku.core.align.view import SourceScaledTransform, ViewGeometry, sky_view_transform
from tentaikansoku.core.calibration import CalibrationFrames
from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.errors import AccelerationUnavailableError
from tentaikansoku.core.gpu import combine_cuda, cuda_memory
from tentaikansoku.core.hotpixels import HotPixelMap
from tentaikansoku.core.io import load_linear_u16
from tentaikansoku.core.metal import combine_metal, metal_memory
from tentaikansoku.core.segment import erode_sky
from tentaikansoku.core.sky_background import BackgroundField, Vignetting
from tentaikansoku.core.stack.combine import (
    StackMethod,
    Weighting,
    combine,
    quality_weights,
    resolve_method,
)
from tentaikansoku.core.stack.warp import encoding_terms, warp_strips
from tentaikansoku.core.stats import estimate_noise
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.alignment import (
    CameraSpec,
    FrameAlignment,
    TransformSet,
    TransformSpec,
)
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.frames import (
    FrameAnalysis,
    FrameIndex,
    GroundFramesInput,
    ProxyFrames,
    WhiteBalance,
    time_window,
)
from tentaikansoku.pipeline.meteors import MeteorCandidates
from tentaikansoku.pipeline.operator import (
    OpContext,
    Operator,
    get_input,
    get_optional_input,
)
from tentaikansoku.pipeline.panorama import PanoramaView, SkyAtlas
from tentaikansoku.pipeline.segmentation import SkyMask
from tentaikansoku.pipeline.stacking import StackCoverage, select_sky_frames

Normalization = Literal["none", "additive", "additive_scale"]
GroundMotion = Literal["static", "tracked"]
Interpolation = Literal["lanczos4", "cubic", "linear"]
StackDevice = ComputeDevice

# 每个解码进程的峰值内存 / 像素数。实测 33MP RAW 解码 + 重采样的峰值工作集约 660MB（≈ 20 B/px），
# 再留 10% 余量。
_WARP_BYTES_PER_PIXEL = 22
_TILE_BYTES_PER_SAMPLE = 3 * (2 + 4 + 4 + 4)  # 每帧每像素：uint16 读入 + float32 数据 / 排序 / 裁剪
_PREVIEW_LONG_EDGE = 2048
_INSPECT = 400  # 四角检查图中每格的边长（100% 裁切）


class StackParams(BaseModel):
    max_frames: int = Field(
        0,
        ge=0,
        le=10000,
        title="最多堆栈帧数",
        description="天空最多使用的帧数；默认 0，使用全部对齐成功的帧合成全景（逐帧背景与云已由"
        "全序列天空处理）。设为 N 时只取基准附近、按异常标记、质量、噪声与对齐误差择优的 N 帧"
        "（旧的「基准帧 + N 张」方式；设为 1 即单帧天空）。流星识别仍使用完整序列。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "number"}},
    )
    exclude_flagged: bool = Field(
        True,
        title="排除模糊 / 拖线帧",
        description="质量分析标记为模糊或拖线的帧不进入天空堆栈（基准帧除外）。云、天光变亮的帧"
        "不在此排除，由全序列天空逐区域剔除。",
    )
    device: StackDevice = Field(
        "auto",
        title="合并计算设备",
        description="自动：Apple Silicon 使用 Metal，其他平台沿用 CUDA；"
        "依赖、设备或内存不可用时回退 CPU。可显式选择 CUDA、Metal 或 CPU；重采样在 CPU 执行。",
        json_schema_extra={
            "x-ui": {
                "widget": "select",
                "labels": {
                    "auto": "自动（优先 GPU）",
                    "cuda": "GPU（CUDA）",
                    "metal": "Apple GPU（Metal）",
                    "cpu": "CPU",
                },
            }
        },
    )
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
    ground_motion: GroundMotion = Field(
        "static",
        title="地景运动",
        description="static：三脚架固定，地景在各帧中静止，用同一张蒙版排除地景；"
        "tracked：赤道仪跟踪拍摄，地景在各帧中缓慢移动——指定的地景帧不进入天空堆栈，"
        "并逐帧估计地景的平移来排除地景。",
        json_schema_extra={"x-ui": {"widget": "select"}},
    )
    weighting: Weighting = Field(
        "noise",
        title="按质量加权",
        description="noise：按各帧背景噪声方差的倒数加权（有薄云、天光变亮的帧权重低）；"
        "noise_fwhm：再按星点锐利程度加权；none：等权。权重限制在中位数的 0.25–4 倍。",
        json_schema_extra={"x-ui": {"widget": "select"}},
    )
    normalization: Normalization = Field(
        "additive",
        title="归一化",
        description="没有全序列天空时，合并前把各帧背景对齐到基准帧：additive 只平移背景（抵消天光"
        "变化）；additive_scale 同时缩放；none 不处理。有全序列天空时各帧背景已逐帧扣除，"
        "不再使用。",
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
    window_minutes: float = Field(
        0.0,
        ge=0.0,
        le=1440.0,
        title="时间窗口（分钟）",
        description="只堆栈拍摄时间在基准帧前后各一半窗口内的帧；0 表示全部（默认）。"
        "各帧随星空移动的光害由全序列天空逐帧扣除，一般不需要限制；流星识别与贴回仍使用全部帧。",
        json_schema_extra={"x-ui": {"widget": "number"}},
    )


@dataclass(frozen=True)
class FrameCorrection:
    """一帧在源坐标中的校正（可 pickle，交给工作进程）。

    ``background``：平滑背景多项式系数 ``(项数, 3)``（暗角校正后的单位）；``clear_index``：
    全序列天空云蒙版中的序号；``rejects``：要剔除的线段带 ``(x0, y0, x1, y1, 半宽)``（本帧像素）。
    """

    background: list[list[float]] | None = None
    clear_index: int | None = None
    rejects: tuple[tuple[float, float, float, float, float], ...] = ()


@dataclass(frozen=True)
class CorrectionModel:
    """各帧共用的校正参数：背景阶数、暗角、云蒙版文件、编码区间、相机静止残差文件。"""

    order: int
    width: int
    height: int
    vignetting: tuple[float, float, float, float, float] | None
    clear_file: str | None
    encoding: tuple[float, float] | None
    static_file: str | None = None


_CORRECTION_GRID = 8  # 增益 / 背景图相对全分辨率的缩小倍数（都是平滑函数）


def source_valid_mask(
    shape: tuple[int, int],
    full: tuple[int, int],
    clear: npt.NDArray[np.uint8] | None,
    rejects: tuple[tuple[float, float, float, float, float], ...],
) -> npt.NDArray[np.float32] | None:
    """源坐标的可用样本图 ``shape = (h, w)``：云（``clear == 0``）与线段带内为 0。"""
    if clear is None and not rejects:
        return None
    h, w = shape
    if clear is not None:
        valid = cv2.resize(clear, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        valid /= 255.0
    else:
        valid = np.ones((h, w), dtype=np.float32)
    kx, ky = w / full[0], h / full[1]
    for x0, y0, x1, y1, half in rejects:
        # 亚像素端点（shift=4），线宽向上取整并多留 2 像素，宁可多剔
        p0 = (round(((x0 + 0.5) * kx - 0.5) * 16), round(((y0 + 0.5) * ky - 0.5) * 16))
        p1 = (round(((x1 + 0.5) * kx - 0.5) * 16), round(((y1 + 0.5) * ky - 0.5) * 16))
        thickness = max(1, math.ceil(2.0 * half * max(kx, ky)) + 2)
        cv2.line(valid, p0, p1, 0.0, thickness=thickness, lineType=cv2.LINE_8, shift=4)
    return valid


def _correction_maps(
    model: CorrectionModel, correction: FrameCorrection, width: int, height: int
) -> tuple[npt.NDArray[np.float32] | None, npt.NDArray[np.float32] | None]:
    """低分辨率的暗角增益图与背景图（源坐标）。"""
    gw = max(2, math.ceil(width / _CORRECTION_GRID))
    gh = max(2, math.ceil(height / _CORRECTION_GRID))
    gain = None
    if model.vignetting is not None:
        a, b, cx, cy, radius = model.vignetting
        gain = Vignetting(a, b, cx, cy, radius).gain_image(gw, gh, (width, height))
    offset = None
    if correction.background:
        field = BackgroundField(
            model.order, width, height, np.asarray(correction.background, dtype=np.float64)
        )
        offset = field.image(gw, gh)
    if model.static_file is not None:
        static = static_offset(model.static_file, gw, gh)
        offset = static if offset is None else offset + static
    return gain, offset


def static_offset(path: str, width: int, height: int) -> npt.NDArray[np.float32]:
    """相机静止残差（模型分辨率 ``.npy``）按像素中心换算到 ``(height, width, 3)``。"""
    data = np.load(path).astype(np.float32)
    out = cv2.resize(data, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.asarray(out, dtype=np.float32).reshape(height, width, 3)


def _warp_frame(
    item: tuple[int, str, TransformSpec, FrameCorrection, tuple[float, float]],
    *,
    store: str,
    camera: CameraSpec | None,
    view: PanoramaView | None,
    width: int,
    height: int,
    chunk: int,
    white_balance: WhiteBalance,
    interpolation: Interpolation,
    correction_model: CorrectionModel | None = None,
    mask_path: str | None = None,
    hot_pixels: HotPixelMap | None = None,
    calibration: CalibrationFrames | None = None,
) -> None:
    """计算进程中执行：解码一帧、在源坐标中校正，并重采样到输出视角，写入 zarr 第 ``index`` 层。

    给出 ``mask_path`` 时，源位置落在地景上的样本记为无效（不进入天空堆栈）；
    云、以及该帧的流星、飞机、卫星等瞬态目标（源坐标中的线段带）同样记为无效。
    """
    index, source, spec, correction, mask_offset = item
    image = load_linear_u16(
        Path(source),
        white_balance=white_balance,
        hot_pixels=hot_pixels,
        calibration=calibration,
    )
    src_h, src_w = image.shape[:2]
    transform = view.sky_transform(spec, camera) if view is not None else spec.to_core(camera)
    mask = None
    if mask_path is not None:
        mask = np.load(mask_path).astype(np.float32) / 255.0
    clear = None
    clear_file = None if correction_model is None else correction_model.clear_file
    if clear_file is not None and correction.clear_index is not None:
        clear = np.asarray(np.load(clear_file, mmap_mode="r")[correction.clear_index])
    valid_shape = mask.shape if mask is not None else (src_h // 4, src_w // 4)
    valid = source_valid_mask(valid_shape, (src_w, src_h), clear, correction.rejects)
    gain = offset = None
    encoding = None
    if correction_model is not None and correction_model.encoding is not None:
        gain, offset = _correction_maps(correction_model, correction, src_w, src_h)
        encoding = correction_model.encoding
    arr = zarr.open_array(store, mode="r+")
    for y0, y1, block in warp_strips(
        image,
        transform,
        width,
        height,
        strip=chunk,
        interpolation=interpolation,
        source_mask=mask,
        mask_offset=mask_offset,
        source_valid=valid,
        source_gain=gain,
        source_offset=offset,
        encoding=encoding,
    ):
        workers.check_cancelled()
        arr[index, y0:y1] = block
    workers.log("debug", "已重采样", frame=Path(source).name, rejected=len(correction.rejects))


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
        view: PanoramaView | None = None,
    ) -> None:
        self._ctx = ctx
        self._proxies = proxies
        self._frames = frames
        self._camera = camera
        self._by_id = {p.id: p for p in proxies.frames}
        ref = self._by_id.get(reference) or proxies.frames[0]
        self._width, self._height = ref.width, ref.height
        self._view = view
        self._geometry: ViewGeometry | None = None
        geometry = None if view is None or view.native else view.geometry()
        if geometry is not None:
            k = min(1.0, _PREVIEW_LONG_EDGE / max(geometry.width, geometry.height))
            self._geometry = geometry.scaled(k)
            self._width, self._height = self._geometry.width, self._geometry.height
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
        transform: Transform
        if self._geometry is not None and self._view is not None:
            sky = sky_view_transform(
                self._geometry, frame.transform.to_core(self._camera), self._view.sky_rotation()
            )
            transform = SourceScaledTransform(sky, proxy.scale)
        else:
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
    weights: list[float] | None = None,
    device: StackDevice = "cpu",
    device_parallelism: int = 1,
) -> StackDevice:
    """计算进程中执行：合并一块并写入结果文件（memmap，各块互不重叠）。

    ``tile`` 是 zarr 中的坐标；写入结果时行号加 ``row_offset``（地景堆栈只存地景以下的行）。
    """
    y0, y1, x0, x1 = tile
    data = read_stack_tile(tile, store=store, scales=scales, offsets=offsets).data
    used: StackDevice = "cpu"
    if device == "cuda":
        try:
            result, count = combine_cuda(
                data, method, kappa=kappa, weights=weights, parallelism=device_parallelism
            )
            used = "cuda"
        except AccelerationUnavailableError as exc:
            workers.log_once(
                "stack-cuda-fallback", "warning", "GPU 合并不可用，此块回退 CPU", reason=str(exc)
            )
            result, count = combine(data, method, kappa=kappa, weights=weights)
    else:
        result, count = combine(data, method, kappa=kappa, weights=weights)
    out = np.load(result_path, mmap_mode="r+")
    out[y0 + row_offset : y1 + row_offset, x0:x1] = result
    cov = np.load(coverage_path, mmap_mode="r+")
    cov[y0 + row_offset : y1 + row_offset, x0:x1] = count
    # 各进程关闭映射后由主进程统一 flush，避免每一块都强制刷新整张输出。
    return used


@dataclass(frozen=True)
class PreparedTile:
    data: npt.NDArray[np.float32]
    read_s: float


def read_stack_tile(
    tile: tuple[int, int, int, int],
    *,
    store: str,
    scales: list[list[float]],
    offsets: list[list[float]],
) -> PreparedTile:
    """读取并原位归一化一个块；保持原来除法、乘法、加法的顺序与 float32 舍入。"""
    started = time.perf_counter()
    y0, y1, x0, x1 = tile
    raw = np.asarray(zarr.open_array(store, mode="r")[:, y0:y1, x0:x1], dtype=np.uint16)
    data = raw.astype(np.float32)
    data /= np.float32(65535.0)
    data *= np.asarray(scales, dtype=np.float32)[:, None, None, :]
    data += np.asarray(offsets, dtype=np.float32)[:, None, None, :]
    data[raw == 0] = np.nan
    return PreparedTile(data, time.perf_counter() - started)


def merge_tiles(
    ctx: OpContext,
    tiles: list[tuple[int, int, int, int]],
    *,
    merge: MergeSettings,
    n_frames: int,
    label: str,
    progress_range: tuple[float, float],
    store: str,
    scales: list[list[float]],
    offsets: list[list[float]],
    method: StackMethod,
    kappa: float,
    result_path: str,
    coverage_path: str,
    row_offset: int = 0,
    weights: list[float] | None = None,
) -> list[StackDevice]:
    """CPU 仍走进程池；CUDA 在任务线程计算，最多预取一个后续块。

    输入大数组仅在本进程读线程与任务线程间交接，不经过进程池。取消 / 读取失败时先回收读线程，
    然后才能删除临时 zarr。可用数组预算不足时关闭预取，保留单块执行。
    """
    if merge.device == "cpu":
        return ctx.map(
            stack_tile,
            tiles,
            label=label,
            max_parallel=merge.parallelism,
            progress_range=progress_range,
            store=store,
            scales=scales,
            offsets=offsets,
            method=method,
            kappa=kappa,
            result_path=result_path,
            coverage_path=coverage_path,
            row_offset=row_offset,
            weights=weights,
        )
    if not tiles:
        return []
    largest = max((y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in tiles)
    prefetch = n_frames * largest * 3 * 4 * 5 <= ctx.memory_budget
    ctx.metric("merge_prefetch", int(prefetch))
    reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stack-prefetch")
    future: Future[PreparedTile] | None = None

    def submit(tile: tuple[int, int, int, int]) -> Future[PreparedTile]:
        return reader.submit(read_stack_tile, tile, store=store, scales=scales, offsets=offsets)

    def wait_read(task: Future[PreparedTile]) -> PreparedTile:
        while True:
            ctx.check_cancelled()
            try:
                return task.result(timeout=0.1)
            except FutureTimeout:
                if task.done():
                    # 区分读取自己的超时错误，以及恰好在轮询超时后成功完成的竞态。
                    return task.result()
                continue

    out = np.load(result_path, mmap_mode="r+")
    coverage = np.load(coverage_path, mmap_mode="r+")
    devices: list[StackDevice] = []
    read_s = wait_s = compute_s = write_s = 0.0
    warned = False
    start, end = progress_range
    ctx.progress(0, len(tiles), label, fraction=start)
    try:
        if prefetch:
            future = submit(tiles[0])
        for i, tile in enumerate(tiles):
            ctx.check_cancelled()
            now = time.perf_counter()
            prepared = (
                wait_read(future)
                if future is not None
                else read_stack_tile(
                    tile,
                    store=store,
                    scales=scales,
                    offsets=offsets,
                )
            )
            wait_s += time.perf_counter() - now
            read_s += prepared.read_s
            future = submit(tiles[i + 1]) if prefetch and i + 1 < len(tiles) else None
            ctx.check_cancelled()
            now = time.perf_counter()
            used: StackDevice = merge.device
            try:
                if merge.device == "metal":
                    result, count = combine_metal(
                        prepared.data,
                        method,
                        kappa=kappa,
                        weights=weights,
                        memory_budget=ctx.memory_budget,
                    )
                else:
                    result, count = combine_cuda(
                        prepared.data, method, kappa=kappa, weights=weights
                    )
            except AccelerationUnavailableError as exc:
                if not warned:
                    ctx.log.warning("GPU 合并不可用，此块回退 CPU", reason=str(exc))
                    warned = True
                result, count = combine(prepared.data, method, kappa=kappa, weights=weights)
                used = "cpu"
            compute_s += time.perf_counter() - now
            del prepared
            ctx.check_cancelled()
            now = time.perf_counter()
            y0, y1, x0, x1 = tile
            out[y0 + row_offset : y1 + row_offset, x0:x1] = result
            coverage[y0 + row_offset : y1 + row_offset, x0:x1] = count
            write_s += time.perf_counter() - now
            devices.append(used)
            ctx.progress(
                i + 1, len(tiles), label, fraction=start + (end - start) * (i + 1) / len(tiles)
            )
        out.flush()
        coverage.flush()
    finally:
        if future is not None:
            future.cancel()
        reader.shutdown(wait=True, cancel_futures=True)
        del out, coverage
    ctx.metric("merge_read_s", read_s)
    ctx.metric("merge_wait_s", wait_s)
    ctx.metric("merge_compute_s", compute_s)
    ctx.metric("merge_write_s", write_s)
    return devices


@dataclass(frozen=True)
class MergeSettings:
    tile: int
    parallelism: int
    device: StackDevice


def merge_settings(
    ctx: OpContext, n_frames: int, requested: int, device: StackDevice
) -> MergeSettings:
    """GPU 共用任务线程的一个 context，按主存 / 显存限制块大小；不可用沿用 CPU 分块。"""
    device = resolve_device(device)
    if device == "metal":
        try:
            free, _ = metal_memory()
            # 统一内存同时容纳主机输入、设备统计及一个预取块；不按独立显存重复分配。
            budget = min(ctx.memory_budget, int(free * 0.65))
            side = int(min(512, math.sqrt(budget / n_frames / (3 * 4 * 10))) // 64 * 64)
            if side < 64:
                raise AccelerationUnavailableError("Metal 数组预算不足以合并一个块")
            return MergeSettings(min(requested, side) if requested else side, 1, "metal")
        except AccelerationUnavailableError as exc:
            ctx.log.warning("Metal 合并不可用，改用 CPU", reason=str(exc))
    if device == "cuda":
        try:
            free, _ = cuda_memory()
            parallel = 1
            host_side = math.sqrt(ctx.memory_budget / parallel / n_frames / _TILE_BYTES_PER_SAMPLE)
            gpu_side = math.sqrt(free * 0.65 / parallel / n_frames / (3 * 4 * 8))
            side = int(min(512, host_side, gpu_side) // 64 * 64)
            if side < 128:
                raise AccelerationUnavailableError("可用显存不足以合并一个块")
            tile = min(requested, side) if requested else side
            return MergeSettings(tile, parallel, "cuda")
        except AccelerationUnavailableError as exc:
            ctx.log.warning("GPU 合并不可用，改用 CPU", reason=str(exc))
    tile = choose_tile_size(requested, ctx, n_frames)
    return MergeSettings(tile, merge_parallel(ctx, n_frames, tile), "cpu")


def merge_parallel(ctx: OpContext, n_frames: int, tile: int) -> int:
    """合并阶段同时处理的块数：每块约需 ``帧数 × 块面积 × 42 B``，不超过内存上限。

    帧数很多时块边长已降到下限 128，仍可能超出，靠减少并行数把内存控制住。
    """
    per_tile = n_frames * tile * tile * _TILE_BYTES_PER_SAMPLE
    return max(1, min(ctx.parallelism, int(ctx.memory_budget // max(per_tile, 1))))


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
    *,
    ctx: OpContext | None = None,
    progress_range: tuple[float, float] = (0.0, 1.0),
) -> tuple[list[list[float]], list[list[float]]]:
    """由代理图估计各帧各通道的背景（中值）与离散度（MAD），对齐到基准帧。

    ``region`` 为代理分辨率的布尔图，只在其中统计（天空堆栈用天空、地景堆栈用地景）。
    """
    if mode == "none":
        return [[1.0] * 3 for _ in ids], [[0.0] * 3 for _ in ids]
    by_id = {p.id: p for p in proxies.frames}
    stats: dict[str, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] = {}
    for i, fid in enumerate(ids):
        if ctx is not None:
            ctx.check_cancelled()
        pixels = np.load(proxies.path(by_id[fid].file))
        if region is not None and region.shape == pixels.shape[:2] and region.any():
            pixels = pixels[region]
        data = pixels.reshape(-1, 3).astype(np.float64) / 65535.0
        med = np.median(data, axis=0)
        mad = np.median(np.abs(data - med), axis=0) if mode == "additive_scale" else np.ones(3)
        stats[fid] = (med, np.maximum(mad, 1e-7))
        if ctx is not None:
            start, end = progress_range
            ctx.progress(
                i + 1, len(ids), "估计归一化", fraction=start + (end - start) * (i + 1) / len(ids)
            )
    ref_med, ref_mad = stats[reference]
    scales, offsets = [], []
    for fid in ids:
        med, mad = stats[fid]
        scale = ref_mad / mad if mode == "additive_scale" else np.ones(3)
        offset = ref_med - med * scale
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
    version: ClassVar[int] = 14  # 固定机位只取高置信度天空（≥ 0.95 并内缩），过渡带枝叶不进堆栈
    title: ClassVar[str] = "天空堆栈"
    description: ClassVar[str] = (
        "把全部对齐成功的帧的天空，按全序列天空逐帧校正暗角、扣除背景、剔除云后，"
        "重采样到所选全景视角并合并降噪。流星识别找到的流星、飞机、卫星轨迹不参与合并"
        "（流星在合成后贴回）。按内存上限分块执行。"
    )
    params_model = StackParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "frames": FrameIndex,
        "proxies": ProxyFrames,
        "transforms": TransformSet,
        "mask": SkyMask,
        "meteors": MeteorCandidates,
        "analysis": FrameAnalysis,
        "ground_frames": GroundFramesInput,
        "atlas": SkyAtlas,
        "view": PanoramaView,
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset({"ground_frames", "atlas", "view"})
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "image": ImageLayer,
        "coverage": StackCoverage,
    }

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: StackParams
    ) -> Mapping[str, Artifact]:
        index = get_input(inputs, "frames", FrameIndex)
        proxies = get_input(inputs, "proxies", ProxyFrames)
        transforms = get_input(inputs, "transforms", TransformSet)
        mask = get_input(inputs, "mask", SkyMask)
        rejects = _frame_rejections(get_input(inputs, "meteors", MeteorCandidates))
        ctx.metric("rejected_segments", sum(len(v) for v in rejects.values()))
        atlas = get_optional_input(inputs, "atlas", SkyAtlas)
        view = get_optional_input(inputs, "view", PanoramaView)
        tracked = params.ground_motion == "tracked"
        mask_path = str(_source_mask(ctx, mask, tracked)) if mask.has_ground else None
        sources = {f.id: f.source for f in index.frames}
        usable = [f for f in transforms.usable() if f.id in sources and f.transform is not None]
        offsets_by_id: dict[str, tuple[float, float]] = {}
        if params.ground_motion == "tracked":
            ground_input = get_optional_input(inputs, "ground_frames", GroundFramesInput)
            ground_ids = ground_input.frames if ground_input is not None else []
            if not ground_ids:
                raise ValueError("跟踪模式需要指定地景帧（未跟踪拍摄的那几张）")
            usable = [f for f in usable if f.id not in set(ground_ids)]
            if mask.has_ground and usable:
                offsets_by_id = tracked_ground_offsets(
                    ctx, proxies, mask, ground_ids[0], [f.id for f in usable]
                )
        allowed = time_window(
            index.frames,
            next((f for f in index.frames if f.id == transforms.reference), None),
            params.window_minutes,
        )
        if allowed is not None:
            outside = [f for f in usable if f.id not in allowed]
            usable = [f for f in usable if f.id in allowed]
            ctx.metric("frames_outside_window", len(outside))
            if outside:
                ctx.log.info(
                    "时间窗口外的帧不参与天空堆栈",
                    frames=len(outside),
                    window_minutes=params.window_minutes,
                )
        if not usable:
            raise ValueError("没有可堆栈的帧")
        if params.exclude_flagged:
            usable = _without_flagged(
                ctx, usable, get_input(inputs, "analysis", FrameAnalysis), transforms.reference
            )
        ctx.metric("frames_available", len(usable))
        before_selection = len(usable)
        usable = select_sky_frames(
            ctx,
            index.frames,
            usable,
            get_input(inputs, "analysis", FrameAnalysis),
            transforms.reference,
            params.max_frames,
        )
        ctx.metric("frames_not_selected", before_selection - len(usable))
        n = len(usable)
        width, height = transforms.width, transforms.height
        if view is not None:
            width, height = view.width, view.height
        model, corrections = _corrections(ctx, atlas, usable, rejects, transforms)
        method = resolve_method(params.method, n)
        merge = merge_settings(ctx, n, params.tile_size, params.device)
        tile = merge.tile
        ctx.metric("merge_cuda", int(merge.device == "cuda"))
        ctx.metric("merge_metal", int(merge.device == "metal"))
        ctx.metric("merge_parallelism", merge.parallelism)
        ctx.metric("tile_size", tile)
        source_area = max(transforms.width * transforms.height, width * height // 2)
        warp_parallel = max(1, int(ctx.memory_budget // (source_area * _WARP_BYTES_PER_PIXEL)))
        ctx.log.info(
            "开始堆栈",
            frames=n,
            method=method,
            size=f"{width}x{height}",
            view="native" if view is None or view.native else view.view.projection,
            corrected=model is not None and model.encoding is not None,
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
            ctx, proxies, usable, transforms.camera, mask_path, transforms.reference, view=view
        )
        try:
            ctx.map(
                _warp_frame,
                [
                    (
                        i,
                        sources[f.id],
                        f.transform,
                        corrections[f.id],
                        offsets_by_id.get(f.id, (0.0, 0.0)),
                    )
                    for i, f in enumerate(usable)
                    if f.transform
                ],
                label="解码与重采样",
                progress_range=(0.02, 0.42),
                on_result=progressive.add,
                max_parallel=warp_parallel,
                store=str(store),
                camera=transforms.camera,
                view=None if view is None or view.native else view,
                width=width,
                height=height,
                chunk=tile,
                white_balance=proxies.settings.white_balance,
                interpolation=params.interpolation,
                correction_model=model,
                mask_path=mask_path,
                hot_pixels=proxies.hot_pixel_map(),
                calibration=proxies.calibration_frames(),
            )
            if merge.device != "cpu":
                ctx.release_workers()
            ids = [f.id for f in usable]
            sky_region = mask.load() >= 0.9 if mask.has_ground else None
            if model is not None and model.encoding is not None:
                scale, offset = encoding_terms(model.encoding)
                scales = [[scale] * 3 for _ in ids]
                offsets = [[offset] * 3 for _ in ids]
            else:
                scales, offsets = normalization_terms(
                    proxies,
                    ids,
                    transforms.reference,
                    params.normalization,
                    sky_region,
                    ctx=ctx,
                    progress_range=(0.42, 0.45),
                )
            weights = self._weights(
                get_input(inputs, "analysis", FrameAnalysis), ids, scales, params.weighting
            )
            if weights is not None:
                ctx.metric("weight_min", min(weights))
                ctx.metric("weight_max", max(weights))
                ctx.log.info(
                    "按帧质量加权",
                    weighting=params.weighting,
                    weight_min=round(min(weights), 3),
                    weight_max=round(max(weights), 3),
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
            devices = merge_tiles(
                ctx,
                tiles,
                merge=merge,
                n_frames=n,
                label="合并",
                progress_range=(0.45, 0.96),
                store=str(store),
                scales=scales,
                offsets=offsets,
                method=method,
                kappa=params.kappa,
                result_path=str(result_path),
                coverage_path=str(coverage_path),
                weights=weights,
            )
            ctx.metric("cuda_tiles", sum(d == "cuda" for d in devices))
            ctx.metric("metal_tiles", sum(d == "metal" for d in devices))
            ctx.metric("cpu_tiles", sum(d == "cpu" for d in devices))
            ctx.progress(0, 1, "保存堆栈与估计噪声", fraction=0.965)
            np.load(result_path, mmap_mode="r+").flush()
            np.load(coverage_path, mmap_mode="r+").flush()
            ctx.check_cancelled()
            ref_pos = ids.index(transforms.reference) if transforms.reference in ids else 0
            gain = self._noise_gain(store, ref_pos, result_path, width, height, scales, offsets)
        finally:
            ctx.progress(0, 1, "清理重采样临时文件", fraction=0.975)
            shutil.rmtree(store, ignore_errors=True)
            if mask_path is not None:
                Path(mask_path).unlink(missing_ok=True)

        ctx.progress(0, 1, "生成堆栈预览", fraction=0.985)
        ctx.check_cancelled()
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
        ctx.progress(1, 1, "保存堆栈产物", fraction=0.99)
        return {
            "image": ImageLayer(file="result.npy", width=width, height=height, channels=3),
            "coverage": StackCoverage(
                file="coverage.npy",
                width=width,
                height=height,
                channels=1,
                frames=[f.id for f in usable],
                reference=transforms.reference,
            ),
        }

    @staticmethod
    def _weights(
        analysis: FrameAnalysis, ids: list[str], scales: list[list[float]], mode: Weighting
    ) -> list[float] | None:
        """逐帧权重；噪声按归一化的缩放换算（additive_scale 时各帧噪声被放大或缩小）。"""
        quality = {q.id: q for q in analysis.frames}
        if mode == "none" or any(fid not in quality for fid in ids):
            return None
        noise = [quality[fid].noise * float(np.mean(s)) for fid, s in zip(ids, scales, strict=True)]
        fwhm = [quality[fid].fwhm for fid in ids]
        weights = quality_weights(noise, fwhm, mode)
        return None if weights is None else [round(float(w), 4) for w in weights]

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


RejectBand = tuple[float, float, float, float, float]
_SKIP_FLAGS = frozenset({"blurry", "trailed"})


def _frame_rejections(candidates: MeteorCandidates) -> dict[str, list[RejectBand]]:
    """各帧要从天空堆栈中剔除的线段带（本帧像素坐标）：全部候选，与审核结果无关。

    线宽的 1.5 倍、至少 6 像素半宽；在源坐标中剔除，整夜任一时刻的帧都适用，与输出视角无关。
    """
    out: dict[str, list[RejectBand]] = {}
    for c in candidates.candidates:
        out.setdefault(c.frame_id, []).append((*c.frame_segment, max(6.0, 1.5 * c.width)))
    return out


def _without_flagged(
    ctx: OpContext, usable: list[FrameAlignment], analysis: FrameAnalysis, reference: str
) -> list[FrameAlignment]:
    flags = {q.id: set(q.flags) for q in analysis.frames}
    kept = [f for f in usable if f.id == reference or not (flags.get(f.id, set()) & _SKIP_FLAGS)]
    if len(kept) < len(usable):
        ctx.metric("frames_flagged", len(usable) - len(kept))
        ctx.log.info("排除模糊 / 拖线帧", frames=len(usable) - len(kept))
    return kept


def _corrections(
    ctx: OpContext,
    atlas: SkyAtlas | None,
    usable: list[FrameAlignment],
    rejects: Mapping[str, list[RejectBand]],
    transforms: TransformSet,
) -> tuple[CorrectionModel | None, dict[str, FrameCorrection]]:
    """由全序列天空构造各帧的源坐标校正；没有全序列天空时只剔除线段带。"""
    if atlas is None or not atlas.frames:
        return None, {f.id: FrameCorrection(rejects=tuple(rejects.get(f.id, ()))) for f in usable}
    index = atlas.frame_index()
    vignetting = atlas.vignetting_model()
    max_gain = 1.0
    if vignetting is not None:
        corners = [(0.0, 0.0), (atlas.width - 1.0, atlas.height - 1.0)]
        max_gain = max(float(vignetting.gain(x, y)) for x, y in corners)
        max_gain = max(max_gain, float(vignetting.gain(atlas.width - 1.0, 0.0)))
        max_gain = max(max_gain, float(vignetting.gain(0.0, atlas.height - 1.0)))
    has_background = any(f.background for f in atlas.frames)
    static_file = None if atlas.static is None else str(atlas.path(atlas.static))
    corrected = has_background or vignetting is not None or static_file is not None
    # 校正后的值可能为负（扣背景）或超过 1（暗角增益），编码区间留足余量
    encoding = (-0.25, 1.3 * max_gain + 0.3) if corrected else None
    model = CorrectionModel(
        order=atlas.order,
        width=transforms.width,
        height=transforms.height,
        vignetting=None
        if vignetting is None
        else (vignetting.a, vignetting.b, vignetting.cx, vignetting.cy, vignetting.radius),
        clear_file=None if atlas.valid is None else str(atlas.path(atlas.valid)),
        encoding=encoding,
        static_file=static_file,
    )
    missing = 0
    out: dict[str, FrameCorrection] = {}
    for f in usable:
        i = index.get(f.id)
        if i is None:
            missing += 1
        out[f.id] = FrameCorrection(
            background=None if i is None else atlas.frames[i].background or None,
            clear_index=i,
            rejects=tuple(rejects.get(f.id, ())),
        )
    if missing:
        ctx.log.warning("部分帧不在全序列天空中，不扣除背景", frames=missing)
    ctx.metric("vignetting_max_gain", max_gain)
    return model, out


def ground_shift(
    item: tuple[str, str], *, reference: str, y0: int, y1: int
) -> tuple[str, float, float, float]:
    """计算进程中执行：代理图上估计一帧地景相对参考帧的平移（代理像素）。"""
    frame_id, proxy = item
    rgb = np.load(proxy, mmap_mode="r")[y0:y1]
    lum = (np.asarray(rgb, dtype=np.float32).mean(axis=2) / 65535.0).astype(np.float32)
    t = estimate_translation(np.load(reference), highpass(lum))
    return frame_id, t.dx, t.dy, t.response


def ground_band_rows(mask: npt.NDArray[np.float32]) -> tuple[int, int] | None:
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


_MIN_GROUND_ROWS = 32  # 代理图上可用于估计地景平移的地景行数下限
_TRACKED_MARGIN = 1 / 300  # 跟踪模式下天空蒙版向天空一侧多收的比例（画宽），吸收地景平移估计的误差
_SKY_SOURCE_THRESHOLD = 0.95  # 天空堆栈只取蒙版高置信度的天空（与全序列天空一致）
_SKY_SOURCE_MARGIN = 1 / 1000  # 再向天空一侧内缩的比例（画宽），吸收蒙版边缘的定位误差
_MIN_TRACK_RESPONSE = 0.2


def sky_source_mask(mask: npt.NDArray[np.float32], margin_px: float) -> npt.NDArray[np.uint8]:
    """天空堆栈的取样蒙版：只取高置信度天空，再向天空一侧内缩 ``margin_px``（蒙版像素）。

    软蒙版的过渡带常压在树梢、细枝上；星空转动时这条带扫过天球，若按 0.5 取样，被照亮的枝叶
    会混进天空堆栈拖成条纹。天空处在过渡带的位置在别的帧里多半落在开阔天空，覆盖不足时由合成
    用显示时刻的那一帧补齐。

    Args:
        mask: ``(h, w)`` float32，1 = 天空。
        margin_px: 非负，蒙版分辨率的像素数。

    Returns:
        ``(h, w)`` uint8，255 = 可取样的天空。
    """
    strict = (mask >= _SKY_SOURCE_THRESHOLD).astype(np.float32)
    return np.asarray(erode_sky(strict, margin_px) * 255, dtype=np.uint8)


def _source_mask(ctx: OpContext, mask: SkyMask, tracked: bool) -> Path:
    """写出天空堆栈的取样蒙版。

    固定机位：星空相对相机转动，过渡带会扫过天球，只取高置信度天空（见 :func:`sky_source_mask`）。
    跟踪拍摄：星空相对相机不动，过渡带不扫过天空；沿用软蒙版并向天空一侧多收一点，地景平移估计
    有误差时也不让地景混进来（收得太狠会让地平线上方在所有帧里都没有样本）。
    """
    data = mask.load()
    if tracked:
        shrunk = erode_sky(data, _TRACKED_MARGIN * mask.mask_width)
        source = np.round(shrunk * 255).astype(np.uint8)
    else:
        source = sky_source_mask(data, _SKY_SOURCE_MARGIN * mask.mask_width)
    path = ctx.workdir / "_sky_source_mask.npy"
    np.save(path, source)
    return path


def tracked_ground_offsets(
    ctx: OpContext,
    proxies: ProxyFrames,
    mask: SkyMask,
    ground_id: str,
    frame_ids: list[str],
) -> dict[str, tuple[float, float]]:
    """跟踪拍摄时，各帧地景相对地景帧的平移（全分辨率像素）。

    在代理图上取整行都是地景的最下方一段，带通后与地景帧做互相关（与地景平移微对齐相同的方法）。
    相关太弱的帧按时间顺序用相邻帧的结果线性插值（地景随时间匀速转动）。
    """
    band = ground_band_rows(mask.load())
    by_id = {p.id: p for p in proxies.frames}
    if band is None or ground_id not in by_id:
        ctx.log.warning("可用于估计地景运动的地景太少，跟踪模式按地景静止处理")
        return {}
    y0, y1 = band
    ref = by_id[ground_id]
    ref_rgb = np.load(proxies.path(ref.file), mmap_mode="r")[y0:y1]
    ref_lum = (np.asarray(ref_rgb, dtype=np.float32).mean(axis=2) / 65535.0).astype(np.float32)
    ref_file = ctx.workdir / "_track_ref.npy"
    np.save(ref_file, highpass(ref_lum))
    try:
        results = ctx.map(
            ground_shift,
            [(fid, str(proxies.path(by_id[fid].file))) for fid in frame_ids if fid in by_id],
            label="估计地景运动",
            progress_range=(0.0, 0.02),
            reference=str(ref_file),
            y0=y0,
            y1=y1,
        )
    finally:
        ref_file.unlink(missing_ok=True)
    order = {fid: i for i, fid in enumerate(frame_ids)}
    good = [(order[fid], dx, dy) for fid, dx, dy, r in results if r >= _MIN_TRACK_RESPONSE]
    if not good:
        ctx.log.warning("地景运动估计失败，跟踪模式按地景静止处理")
        return {}
    pos = np.array([g[0] for g in good], dtype=np.float64)
    out: dict[str, tuple[float, float]] = {}
    largest = 0.0
    for fid, dx, dy, response in results:
        if response < _MIN_TRACK_RESPONSE:
            dx = float(np.interp(order[fid], pos, [g[1] for g in good]))
            dy = float(np.interp(order[fid], pos, [g[2] for g in good]))
        scale = by_id[fid].scale
        out[fid] = (dx / scale, dy / scale)
        largest = max(largest, math.hypot(dx, dy) / scale)
    ctx.metric("ground_motion_max_px", largest)
    ctx.log.info("跟踪模式：地景运动", frames=len(out), max_shift_px=round(largest, 1))
    return out
