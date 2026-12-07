"""stack_ground：固定机位的地景堆栈（algorithms.md §8.2）。

地景不随天球转动，各帧同一像素即同一景物：只取地景所在的行（地平线以下），全分辨率解码后
写入临时 zarr，再逐块合并。默认 κσ 裁剪可去掉车灯、手电等瞬时光。

三脚架微动、快门震动会让整幅画面平移零点几到几个像素：先在代理图上估计每帧地景相对几何基准的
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

from tentaikansoku.core.align.translation import highpass, shift_image
from tentaikansoku.core.calibration import CalibrationFrames
from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.hotpixels import HotPixelMap
from tentaikansoku.core.io import load_linear_u16
from tentaikansoku.core.stack.combine import StackMethod, resolve_method
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.alignment import FrameSelectionInput, TransformSet
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.frames import (
    FrameIndex,
    FrameInfo,
    GroundFramesInput,
    ProxyFrames,
    WhiteBalance,
    median_time_frame,
    time_window,
)
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input, get_optional_input
from tentaikansoku.pipeline.operators.stack import (
    Normalization,
    StackDevice,
    downscale,
    ground_band_rows,
    ground_shift,
    merge_settings,
    merge_tiles,
    normalization_terms,
)
from tentaikansoku.pipeline.segmentation import SkyMask
from tentaikansoku.pipeline.stacking import StackCoverage, select_ground_frames

_DECODE_BYTES_PER_PIXEL = 22  # 解码 + 平移副本，不重采样，比天空堆栈省（实测 + 余量）
_PREVIEW_LONG_EDGE = 2048
_MIN_SHIFT_PX = 0.3  # 小于此平移（全分辨率像素）不做，避免插值带来的轻微模糊
_MIN_RESPONSE = 0.3  # 相关系数低于此值：地景纹理不足或变化太大，平移不可信
_MAX_SHIFT_FRACTION = 0.05  # 超过画宽 5% 的平移视为相机被移动，不做微对齐


class GroundParams(BaseModel):
    max_frames: int = Field(
        1,
        ge=0,
        le=10000,
        title="最多堆栈帧数",
        description="地景最多使用的帧数；默认 1，择优使用单张地景。增加数量可堆栈降噪，"
        "但可能混合植物运动与光照变化；0 表示时间窗口内不限量。"
        "先在基准附近最近的两倍数量候选中，"
        "按地景纹理、噪声、光照与运动一致性择优，不使用星点评分。指定地景帧不受时间窗口限制，"
        "但同样受此数量上限约束。设为 1 可选择单张地景。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "number"}},
    )
    device: StackDevice = Field(
        "auto",
        title="合并计算设备",
        description="自动：Apple Silicon 使用 Metal，其他平台沿用 CUDA；"
        "依赖、设备或内存不可用时回退 CPU。可显式选择 CUDA、Metal 或 CPU；解码仍在 CPU 执行。",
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
    match_brightness: bool = Field(
        True,
        title="地景帧亮度匹配",
        description="指定了地景帧（如蓝调时刻的低 ISO 地景）时，按代理图把地景帧的地景亮度缩放到"
        "与序列一致，避免地景比天空亮得突兀。关闭则保留地景帧原有的亮度。",
    )
    window_minutes: float = Field(
        60.0,
        ge=0.0,
        le=1440.0,
        title="时间窗口（分钟）",
        description="只用拍摄时间在天空基准帧前后各一半窗口内的帧合成地景；"
        "0 表示全部。整夜序列不必全部参与（降噪早已足够，还会混进暮光与车灯）；"
        "指定的地景帧不受限制。",
        json_schema_extra={"x-ui": {"widget": "number"}},
    )
    micro_align: bool = Field(
        True,
        title="平移微对齐",
        description="估计每帧地景相对天空基准帧（指定地景时为首张地景帧）的整体平移，"
        "超过 0.3 像素的帧"
        "先平移对齐再合并。地景纹理太少时自动跳过。",
        json_schema_extra={"x-ui": {"basic": True}},
    )


def _read_ground(
    item: tuple[int, str, float, float],
    *,
    store: str,
    top: int,
    chunk: int,
    white_balance: WhiteBalance,
    hot_pixels: HotPixelMap | None = None,
    calibration: CalibrationFrames | None = None,
) -> None:
    """计算进程中执行：解码一帧（修复热像素），按需平移对齐，把地平线以下的行写入 zarr。

    ``item`` 为 ``(层号, 源文件, dx, dy)``，平移量为全分辨率像素（0 表示不平移）。
    """
    index, source, dx, dy = item
    image = load_linear_u16(
        Path(source),
        white_balance=white_balance,
        hot_pixels=hot_pixels,
        calibration=calibration,
    )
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
    version: ClassVar[int] = 9  # 默认择优单帧地景，按需增加堆栈数量
    title: ClassVar[str] = "地景堆栈"
    description: ClassVar[str] = (
        "默认择优使用单张地景；增加堆栈数量可降噪，并去除车灯等瞬时光。"
        "三脚架微动时先做平移微对齐。"
        "指定了地景帧时只用它们（可与序列做亮度匹配）。只处理地平线以下的部分；没有地景时跳过。"
    )
    params_model = GroundParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "frames": FrameIndex,
        "proxies": ProxyFrames,
        "mask": SkyMask,
        "selection": FrameSelectionInput,
        "ground_frames": GroundFramesInput,
        "transforms": TransformSet,
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset({"transforms"})
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "image": ImageLayer,
        "coverage": StackCoverage,
    }

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: GroundParams
    ) -> Mapping[str, Artifact]:
        index = get_input(inputs, "frames", FrameIndex)
        proxies = get_input(inputs, "proxies", ProxyFrames)
        mask = get_input(inputs, "mask", SkyMask)
        selection = get_input(inputs, "selection", FrameSelectionInput)
        excluded = set(selection.excluded)
        sequence = [f for f in index.frames if f.id not in excluded]
        transforms = get_optional_input(inputs, "transforms", TransformSet)
        reference_id = transforms.reference if transforms else selection.reference
        center = next((f for f in sequence if f.id == reference_id), None) or median_time_frame(
            sequence
        )
        allowed = time_window(sequence, center, params.window_minutes)
        if allowed is not None and len(allowed) < len(sequence):
            ctx.log.info(
                "时间窗口外的帧不参与地景堆栈",
                frames=len(sequence) - len(allowed),
                window_minutes=params.window_minutes,
            )
            sequence = [f for f in sequence if f.id in allowed]
        chosen = set(get_input(inputs, "ground_frames", GroundFramesInput).frames)
        designated = [f for f in index.frames if f.id in chosen]  # 指定的地景帧不受剔除影响
        frames = designated or sequence
        if not frames:
            raise ValueError("没有可堆栈的帧")
        if designated:
            ctx.log.info("使用指定的地景帧", frames=len(designated))
        reference = designated[0].id if designated else (center.id if center else frames[0].id)
        ctx.metric("frames_available", len(frames))
        before_selection = len(frames)
        frames = select_ground_frames(ctx, frames, proxies, mask, reference, params.max_frames)
        ctx.metric("frames_not_selected", before_selection - len(frames))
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
            "coverage": StackCoverage(
                file="coverage.npy",
                width=width,
                height=height,
                channels=1,
                frames=[f.id for f in frames] if top < height else [],
                reference=reference,
            ),
        }
        if top >= height:
            ctx.log.info("没有地景，跳过地景堆栈")
            ctx.metric("frames_stacked", 0)
            return outputs

        n = len(frames)
        rows = height - top
        method = resolve_method(params.method, n)
        merge = merge_settings(ctx, n, params.tile_size, params.device)
        tile = merge.tile
        ctx.metric("merge_cuda", int(merge.device == "cuda"))
        ctx.metric("merge_metal", int(merge.device == "metal"))
        ctx.metric("merge_parallelism", merge.parallelism)
        ctx.metric("tile_size", tile)
        parallel = max(1, int(ctx.memory_budget // (width * height * _DECODE_BYTES_PER_PIXEL)))
        ctx.log.info("开始地景堆栈", frames=n, method=method, rows=f"{top}–{height}", tile=tile)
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
                progress_range=(0.02, 0.32),
                max_parallel=parallel,
                store=str(store),
                top=top,
                chunk=tile,
                white_balance=proxies.settings.white_balance,
                hot_pixels=proxies.hot_pixel_map(),
                calibration=proxies.calibration_frames(),
            )
            if merge.device != "cpu":
                ctx.release_workers()
            ground_region = mask.load() <= 0.1
            scales, offsets = normalization_terms(
                proxies,
                [f.id for f in frames],
                reference,
                params.normalization,
                ground_region,
                ctx=ctx,
                progress_range=(0.32, 0.35),
            )
            tiles = [
                (y, min(rows, y + tile), x, min(width, x + tile))
                for y in range(0, rows, tile)
                for x in range(0, width, tile)
            ]
            devices = merge_tiles(
                ctx,
                tiles,
                merge=merge,
                n_frames=n,
                label="合并地景",
                progress_range=(0.35, 0.96),
                store=str(store),
                scales=scales,
                offsets=offsets,
                method=method,
                kappa=params.kappa,
                result_path=str(result_path),
                coverage_path=str(coverage_path),
                row_offset=top,
            )
            ctx.metric("cuda_tiles", sum(d == "cuda" for d in devices))
            ctx.metric("metal_tiles", sum(d == "metal" for d in devices))
            ctx.metric("cpu_tiles", sum(d == "cpu" for d in devices))
            ctx.progress(0, 1, "保存地景堆栈", fraction=0.965)
            np.load(result_path, mmap_mode="r+").flush()
            np.load(coverage_path, mmap_mode="r+").flush()
            ctx.check_cancelled()
        finally:
            ctx.progress(0, 1, "清理地景临时文件", fraction=0.975)
            shutil.rmtree(store, ignore_errors=True)

        ctx.progress(0, 1, "匹配地景亮度与生成预览", fraction=0.985)
        ctx.check_cancelled()
        if designated and params.match_brightness:
            self._match_brightness(ctx, proxies, mask, designated, sequence, result_path, top)
        result = np.load(result_path, mmap_mode="r")
        ground_view = np.asarray(result[top:], dtype=np.float32)
        ctx.preview("ground", auto_stretch(downscale(ground_view, _PREVIEW_LONG_EDGE)))
        ctx.metric("frames_stacked", n)
        ctx.log.info("地景堆栈完成", frames=n, method=method, shifted=len(shifts))
        ctx.progress(1, 1, "保存地景产物", fraction=0.99)
        return outputs

    @staticmethod
    def _match_brightness(
        ctx: OpContext,
        proxies: ProxyFrames,
        mask: SkyMask,
        designated: list[FrameInfo],
        sequence: list[FrameInfo],
        result_path: Path,
        top: int,
    ) -> None:
        """把地景帧的地景亮度缩放到与序列一致（代理图地景区域中值之比，逐通道）。"""
        others = [f for f in sequence if f.id not in {d.id for d in designated}]
        if not others:
            return
        region = mask.load() <= 0.1
        by_id = {p.id: p for p in proxies.frames}

        def level(frames: list[FrameInfo]) -> npt.NDArray[np.float64] | None:
            values = []
            for f in frames:
                if f.id not in by_id:
                    continue
                rgb = np.load(proxies.path(by_id[f.id].file))
                if region.shape != rgb.shape[:2] or not region.any():
                    return None
                values.append(np.median(rgb[region].astype(np.float64), axis=0))
            return np.median(np.stack(values), axis=0) if values else None

        ground_level, sequence_level = level(designated), level(others)
        if ground_level is None or sequence_level is None:
            return
        gain = np.clip(sequence_level / np.maximum(ground_level, 1.0), 0.05, 20.0)
        out = np.load(result_path, mmap_mode="r+")
        for y0 in range(top, out.shape[0], 512):
            y1 = min(out.shape[0], y0 + 512)
            out[y0:y1] = np.asarray(out[y0:y1]) * gain.astype(np.float32)
        out.flush()
        ctx.metric("ground_gain", float(gain.mean()))
        ctx.log.info("地景帧亮度匹配", gain=[round(float(g), 3) for g in gain])

    def _estimate_shifts(
        self,
        ctx: OpContext,
        frames: list[FrameInfo],
        proxies: ProxyFrames,
        mask: SkyMask,
        reference: str,
    ) -> dict[str, tuple[float, float]]:
        """平移微对齐：每帧地景相对参考帧的平移（全分辨率像素），只返回需要平移的帧。"""
        band = ground_band_rows(mask.load())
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
                progress_range=(0.01, 0.02),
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
