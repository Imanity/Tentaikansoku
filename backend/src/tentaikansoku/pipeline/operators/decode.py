"""decode：检测热像素，生成代理图与显示图（algorithms.md §2，ADR-0006）。

本步骤只生成代理分辨率的线性数据。全分辨率由下游算子按 :class:`DecodeSettings`（含坏点表）
直接从源文件解码。
"""

from __future__ import annotations

import shutil
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.errors import TentaikansokuError
from tentaikansoku.core.hotpixels import (
    SCORE_SCALE,
    HotPixelMap,
    excess_score,
    find_hot_pixels,
)
from tentaikansoku.core.io import load_linear, read_cfa
from tentaikansoku.core.io.encode import write_jpeg
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import (
    DecodeSettings,
    FrameIndex,
    FrameInfo,
    HotPixelInfo,
    ProxyFrame,
    ProxyFrames,
    WhiteBalance,
)
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input

_MIN_HOT_PIXEL_FRAMES = 3
_SCORE_BYTES_PER_PIXEL = 14  # CFA 副本 + 各相位的 float32 中间量 + int8 输出（实测 + 余量）
_BAND_ROWS = 512
_HOT_PIXEL_FILE = "hot_pixels.npy"


class DecodeParams(BaseModel):
    white_balance: WhiteBalance = Field(
        "camera",
        title="白平衡",
        description="camera：使用相机记录的白平衡；daylight：固定日光白平衡（整段序列颜色一致）。"
        "仅对 RAW 生效。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "select"}},
    )
    proxy_size: int = Field(
        2048,
        ge=1024,
        le=4096,
        title="代理图长边",
        description="代理图（用于预览、交互与快速检测）的长边像素数。越大越清晰，占用磁盘越多。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 256}},
    )
    hot_pixels: bool = Field(
        True,
        title="热像素修复",
        description="从序列本身检测热像素 / 坏点：在多帧中位置固定、且与相邻像素孤立的异常像素。"
        "在去马赛克前用同色邻域中值替换。固定机位的地景不对齐，热像素无法靠 σ 裁剪去除。"
        "仅对 Bayer RAW 生效，至少需要 3 帧。",
        json_schema_extra={"x-ui": {"basic": True}},
    )
    hot_pixel_frames: int = Field(
        16,
        ge=3,
        le=64,
        title="热像素检测帧数",
        description="均匀抽取多少帧用于检测。帧数越多，能发现的暖像素越弱，耗时也越长。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 1}},
    )


def _decode_one(
    frame: FrameInfo,
    *,
    out_dir: str,
    white_balance: WhiteBalance,
    proxy_size: int,
    hot_pixels: HotPixelMap | None,
) -> ProxyFrame:
    """计算进程中执行：半尺寸解码 → 缩放到代理尺寸 → 保存线性 uint16 与拉伸后的 JPEG。"""
    rgb = load_linear(
        Path(frame.source), white_balance=white_balance, half_size=True, hot_pixels=hot_pixels
    )
    h, w = rgb.shape[:2]
    scale = min(1.0, proxy_size / max(h, w))
    if scale < 1.0:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        rgb = np.asarray(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), dtype=np.float32)
    ph, pw = rgb.shape[:2]
    out = Path(out_dir)
    file, view = f"proxy/{frame.id}.npy", f"view/{frame.id}.jpg"
    (out / "proxy").mkdir(exist_ok=True)
    np.save(out / file, (np.clip(rgb, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16))
    write_jpeg(out / view, auto_stretch(rgb), quality=90)
    workers.log("debug", "代理图已生成", frame_id=frame.id, size=f"{pw}x{ph}")
    return ProxyFrame(
        id=frame.id, file=file, view=view, width=pw, height=ph, scale=pw / frame.width
    )


def hot_pixel_score(item: tuple[int, str], *, out_dir: str) -> tuple[int, int] | None:
    """计算进程中执行：读取一帧的 CFA，把离群分数写入 ``<out_dir>/<序号>.npy``。

    Returns:
        有效区尺寸 ``(H, W)``；非 Bayer 或无法读取时返回 ``None``（该帧不参与检测）。
    """
    index, source = item
    try:
        cfa = read_cfa(Path(source))
    except TentaikansokuError as exc:
        workers.log("warning", "热像素检测跳过该帧", frame=Path(source).name, reason=str(exc))
        return None
    if cfa is None:
        return None
    np.save(Path(out_dir) / f"{index}.npy", excess_score(cfa))
    return (int(cfa.shape[0]), int(cfa.shape[1]))


def hot_pixel_band(
    rows: tuple[int, int], *, files: list[str], height: int
) -> npt.NDArray[np.int32]:
    """计算进程中执行：对一段行取多帧平均分数并找出坏点（上下各多读 1 行判断孤立）。

    Returns:
        ``(K, 2)`` int32 坏点 ``(y, x)``，整幅坐标，只含 ``rows`` 范围内的行。
    """
    y0, y1 = rows
    lo, hi = max(0, y0 - 1), min(height, y1 + 1)
    total: npt.NDArray[np.int32] | None = None
    for file in files:
        band = np.load(file, mmap_mode="r")[lo:hi]
        if total is None:
            total = np.zeros(band.shape, dtype=np.int32)
        total += band
    assert total is not None
    mean = total.astype(np.float32) / np.float32(SCORE_SCALE * len(files))
    coords = find_hot_pixels(mean, len(files))
    coords[:, 0] += lo
    keep = (coords[:, 0] >= y0) & (coords[:, 0] < y1)
    return np.ascontiguousarray(coords[keep])


def sample_evenly[T](items: list[T], limit: int) -> list[T]:
    """均匀抽取至多 ``limit`` 个（保持顺序，包含首尾）。"""
    if len(items) <= limit:
        return list(items)
    picks = np.unique(np.linspace(0, len(items) - 1, limit).round().astype(int))
    return [items[i] for i in picks]


class DecodeOperator(Operator[DecodeParams]):
    id: ClassVar[str] = "decode"
    version: ClassVar[int] = 2
    title: ClassVar[str] = "解码"
    description: ClassVar[str] = (
        "从序列中检测热像素，把每帧解码为线性数据并生成代理图（RAW 跳过去马赛克的半尺寸快速解码）"
        "与显示用的拉伸图。全分辨率在后续步骤中按同样的解码选项（含热像素修复）直接从源文件解码，"
        "不占用缓存。"
    )
    params_model = DecodeParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {"frames": FrameIndex}
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"proxies": ProxyFrames}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: DecodeParams
    ) -> Mapping[str, Artifact]:
        index = get_input(inputs, "frames", FrameIndex)
        hot_info = self._detect_hot_pixels(ctx, index, params) if params.hot_pixels else None
        hot_map: HotPixelMap | None = None
        if hot_info is not None and hot_info.count:
            coords = np.load(ctx.workdir / hot_info.file)
            hot_map = HotPixelMap(coords, (hot_info.sensor_height, hot_info.sensor_width))
        ctx.log.info(
            "开始解码",
            frames=len(index.frames),
            white_balance=params.white_balance,
            proxy_size=params.proxy_size,
            hot_pixels=0 if hot_map is None else len(hot_map),
        )
        proxies = ctx.map(
            _decode_one,
            index.frames,
            label="解码",
            out_dir=str(ctx.workdir),
            white_balance=params.white_balance,
            proxy_size=params.proxy_size,
            hot_pixels=hot_map,
        )
        ctx.log.info("解码完成", frames=len(proxies))
        settings = DecodeSettings(white_balance=params.white_balance, hot_pixels=hot_info)
        return {"proxies": ProxyFrames(settings=settings, frames=proxies)}

    def _detect_hot_pixels(
        self, ctx: OpContext, index: FrameIndex, params: DecodeParams
    ) -> HotPixelInfo | None:
        raws = [f for f in index.frames if f.kind == "raw"]
        if len(raws) < _MIN_HOT_PIXEL_FRAMES:
            ctx.log.info("RAW 帧太少，跳过热像素检测", raw_frames=len(raws))
            return None
        sample = sample_evenly(raws, params.hot_pixel_frames)
        pixels = max(f.width * f.height for f in sample)
        parallel = max(1, int(ctx.memory_budget // (pixels * _SCORE_BYTES_PER_PIXEL)))
        score_dir = ctx.workdir / "_hot_pixels"
        score_dir.mkdir(exist_ok=True)
        try:
            shapes = ctx.map(
                hot_pixel_score,
                [(i, f.source) for i, f in enumerate(sample)],
                label="热像素检测",
                max_parallel=parallel,
                out_dir=str(score_dir),
            )
            counted = Counter(s for s in shapes if s is not None)
            if not counted:
                ctx.log.info("没有 Bayer RAW，跳过热像素检测")
                return None
            shape, used = counted.most_common(1)[0]
            if used < _MIN_HOT_PIXEL_FRAMES:
                ctx.log.info("可用于热像素检测的帧太少，跳过", frames=used)
                return None
            if used < len(sample):
                ctx.log.warning(
                    "部分帧的传感器尺寸不同或不是 Bayer RAW，不参与热像素检测",
                    frames=len(sample) - used,
                )
            files = [str(score_dir / f"{i}.npy") for i, s in enumerate(shapes) if s == shape]
            height = shape[0]
            bands = [(y, min(height, y + _BAND_ROWS)) for y in range(0, height, _BAND_ROWS)]
            parts = ctx.map(hot_pixel_band, bands, label="热像素汇总", files=files, height=height)
        finally:
            shutil.rmtree(score_dir, ignore_errors=True)
        coords = np.concatenate(parts).astype(np.int32) if parts else np.zeros((0, 2), np.int32)
        np.save(ctx.workdir / _HOT_PIXEL_FILE, coords)
        ctx.metric("hot_pixel_count", len(coords))
        ctx.log.info("热像素检测完成", frames=len(files), count=len(coords))
        return HotPixelInfo(
            file=_HOT_PIXEL_FILE,
            sensor_width=shape[1],
            sensor_height=shape[0],
            count=len(coords),
            frames=len(files),
        )
