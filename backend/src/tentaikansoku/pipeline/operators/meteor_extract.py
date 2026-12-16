"""meteor_extract：缓存被接受流星的独立图像块（algorithms.md §10.2）。

对每颗流星：逐帧解码原片及前后相邻帧，只重采样流星附近的图像块；相邻帧中值作背景，再扣除
带外稳健空间背景。平滑信噪比决定正残差支持区，避免把噪声整带整流成亮底。
流星软带乘以天空蒙版（输出视角中被地景遮挡、以及在它所在帧中本就被地景遮挡的部分都不贴），
按亮度系数加到合成结果上。软带距离在流星所在帧的像素坐标中计算，投影弯曲不改变线宽。
两种贴回位置：

- **星空对齐**（stars，默认）：流星按其所在帧的天空位置贴到输出视角显示时刻的星空，同一辐射点的
  流星汇聚。全景视角覆盖整夜的星空，任一时刻的流星都能贴上；原相机视角下转出画面的贴不上；
- **地景对齐**（ground）：流星留在它在原片中的相机位置（再投影到输出视角），整夜的流星都在画面内，
  但辐射点不再汇聚。两种位置都使用相邻帧背景，以跟随天光和薄云的变化。
"""

from __future__ import annotations

import math
import shutil
import warnings
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.align.transform import Transform, relative_transform
from tentaikansoku.core.align.view import ComposedTransform
from tentaikansoku.core.calibration import CalibrationFrames
from tentaikansoku.core.hotpixels import HotPixelMap
from tentaikansoku.core.io import load_linear
from tentaikansoku.core.meteor_patch import positive_line_residual, remove_patch_background
from tentaikansoku.core.segment import sample_mask
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.alignment import CameraSpec, TransformSet, TransformSpec
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import FrameIndex, ProxyFrames, WhiteBalance
from tentaikansoku.pipeline.meteors import (
    MeteorCandidate,
    MeteorCandidates,
    MeteorLayer,
    MeteorPatch,
    MeteorReviewInput,
)
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input, get_optional_input
from tentaikansoku.pipeline.panorama import PanoramaView
from tentaikansoku.pipeline.segmentation import SkyMask

_DECODE_BYTES_PER_PIXEL = 16
_NEIGHBORS = 2  # 地景对齐：前后各取这么多帧作背景
Placement = Literal["stars", "ground"]
MeteorGeometry = tuple[str, float, float, float, float, float]
"""``(候选 ID, x0, y0, x1, y1, 线宽)``，流星所在帧的全分辨率像素坐标。"""
PasteItem = tuple[str, str, TransformSpec, list[tuple[str, TransformSpec]], list[MeteorGeometry]]
Bounds = tuple[int, int, int, int]


@dataclass(frozen=True)
class Geometry:
    """输出坐标与帧坐标的换算（可 pickle）：相机、输出视角、贴回位置。"""

    camera: CameraSpec | None
    view: PanoramaView | None
    placement: Placement

    def frame(self, spec: TransformSpec) -> Transform | None:
        """输出像素 → 流星所在帧像素；None 表示恒等（原相机视角下按地景对齐）。"""
        if self.placement == "ground":
            return None if self.view is None else self.view.ground_transform()
        if self.view is None:
            return spec.to_core(self.camera)
        return self.view.sky_transform(spec, self.camera)

    def neighbor(self, target: TransformSpec, other: TransformSpec) -> Transform:
        """输出像素 → 相邻帧像素：地景对齐时经流星所在帧换算，星空对齐时直接按星空。"""
        if self.placement == "ground":
            rel = relative_transform(target.to_core(self.camera), other.to_core(self.camera))
            outer = None if self.view is None else self.view.ground_transform()
            return rel if outer is None else ComposedTransform(outer, rel)
        if self.view is None:
            return other.to_core(self.camera)
        return self.view.sky_transform(other, self.camera)


def _apply(
    transform: Transform | None, gx: npt.NDArray[np.float32], gy: npt.NDArray[np.float32]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    if transform is None:
        return gx, gy
    sx, sy = transform.from_reference(gx.ravel(), gy.ravel())
    return (
        np.asarray(sx, dtype=np.float32).reshape(gx.shape),
        np.asarray(sy, dtype=np.float32).reshape(gx.shape),
    )


def output_box(
    seg: tuple[float, float, float, float],
    half: float,
    feather: float,
    width: int,
    height: int,
    transform: Transform | None,
) -> Bounds | None:
    """帧坐标中的流星线段在输出坐标中的外接框（折线逐点换算，投影弯曲也能包住）。"""
    if transform is None:
        return _box(seg, half, feather, width, height)
    x0, y0, x1, y1 = seg
    t = np.linspace(0.0, 1.0, 33)
    qx, qy = transform.to_reference(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
    qx, qy = np.asarray(qx, dtype=np.float64), np.asarray(qy, dtype=np.float64)
    ok = np.isfinite(qx) & np.isfinite(qy)
    if ok.sum() < 2:
        return None
    qx, qy = qx[ok], qy[ok]
    length = math.hypot(x1 - x0, y1 - y0)
    out_length = float(np.sum(np.hypot(np.diff(qx), np.diff(qy))))
    scale = max(1.0, out_length / length) if length > 1.0 else 1.0
    pad = math.ceil(scale * (half + feather) + 16)
    xa, xb = max(0, math.floor(qx.min()) - pad), min(width, math.ceil(qx.max()) + pad + 1)
    ya, yb = max(0, math.floor(qy.min()) - pad), min(height, math.ceil(qy.max()) + pad + 1)
    if xb - xa < 4 or yb - ya < 4:
        return None
    return xa, xb, ya, yb


@dataclass(frozen=True)
class SampleRequest:
    bounds: Bounds
    file: str
    transform: TransformSpec
    target: TransformSpec | None = None
    direct: bool = False


@dataclass(frozen=True)
class SourceSamples:
    source: str
    requests: tuple[SampleRequest, ...]


@dataclass(frozen=True)
class PreparedPatch:
    geometry: MeteorGeometry
    bounds: Bounds
    files: tuple[str, ...]


@dataclass(frozen=True)
class PreparedFrame:
    frame_id: str
    patches: tuple[PreparedPatch, ...]
    spec: TransformSpec


@dataclass(frozen=True)
class SourceMask:
    """流星所在帧（静止相机坐标）的天空蒙版：本就被地景遮挡的部分不贴。"""

    path: str
    width: int
    height: int


def _sample_plan(
    items: list[PasteItem], width: int, height: int, feather: float, geometry: Geometry
) -> tuple[list[SourceSamples], list[PreparedFrame]]:
    """按源文件分派裁切需求；输出帧与候选顺序保持不变。"""
    sources: dict[str, list[SampleRequest]] = {}
    frames = []
    ground = geometry.placement == "ground"
    for i, (fid, source, spec, neighbors, meteors) in enumerate(items):
        patches = []
        frame = geometry.frame(spec)
        for j, meteor in enumerate(meteors):
            _, x0, y0, x1, y1, line_width = meteor
            half = max(2.0, 1.2 * line_width)
            bounds = output_box((x0, y0, x1, y1), half, feather, width, height, frame)
            if bounds is None:
                continue
            files = []
            for slot, (path, transform) in enumerate([(source, spec), *neighbors]):
                file = f"_samples/{i}_{j}_{slot}.npy"
                files.append(file)
                request = SampleRequest(
                    bounds,
                    file,
                    transform,
                    target=spec if slot else None,
                    direct=ground and slot == 0 and frame is None,
                )
                sources.setdefault(path, []).append(request)
            patches.append(PreparedPatch(meteor, bounds, tuple(files)))
        frames.append(PreparedFrame(fid, tuple(patches), spec))
    return [SourceSamples(path, tuple(requests)) for path, requests in sources.items()], frames


def sample_source(
    item: SourceSamples,
    *,
    geometry: Geometry,
    white_balance: WhiteBalance,
    hot_pixels: HotPixelMap | None,
    calibration: CalibrationFrames | None,
    out_dir: str,
) -> None:
    """工作进程只解码一张源片，逐个写出所需 float32 小区域后释放原图。"""
    image = load_linear(
        Path(item.source),
        white_balance=white_balance,
        hot_pixels=hot_pixels,
        calibration=calibration,
    )
    for request in item.requests:
        workers.check_cancelled()
        xa, xb, ya, yb = request.bounds
        if request.direct:
            region = image[ya:yb, xa:xb]
        else:
            transform = (
                geometry.frame(request.transform)
                if request.target is None
                else geometry.neighbor(request.target, request.transform)
            )
            gx, gy = np.meshgrid(
                np.arange(xa, xb, dtype=np.float32), np.arange(ya, yb, dtype=np.float32)
            )
            region = _remap(image, *_apply(transform, gx, gy))
        np.save(Path(out_dir) / request.file, region)
        del region
    workers.log("debug", "已提取流星采样区", samples=len(item.requests))


def _temporal_samples(files: tuple[str, ...], out_dir: str) -> npt.NDArray[np.float32]:
    """逐条带求邻帧中值，避免把多张大区域同时载入内存；返回 (H, W, 3) float32 残差。"""
    region: npt.NDArray[np.float32] = np.load(Path(out_dir) / files[0])
    if len(files) == 1:
        return region
    residual = np.empty_like(region)
    with ExitStack() as opened:
        backgrounds = []
        for file in files[1:]:
            background = np.load(Path(out_dir) / file, mmap_mode="r")
            opened.callback(background._mmap.close)
            backgrounds.append(background)
        for row in range(0, len(region), 128):
            workers.check_cancelled()
            end = row + 128
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                median = np.nanmedian(np.stack([b[row:end] for b in backgrounds]), axis=0)
            residual[row:end] = region[row:end] - median.astype(np.float32)
    return residual


def finish_frame(
    item: PreparedFrame,
    *,
    geometry: Geometry,
    mask_path: str,
    width: int,
    height: int,
    feather: float,
    out_dir: str,
    source_mask: SourceMask | None = None,
) -> list[MeteorPatch]:
    """按原邻帧顺序合成背景、保存贴回块；大数组只通过临时文件传递。"""
    mask = np.load(mask_path).astype(np.float32) / 255.0
    frame = geometry.frame(item.spec)
    patches = []
    for prepared in item.patches:
        workers.check_cancelled()
        cid, x0, y0, x1, y1, line_width = prepared.geometry
        xa, xb, ya, yb = prepared.bounds
        residual = _temporal_samples(prepared.files, out_dir)
        gx, gy = np.meshgrid(
            np.arange(xa, xb, dtype=np.float32), np.arange(ya, yb, dtype=np.float32)
        )
        sx, sy = _apply(frame, gx, gy)
        patches.append(
            _save_patch(
                cid,
                residual,
                gx,
                gy,
                (x0, y0, x1, y1),
                max(2.0, 1.2 * line_width),
                feather,
                mask,
                width,
                height,
                (xa, ya),
                out_dir,
                source=(sx, sy),
                source_mask=source_mask,
                output_segment=_output_segment((x0, y0, x1, y1), frame),
            )
        )
    workers.log("debug", "已提取流星", frame_id=item.frame_id, meteors=len(patches))
    return patches


def extract_patches(
    ctx: OpContext, items: list[PasteItem], geometry: Geometry, **kwargs: Any
) -> list[list[MeteorPatch]]:
    """存在跨目标重复源时按源采样，否则保留直接提取，避免不必要的磁盘中转。"""
    width, height, feather = kwargs["width"], kwargs["height"], kwargs["feather"]
    sources, frames = _sample_plan(items, width, height, feather, geometry)
    requests = sum(1 + len(item[3]) for item in items)
    shared = len(sources) < requests
    ctx.metric("decode_requests", requests)
    ctx.metric("unique_decode_sources", len(sources))
    ctx.metric("decode_reuse", int(shared))
    if not shared:
        return ctx.map(
            paste_frame,
            items,
            label="提取流星",
            geometry=geometry,
            max_parallel=max(
                1, int(ctx.memory_budget // (2 * width * height * _DECODE_BYTES_PER_PIXEL))
            ),
            progress_range=(0.0, 0.9),
            **kwargs,
        )
    largest = max(
        (
            (p.bounds[1] - p.bounds[0]) * (p.bounds[3] - p.bounds[2])
            for f in frames
            for p in f.patches
        ),
        default=1,
    )
    directory = ctx.workdir / "_samples"
    directory.mkdir()
    try:
        ctx.map(
            sample_source,
            sources,
            label="解码流星所需帧",
            progress_range=(0.0, 0.7),
            max_parallel=max(1, int(ctx.memory_budget // (width * height * 24 + largest * 128))),
            geometry=geometry,
            **{k: kwargs[k] for k in ("white_balance", "hot_pixels", "calibration", "out_dir")},
        )
        finish = ("mask_path", "width", "height", "feather", "out_dir", "source_mask")
        return ctx.map(
            finish_frame,
            frames,
            label="提取流星",
            progress_range=(0.7, 0.9),
            max_parallel=max(1, int(ctx.memory_budget // (largest * 256))),
            geometry=geometry,
            **{k: kwargs[k] for k in finish if k in kwargs},
        )
    finally:
        shutil.rmtree(directory)


class ExtractParams(BaseModel):
    auto_accept: bool = Field(
        True,
        title="自动贴回高置信度流星",
        description="开启时，没有人工审核的高置信度流星默认贴回；关闭时只贴回在「流星」视图中"
        "接受过的。被否决的候选始终不贴回。",
        json_schema_extra={"x-ui": {"basic": True}},
    )
    feather: float = Field(
        2.0,
        ge=0.5,
        le=10.0,
        title="边缘柔化（像素）",
        description="流星软带边缘的过渡宽度（全分辨率像素）。",
    )
    placement: Placement = Field(
        "stars",
        title="贴回位置",
        description="stars：按星空对齐，流星贴到输出视角显示时刻的星空位置，同一辐射点的流星"
        "汇聚；全景视角覆盖整夜星空，原相机视角下星空转出画面的流星贴不上。ground：按地景对齐，"
        "流星留在它在原片中的相机位置，整夜的流星都在画面内，但辐射点不再汇聚。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "select"}},
    )


def _distance_to_segment(
    xs: npt.NDArray[np.float32], ys: npt.NDArray[np.float32], seg: tuple[float, float, float, float]
) -> npt.NDArray[np.float32]:
    x0, y0, x1, y1 = seg
    dx, dy = x1 - x0, y1 - y0
    length2 = max(dx * dx + dy * dy, 1e-9)
    t = np.clip(((xs - x0) * dx + (ys - y0) * dy) / length2, 0.0, 1.0)
    px, py = x0 + t * dx, y0 + t * dy
    return np.asarray(np.hypot(xs - px, ys - py), dtype=np.float32)


def _box(
    seg: tuple[float, float, float, float], half: float, feather: float, width: int, height: int
) -> tuple[int, int, int, int] | None:
    x0, y0, x1, y1 = seg
    pad = math.ceil(half + feather + 16)
    xa, xb = max(0, math.floor(min(x0, x1)) - pad), min(width, math.ceil(max(x0, x1)) + pad + 1)
    ya, yb = max(0, math.floor(min(y0, y1)) - pad), min(height, math.ceil(max(y0, y1)) + pad + 1)
    if xb - xa < 4 or yb - ya < 4:
        return None
    return xa, xb, ya, yb


def _save_patch(
    cid: str,
    residual: npt.NDArray[np.float32],
    gx: npt.NDArray[np.float32],
    gy: npt.NDArray[np.float32],
    seg: tuple[float, float, float, float],
    half: float,
    feather: float,
    mask: npt.NDArray[np.float32],
    width: int,
    height: int,
    origin: tuple[int, int],
    out_dir: str,
    *,
    source: tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]] | None = None,
    source_mask: SourceMask | None = None,
    output_segment: tuple[float, float, float, float] | None = None,
) -> MeteorPatch:
    """扣除流星外侧的稳健空间背景，只取软带内的正残差，乘以天空蒙版，存为图像块。

    ``seg`` 与 ``source``（各输出像素在流星所在帧中的坐标，缺省为输出坐标本身）同一坐标系：
    软带距离在帧坐标中计算。``mask`` 是输出坐标的天空蒙版，``source_mask`` 是帧坐标的。
    """
    sx, sy = (gx, gy) if source is None else source
    finite = np.isfinite(sx) & np.isfinite(sy)
    d = _distance_to_segment(np.nan_to_num(sx, nan=-1e6), np.nan_to_num(sy, nan=-1e6), seg)
    ring = (d > half + feather + 4) & np.isfinite(residual).all(axis=2) & finite
    clean = remove_patch_background(residual, ring)
    soft = np.clip((half + feather - d) / feather, 0.0, 1.0) * finite
    in_sky = sample_mask(mask, gx, gy, width, height)
    if source_mask is not None:
        frame_mask = np.load(source_mask.path).astype(np.float32) / 255.0
        in_sky = in_sky * sample_mask(
            frame_mask,
            np.nan_to_num(sx, nan=-1.0),
            np.nan_to_num(sy, nan=-1.0),
            source_mask.width,
            source_mask.height,
        )
    patch = positive_line_residual(clean, ring) * (soft * in_sky)[..., None]
    patch = np.nan_to_num(patch, nan=0.0)
    file = f"patches/{cid}.npy"
    (Path(out_dir) / "patches").mkdir(exist_ok=True)
    np.save(Path(out_dir) / file, patch.astype(np.float32))
    h, w = patch.shape[:2]
    return MeteorPatch(
        candidate=cid,
        x=origin[0],
        y=origin[1],
        width=w,
        height=h,
        file=file,
        segment=seg if output_segment is None else output_segment,
    )


def _output_segment(
    seg: tuple[float, float, float, float], transform: Transform | None
) -> tuple[float, float, float, float] | None:
    """帧坐标线段端点在输出坐标中的位置（界面标注用）；端点不可换算时为 None。"""
    if transform is None:
        return seg
    qx, qy = transform.to_reference([seg[0], seg[2]], [seg[1], seg[3]])
    values = [float(qx[0]), float(qy[0]), float(qx[1]), float(qy[1])]
    if not all(math.isfinite(v) for v in values):
        return None
    return values[0], values[1], values[2], values[3]


def _remap(
    image: npt.NDArray[np.float32], sx: npt.NDArray[np.float32], sy: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    return np.asarray(
        cv2.remap(
            image,
            np.nan_to_num(sx, nan=-1e6),
            np.nan_to_num(sy, nan=-1e6),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(np.nan, np.nan, np.nan),
        ),
        dtype=np.float32,
    )


def paste_frame(
    item: PasteItem,
    *,
    geometry: Geometry,
    mask_path: str,
    width: int,
    height: int,
    white_balance: WhiteBalance,
    hot_pixels: HotPixelMap | None,
    calibration: CalibrationFrames | None,
    feather: float,
    out_dir: str,
    source_mask: SourceMask | None = None,
) -> list[MeteorPatch]:
    """计算进程中执行：背景取相邻帧的逐像素中值，图像块按输出坐标保存。

    相邻帧逐帧解码，只把各流星附近的区域重采样到输出坐标后保留，解码图随即释放。
    """
    frame_id, source, spec, neighbors, meteors = item
    decode = {
        "white_balance": white_balance,
        "hot_pixels": hot_pixels,
        "calibration": calibration,
    }
    image = load_linear(Path(source), **decode)  # type: ignore[arg-type]
    frame = geometry.frame(spec)
    mask = np.load(mask_path).astype(np.float32) / 255.0
    boxes: list[
        tuple[
            str,
            tuple[float, float, float, float],
            float,
            Bounds,
            npt.NDArray[np.float32],
            npt.NDArray[np.float32],
            list[npt.NDArray[np.float32]],
        ]
    ] = []
    for cid, x0, y0, x1, y1, line_width in meteors:
        workers.check_cancelled()
        half = max(2.0, 1.2 * line_width)
        box = output_box((x0, y0, x1, y1), half, feather, width, height, frame)
        if box is None:
            continue
        xa, xb, ya, yb = box
        gx, gy = np.meshgrid(
            np.arange(xa, xb, dtype=np.float32), np.arange(ya, yb, dtype=np.float32)
        )
        boxes.append((cid, (x0, y0, x1, y1), half, box, gx, gy, []))
    for n_source, n_spec in neighbors:
        workers.check_cancelled()
        other = load_linear(Path(n_source), **decode)  # type: ignore[arg-type]
        rel = geometry.neighbor(spec, n_spec)
        for _, _, _, _, gx, gy, backgrounds in boxes:
            backgrounds.append(_remap(other, *_apply(rel, gx, gy)))
        del other
    patches: list[MeteorPatch] = []
    for cid, seg, half, (xa, xb, ya, yb), gx, gy, backgrounds in boxes:
        workers.check_cancelled()
        sx, sy = _apply(frame, gx, gy)
        if frame is None:
            region = np.asarray(image[ya:yb, xa:xb], dtype=np.float32)
        else:
            region = _remap(image, sx, sy)
        if backgrounds:
            with warnings.catch_warnings():  # 全为 NaN 的像素（相邻帧在此无数据）
                warnings.simplefilter("ignore", RuntimeWarning)
                background = np.nanmedian(np.stack(backgrounds), axis=0).astype(np.float32)
            residual = region - background
        else:  # 没有对齐的相邻帧：只减去外侧一圈的中值（软带内的星点会一起贴上）
            residual = region
        patches.append(
            _save_patch(
                cid,
                residual,
                gx,
                gy,
                seg,
                half,
                feather,
                mask,
                width,
                height,
                (xa, ya),
                out_dir,
                source=(sx, sy),
                source_mask=source_mask,
                output_segment=_output_segment(seg, frame),
            )
        )
    workers.log(
        "debug",
        "已提取流星",
        frame_id=frame_id,
        meteors=len(patches),
        placement=geometry.placement,
    )
    return patches


class MeteorExtractOperator(Operator[ExtractParams]):
    id: ClassVar[str] = "meteor_extract"
    version: ClassVar[int] = 2  # 输出视角（全景）坐标；软带距离与遮挡在帧坐标中判断
    title: ClassVar[str] = "流星提取"
    description: ClassVar[str] = (
        "从被接受流星的原帧及相邻背景提取独立图像块，按星空（默认）或地景位置换算到输出视角；"
        "被地景遮挡的部分不贴。结果独立缓存，调整缩星、流星亮度或显隐时不重新解码原片。"
    )
    params_model = ExtractParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "mask": SkyMask,
        "transforms": TransformSet,
        "frames": FrameIndex,
        "proxies": ProxyFrames,
        "meteors": MeteorCandidates,
        "review": MeteorReviewInput,
        "view": PanoramaView,
        "source_mask": SkyMask,
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset({"view", "source_mask"})
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"layer": MeteorLayer}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: ExtractParams
    ) -> Mapping[str, Artifact]:
        mask = get_input(inputs, "mask", SkyMask)
        transforms = get_input(inputs, "transforms", TransformSet)
        index = get_input(inputs, "frames", FrameIndex)
        proxies = get_input(inputs, "proxies", ProxyFrames)
        candidates = get_input(inputs, "meteors", MeteorCandidates)
        review = get_input(inputs, "review", MeteorReviewInput)
        view = get_optional_input(inputs, "view", PanoramaView)
        frame_mask = get_optional_input(inputs, "source_mask", SkyMask)
        width, height = transforms.width, transforms.height
        if view is not None:
            width, height = view.width, view.height
        geometry = Geometry(
            transforms.camera, None if view is None or view.native else view, params.placement
        )

        outputs: dict[str, Artifact] = {"layer": MeteorLayer(width=width, height=height)}
        accepted = candidates.accepted(review.decisions, auto_accept=params.auto_accept)
        if not accepted:
            ctx.metric("meteors_pasted", 0)
            ctx.log.info("没有要贴回的流星", candidates=len(candidates.candidates))
            return outputs

        sources = {f.id: f.source for f in index.frames}
        specs = {f.id: f.transform for f in transforms.frames}
        decode: dict[str, Any] = {
            "mask_path": str(mask.path(mask.file)),
            "width": width,
            "height": height,
            "white_balance": proxies.settings.white_balance,
            "hot_pixels": proxies.hot_pixel_map(),
            "calibration": proxies.calibration_frames(),
            "feather": params.feather,
            "out_dir": str(ctx.workdir),
        }
        if frame_mask is not None and frame_mask.has_ground:
            decode["source_mask"] = SourceMask(
                str(frame_mask.path(frame_mask.file)), frame_mask.width, frame_mask.height
            )
        items, outside = self._paste_items(
            accepted, sources, specs, index, transforms, geometry, (width, height), params.feather
        )
        ctx.metric("meteors_outside_view", outside)
        if outside:
            ctx.log.warning("部分流星不在输出视角内，可扩大视角或改为按地景对齐", meteors=outside)
        ctx.log.info(
            "开始贴回流星",
            meteors=sum(len(x[-1]) for x in items),
            frames=len(items),
            placement=params.placement,
            background="temporal",
        )
        results = extract_patches(ctx, items, geometry, **decode)
        patches = [p for frame_patches in results for p in frame_patches]
        ctx.metric("meteors_pasted", len(patches))
        outputs["layer"] = MeteorLayer(width=width, height=height, patches=patches)
        ctx.log.info("流星提取完成", meteors=len(patches))
        return outputs

    @staticmethod
    def _paste_items(
        accepted: list[MeteorCandidate],
        sources: Mapping[str, str],
        specs: Mapping[str, TransformSpec | None],
        index: FrameIndex,
        transforms: TransformSet,
        geometry: Geometry,
        size: tuple[int, int],
        feather: float,
    ) -> tuple[list[PasteItem], int]:
        """按帧分组；每帧配上时间上最近的、已对齐的前后各 ``_NEIGHBORS`` 帧作背景。

        Returns:
            ``(items, outside)``：``outside`` 为落在输出视角外、贴不上的流星数。
        """
        usable_ids = {f.id for f in transforms.usable() if f.transform is not None}
        ordered = [f.id for f in index.frames if f.id in usable_ids]
        position = {fid: k for k, fid in enumerate(ordered)}
        by_frame: dict[str, list[MeteorGeometry]] = {}
        outside = 0
        for c in accepted:
            spec = specs.get(c.frame_id)
            if c.frame_id not in position or spec is None:
                continue
            half = max(2.0, 1.2 * c.width)
            frame = geometry.frame(spec)
            if output_box(c.frame_segment, half, feather, *size, frame) is None:
                outside += 1
                continue
            by_frame.setdefault(c.frame_id, []).append((c.id, *c.frame_segment, c.width))
        items: list[PasteItem] = []
        for fid, geoms in by_frame.items():
            spec = specs.get(fid)
            if spec is None or fid not in sources:
                continue
            k = position[fid]
            near = ordered[max(0, k - _NEIGHBORS) : k] + ordered[k + 1 : k + 1 + _NEIGHBORS]
            neighbors = [
                (sources[n], ns) for n in near if n in sources and (ns := specs.get(n)) is not None
            ]
            items.append((fid, sources[fid], spec, neighbors, geoms))
        return items, outside
