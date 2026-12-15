"""天空全景的配准、局部选源与独立时间轴取景算子。"""

from __future__ import annotations

import json
import math
import os
import shutil
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator
from scipy.spatial.transform import Rotation

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.display import StretchParams, stretch_params
from tentaikansoku.core.errors import InvalidInputError, TentaikansokuError
from tentaikansoku.core.io import load_linear_u16
from tentaikansoku.core.io.rgba import write_rgba16
from tentaikansoku.core.panorama import (
    F32,
    SphereBounds,
    fit_sky_sequence,
    sample_region,
    sky_bounds,
    view_rays,
)
from tentaikansoku.core.panorama_background import evaluate_background
from tentaikansoku.core.panorama_shared import evaluate_shared_background
from tentaikansoku.pipeline.alignment import CameraSpec, TransformSpec
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import FrameAnalysis, FrameIndex, ProxyFrames, capture_seconds
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.operators.export import ExportedFile, ExportFiles
from tentaikansoku.pipeline.operators.panorama_seam import plan_seams, prioritize_plan
from tentaikansoku.pipeline.panorama import (
    PanoramaFrame,
    PanoramaGeometry,
    PanoramaPhotometry,
    PanoramaRender,
    PanoramaRenderInput,
    PanoramaSources,
    SkyPanorama,
    SphericalExtent,
)
from tentaikansoku.pipeline.panorama_sampling import (
    close_mapping as _close,
)
from tentaikansoku.pipeline.panorama_sampling import (
    source_pixels as _source_pixels,
)
from tentaikansoku.pipeline.panorama_sampling import source_score
from tentaikansoku.pipeline.panorama_sampling import (
    valid_sky as _valid_sky,
)
from tentaikansoku.pipeline.segmentation import SkyMask

_TILE = 128


class GeometryParams(BaseModel):
    focal_35mm: float = Field(
        0,
        ge=0,
        le=2000,
        title="等效焦距",
        description="0读取EXIF；缺少EXIF时需填写镜头的35mm等效焦距。",
    )


class PanoramaGeometryOperator(Operator[GeometryParams]):
    id: ClassVar[str] = "panorama_geometry"
    version: ClassVar[int] = 1
    title: ClassVar[str] = "天空全景配准"
    description: ClassVar[str] = "用重叠星点和拍摄时间联合估计天极与镜头，不限制在某一基准画幅。"
    params_model = GeometryParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {"sources": PanoramaSources}
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"geometry": PanoramaGeometry}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: GeometryParams
    ) -> Mapping[str, Artifact]:
        sources = get_input(inputs, "sources", PanoramaSources)
        index = sources.resolve("frames")
        analysis = sources.resolve("analysis")
        mask = sources.resolve("mask")
        assert isinstance(index, FrameIndex)
        assert isinstance(analysis, FrameAnalysis)
        assert isinstance(mask, SkyMask)
        quality = {q.id: q for q in analysis.frames}
        frames = [
            f
            for f in index.frames
            if f.id not in sources.excluded
            and f.id in quality
            and quality[f.id].stars
            and capture_seconds(f) is not None
        ]
        frames.sort(key=lambda f: (capture_seconds(f) or 0, f.index))
        if not frames:
            raise InvalidInputError("天空全景需要含拍摄时间和星表的照片")
        anchor = len(frames) // 2
        reference = frames[anchor]
        if any((f.width, f.height) != (reference.width, reference.height) for f in frames):
            raise InvalidInputError("固定机位天空全景要求全部原片尺寸一致")
        focal = params.focal_35mm or reference.metadata.focal_length_35mm
        if not focal:
            raise InvalidInputError("缺少35mm等效焦距，请在全景设置中填写")
        camera = CameraModel.from_focal_35mm(reference.width, reference.height, focal)
        sky = mask.load()
        catalogs = []
        for frame in frames:
            ctx.check_cancelled()
            stars = np.load(analysis.path(quality[frame.id].stars or ""))[:1200]
            xy = np.column_stack([stars["x"], stars["y"]]).astype(np.float64)
            x = ((xy[:, 0] + 0.5) * sky.shape[1] / frame.width - 0.5).astype(np.float32)
            y = ((xy[:, 1] + 0.5) * sky.shape[0] / frame.height - 0.5).astype(np.float32)
            catalogs.append(xy[sample_region(sky, x, y, nearest=True) > 0.95])
        usable_anchors = [i for i, catalog in enumerate(catalogs) if len(catalog) >= 12]
        if usable_anchors:
            anchor = min(
                usable_anchors,
                key=lambda i: (abs(i - (len(frames) - 1) / 2), -quality[frames[i].id].score),
            )
            reference = frames[anchor]
        seconds = [capture_seconds(f) or 0 for f in frames]
        fit = fit_sky_sequence(
            camera,
            catalogs,
            seconds,
            anchor,
            check=ctx.check_cancelled,
            progress=lambda i, n: ctx.progress(i, n, "匹配重叠天区", fraction=0.8 * i / max(n, 1)),
        )
        connected = set(fit.connected)
        skipped = [f.id for i, f in enumerate(frames) if i not in connected]
        skipped.extend(
            f.id
            for f in index.frames
            if f.id not in {item.id for item in frames} and f.id not in sources.excluded
        )
        for fid in skipped:
            ctx.log.warning("未通过全景配准或缺少时间，跳过", frame_id=fid)
        geometry = PanoramaGeometry(
            camera=CameraSpec.from_core(fit.camera),
            frames=[
                PanoramaFrame(
                    frame=f,
                    rotation=TransformSpec(model="rotation3d", matrix=fit.rotations[i].tolist()),
                    seconds=seconds[i],
                    quality=quality[f.id].score,
                )
                for i, f in enumerate(frames)
                if i in connected
            ],
            anchor=reference.id,
            epoch=seconds[anchor],
            axis_rate=fit.axis_rate.tolist(),
            rms_px=fit.rms_px,
            matched_edges=fit.edges,
            skipped=skipped,
        )
        ctx.metric("alignment_rms_px", fit.rms_px)
        ctx.metric("frames_aligned", len(geometry.frames))
        ctx.metric("frames_skipped", len(skipped))
        ctx.progress(1, 1, "天球配准完成")
        return {"geometry": geometry}


class PanoramaParams(BaseModel):
    max_frames: int = Field(
        1,
        ge=1,
        le=32,
        title="每处最多帧数",
        description="每个天球位置最多使用N张有效原片；默认1，覆盖不足时不重复补帧。",
        json_schema_extra={"x-ui": {"basic": True}},
    )
    fusion: Literal["select", "feather", "graph_cut"] = Field(
        "select",
        title="融合方式",
        description="select连续区域择优；feather混合至少两源；graph_cut移动接缝、每处只选一张，要求max_frames=1。",
        json_schema_extra={"x-ui": {"basic": True}},
    )

    @model_validator(mode="after")
    def validate_fusion(self) -> PanoramaParams:
        if self.fusion == "graph_cut" and self.max_frames != 1:
            raise ValueError("图割接缝每处只选一张，请将每处最多帧数设为1")
        return self


def _copy_proxies(proxies: ProxyFrames, directory: Path) -> ProxyFrames:
    files = [name for p in proxies.frames for name in (p.file, p.view)]
    if proxies.settings.hot_pixels is not None:
        files.append(proxies.settings.hot_pixels.file)
    calibration = proxies.settings.calibration
    if calibration is not None:
        files.extend(
            v
            for v in [calibration.dark, calibration.bias, calibration.flat, calibration.vignetting]
            if v
        )
    for name in files:
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(proxies.path(name), target)
        except OSError:
            shutil.copyfile(proxies.path(name), target)
    return proxies.model_copy(deep=True)


def _preview(
    ctx: OpContext,
    image: F32,
    alpha: F32,
    display: StretchParams | None = None,
    *,
    pedestal: float = 0,
    output_scale: float = 1,
) -> None:
    stride = max(1, math.ceil(max(image.shape[:2]) / 1600))
    small = np.asarray(image[::stride, ::stride], dtype=np.float32)
    opacity = np.asarray(alpha[::stride, ::stride], dtype=np.float32)
    if pedestal or output_scale != 1:
        small = np.where(
            opacity[..., None] > 0, (small + np.float32(pedestal)) * np.float32(output_scale), 0
        )
    shown = (display or stretch_params(small, ignore_zero=True)).apply(small)
    yy, xx = np.indices(opacity.shape)
    checker = np.asarray(0.12 + 0.06 * ((xx // 12 + yy // 12) % 2), dtype=np.float32)[..., None]
    rgb = shown * opacity[..., None] + checker * (1 - opacity[..., None])
    ctx.preview("result", np.asarray(np.clip(rgb, 0, 1) * 255 + 0.5, dtype=np.uint8))


class SkyPanoramaOperator(Operator[PanoramaParams]):
    id: ClassVar[str] = "sky_panorama"
    version: ClassVar[int] = 6
    title: ClassVar[str] = "拼接完整天空"
    description: ClassVar[str] = (
        "全序列观测并集、局部选源与堆栈；缺失区保持透明，缓存独立于最终取景。"
    )
    params_model = PanoramaParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "sources": PanoramaSources,
        "geometry": PanoramaGeometry,
        "photometry": PanoramaPhotometry,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"atlas": SkyPanorama}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: PanoramaParams
    ) -> Mapping[str, Artifact]:
        sources = get_input(inputs, "sources", PanoramaSources)
        geometry = get_input(inputs, "geometry", PanoramaGeometry)
        photometry = get_input(inputs, "photometry", PanoramaPhotometry)
        correction_index = dict(zip(photometry.frame_ids, photometry.offsets, strict=True))
        corrections = np.asarray(
            [correction_index.get(f.frame.id, [0, 0, 0]) for f in geometry.frames], dtype=np.float32
        )
        spatial_coefficients = (
            np.asarray(photometry.coefficients, dtype=np.float32)
            if photometry.model == "quadratic" and photometry.coefficients
            else None
        )
        spatial_floors = (
            np.asarray(photometry.floors, dtype=np.float32) if photometry.floors else None
        )
        shared_coefficients = (
            np.asarray(photometry.shared_coefficients, np.float32)
            if photometry.model == "shared" and photometry.shared_coefficients
            else None
        )
        proxies, mask_art = sources.resolve("proxies"), sources.resolve("mask")
        assert isinstance(proxies, ProxyFrames)
        assert isinstance(mask_art, SkyMask)
        sky, camera = mask_art.load(), geometry.camera.to_core()
        gx, gy = np.meshgrid(
            np.linspace(3, camera.width - 4, 80), np.linspace(3, camera.height - 4, 60)
        )
        valid = _valid_sky(sky, camera, gx.astype(np.float32), gy.astype(np.float32)) > 0.95
        rays = camera.pixel_to_ray(gx[valid], gy[valid])
        occupied = np.zeros(7200, dtype=bool)
        top, bottom = -math.pi / 2, math.pi / 2
        for frame in geometry.frames:
            ctx.check_cancelled()
            footprint = rays @ np.asarray(frame.rotation.matrix).T
            longitude = np.arctan2(footprint[:, 0], footprint[:, 2]) % (2 * math.pi)
            occupied[(longitude * len(occupied) / (2 * math.pi)).astype(int) % len(occupied)] = True
            latitude = np.arctan2(-footprint[:, 1], np.hypot(footprint[:, 0], footprint[:, 2]))
            top, bottom = max(top, float(latitude.max())), min(bottom, float(latitude.min()))
        longitude = np.flatnonzero(occupied) * 2 * math.pi / len(occupied)
        margin = max(0.01, 8 / camera.focal_px)
        longitudes = sky_bounds(
            np.column_stack([np.sin(longitude), np.zeros_like(longitude), np.cos(longitude)]),
            margin=margin,
        )
        extent = SphereBounds(
            longitudes.longitude,
            min(math.pi / 2, top + margin),
            longitudes.longitude_span,
            min(math.pi / 2, top + margin) - max(-math.pi / 2, bottom - margin),
        )
        width = max(128, math.ceil(extent.longitude_span * camera.focal_px))
        height = max(128, math.ceil(extent.latitude_span * camera.focal_px))
        if width * height > 1_000_000_000:
            raise InvalidInputError("天空原生覆盖超过10亿像素，请缩小输入序列范围")
        # 代理图只决定来源；正式天空始终从原片解码，按输出块采样。
        ratio = min(1, 1200 / max(width, height))
        pw, ph = max(16, round(width * ratio)), max(16, round(height * ratio))
        n = len(geometry.frames)
        take = min(n, max(params.max_frames, 2 if params.fusion == "feather" else 1))
        slots = min(n, take + (3 if params.fusion == "graph_cut" else 2))
        required_disk = width * height * (slots * 7 + 18)
        if required_disk > shutil.disk_usage(ctx.workdir).free * 0.9:
            raise InvalidInputError("全景临时磁盘空间不足，请减少每处帧数或释放项目所在磁盘空间")
        scores = np.lib.format.open_memmap(
            ctx.workdir / "_scores.npy", mode="w+", dtype=np.float32, shape=(slots, ph, pw)
        )
        labels = np.lib.format.open_memmap(
            ctx.workdir / "_labels.npy", mode="w+", dtype=np.int32, shape=(slots, ph, pw)
        )
        scores[:] = -np.inf
        labels[:] = -1
        samples_path, valid_path = ctx.workdir / "_samples.npy", ctx.workdir / "_valid.npy"
        samples = np.lib.format.open_memmap(
            samples_path, mode="w+", dtype=np.uint16, shape=(slots, height, width, 3)
        )
        sample_valid = np.lib.format.open_memmap(
            valid_path, mode="w+", dtype=np.uint8, shape=(slots, height, width)
        )
        qualities = np.array([f.quality for f in geometry.frames])
        quality_order = np.argsort(np.argsort(qualities)) / max(1, n - 1)
        used: set[str] = set()
        seam = None
        try:
            for i, frame in enumerate(geometry.frames):
                ctx.check_cancelled()
                for y0 in range(0, ph, _TILE):
                    for x0 in range(0, pw, _TILE):
                        ys, xs = slice(y0, min(ph, y0 + _TILE)), slice(x0, min(pw, x0 + _TILE))
                        yy, xx = np.mgrid[ys, xs]
                        sx, sy = _source_pixels(camera, extent.rays(xx, yy, pw, ph), frame.rotation)
                        valid = _valid_sky(sky, camera, sx, sy) > 0.95
                        score = source_score(camera, sx, sy, float(quality_order[i]))
                        score = np.where(valid, score, -np.inf).astype(np.float32)
                        incoming = np.full(score.shape, i, np.int32)
                        for k in range(slots):
                            old, old_label = scores[k, ys, xs].copy(), labels[k, ys, xs].copy()
                            better = score > old
                            scores[k, ys, xs] = np.where(better, score, old)
                            labels[k, ys, xs] = np.where(better, incoming, old_label)
                            score, incoming = (
                                np.where(better, old, score),
                                np.where(better, old_label, incoming),
                            )
                ctx.progress(i + 1, n, "选择各天区来源", fraction=0.2 * (i + 1) / n)
            if params.fusion == "graph_cut":
                plan = plan_seams(
                    ctx,
                    geometry,
                    proxies,
                    sky,
                    photometry,
                    extent,
                    np.asarray(labels[0]),
                    np.asarray(scores[0]),
                )
                prioritize_plan(labels, scores, plan.preferred, plan.score)
                seam = plan.stats
            candidates = set(np.unique(labels).tolist()) - {-1}
            # 一次只解码一张原片，暂存的采样槽通过memmap分块合并。
            for done, i in enumerate(sorted(candidates)):
                ctx.check_cancelled()
                frame = geometry.frames[i]
                try:
                    image = load_linear_u16(
                        Path(frame.frame.source),
                        white_balance=proxies.settings.white_balance,
                        hot_pixels=proxies.hot_pixel_map(),
                        calibration=proxies.calibration_frames(),
                    )
                except TentaikansokuError as exc:
                    ctx.log.warning(
                        "全景源片解码失败，跳过", frame_id=frame.frame.id, error=str(exc)
                    )
                    continue
                for y0 in range(0, height, _TILE):
                    ctx.check_cancelled()
                    for x0 in range(0, width, _TILE):
                        ys, xs = (
                            slice(y0, min(height, y0 + _TILE)),
                            slice(x0, min(width, x0 + _TILE)),
                        )
                        yy, xx = np.mgrid[ys, xs]
                        py = np.minimum(ph - 1, ((yy + 0.5) * ph / height).astype(int))
                        px = np.minimum(pw - 1, ((xx + 0.5) * pw / width).astype(int))
                        selected = np.asarray(labels[:, py, px]) == i
                        if not selected.any():
                            continue
                        sx, sy = _source_pixels(
                            camera, extent.rays(xx, yy, width, height), frame.rotation
                        )
                        valid = _valid_sky(sky, camera, sx, sy) > 0.95
                        block = np.asarray(sample_region(image, sx, sy), dtype=np.uint16)
                        for k in range(slots):
                            keep = selected[k] & valid
                            samples[k, ys, xs][keep] = block[keep]
                            sample_valid[k, ys, xs][keep] = 1
                del image
                ctx.progress(
                    done + 1,
                    len(candidates),
                    "读取全景源片",
                    fraction=(0.3 if seam is not None else 0.2)
                    + (0.5 if seam is not None else 0.6) * (done + 1) / max(1, len(candidates)),
                )
            output = np.lib.format.open_memmap(
                ctx.workdir / "sky.npy", mode="w+", dtype=np.float32, shape=(height, width, 3)
            )
            coverage = np.lib.format.open_memmap(
                ctx.workdir / "coverage.npy", mode="w+", dtype=np.uint16, shape=(height, width)
            )
            source_map = np.lib.format.open_memmap(
                ctx.workdir / "source.npy", mode="w+", dtype=np.int32, shape=(height, width)
            )
            covered = 0
            try:
                for y0 in range(0, height, _TILE):
                    ctx.check_cancelled()
                    ys = slice(y0, min(height, y0 + _TILE))
                    for x0 in range(0, width, _TILE):
                        xs = slice(x0, min(width, x0 + _TILE))
                        yy, xx = np.mgrid[ys, xs]
                        py = np.minimum(ph - 1, ((yy + 0.5) * ph / height).astype(int))
                        px = np.minimum(pw - 1, ((xx + 0.5) * pw / width).astype(int))
                        total = np.zeros((*xx.shape, 3), np.float32)
                        weight = np.zeros(xx.shape, np.float32)
                        count = np.zeros(xx.shape, np.uint16)
                        first = np.full(xx.shape, -1, np.int32)
                        world = (
                            extent.rays(xx, yy, width, height)
                            if spatial_coefficients is not None or shared_coefficients is not None
                            else None
                        )
                        for k in range(slots):
                            valid = (sample_valid[k, ys, xs] != 0) & (count < take)
                            for selected_source in np.unique(labels[k, py, px][valid]):
                                used.add(geometry.frames[int(selected_source)].frame.id)
                            first[(first < 0) & valid] = labels[k, py, px][(first < 0) & valid]
                            w = np.where(
                                valid,
                                np.maximum(0.001, scores[k, py, px]) ** 2
                                if params.fusion == "feather"
                                else 1.0,
                                0,
                            ).astype(np.float32)
                            source_ids = np.maximum(labels[k, py, px], 0)
                            correction = corrections[source_ids].copy()
                            if (
                                spatial_coefficients is not None or shared_coefficients is not None
                            ) and world is not None:
                                for source_id in np.unique(source_ids[valid]):
                                    selected = valid & (source_ids == source_id)
                                    sx, sy = _source_pixels(
                                        camera,
                                        world[selected],
                                        geometry.frames[int(source_id)].rotation,
                                    )
                                    xy = np.stack(
                                        [
                                            2 * (sx + 0.5) / camera.width - 1,
                                            2 * (sy + 0.5) / camera.height - 1,
                                        ],
                                        axis=-1,
                                    ).astype(np.float32)
                                    if shared_coefficients is not None:
                                        correction[selected] += evaluate_shared_background(
                                            shared_coefficients, xy
                                        )
                                    elif spatial_coefficients is not None:
                                        correction[selected] = evaluate_background(
                                            spatial_coefficients[source_id],
                                            xy,
                                            spatial_floors[source_id]
                                            if spatial_floors is not None
                                            else None,
                                        )
                            total += (
                                np.asarray(samples[k, ys, xs], dtype=np.float32) / 65535
                                + correction
                            ) * w[..., None]
                            weight += w
                            count += valid.astype(np.uint16)
                        output[ys, xs] = total / np.maximum(weight[..., None], 1e-10)
                        coverage[ys, xs] = count
                        source_map[ys, xs] = first
                        covered += int((count > 0).sum())
                    ctx.progress(
                        min(y0 + _TILE, height),
                        height,
                        "合并天空瓦片",
                        fraction=0.8 + 0.18 * min(y0 + _TILE, height) / height,
                    )
                stride = max(1, math.ceil(max(width, height) / 1600))
                _preview(
                    ctx,
                    np.asarray(output[::stride, ::stride]),
                    np.asarray(coverage[::stride, ::stride] > 0, dtype=np.float32),
                    pedestal=photometry.pedestal,
                    output_scale=photometry.output_scale,
                )
                output.flush()
                coverage.flush()
                source_map.flush()
            finally:
                _close(output)
                _close(coverage)
                _close(source_map)
        finally:
            for array in (scores, labels, samples, sample_valid):
                _close(array)
            for name in ("_scores.npy", "_labels.npy", "_samples.npy", "_valid.npy"):
                (ctx.workdir / name).unlink(missing_ok=True)
        if not used or covered == 0:
            raise InvalidInputError("全景没有可用天空像素")
        np.save(ctx.workdir / "mask.npy", sky)
        copied = _copy_proxies(proxies, ctx.workdir)
        ctx.metric("frames_used", len(used))
        ctx.metric("coverage_fraction", covered / (width * height))
        ctx.metric("atlas_pixels", width * height)
        ctx.progress(1, 1, "天空全景完成")
        return {
            "atlas": SkyPanorama(
                width=width,
                height=height,
                extent=SphericalExtent(**asdict(extent)),
                geometry=geometry,
                proxies=copied,
                max_frames=params.max_frames,
                fusion=params.fusion,
                used_frames=sorted(used),
                valid_fraction=covered / (width * height),
                photometry=photometry,
                seam=seam,
            )
        }


class RenderParams(BaseModel):
    preview_size: int = Field(
        1280,
        ge=256,
        le=1600,
        title="代理预览长边",
        description="仅影响交互预览，全分辨率输出采用持久化取景尺寸。",
    )


class PanoramaRenderOperator(Operator[RenderParams]):
    id: ClassVar[str] = "panorama_render"
    version: ClassVar[int] = 3
    title: ClassVar[str] = "时间轴取景"
    description: ClassVar[str] = (
        "复用完整天空缓存，按时刻、投影与可选地景生成当前取景；缺失区透明。"
    )
    params_model = RenderParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {"input": PanoramaRenderInput}
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"render": PanoramaRender}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: RenderParams
    ) -> Mapping[str, Artifact]:
        request = get_input(inputs, "input", PanoramaRenderInput)
        atlas, view = request.resolve(), request.view
        width, height = view.width, view.height
        if ctx.scale == "proxy":
            scale = min(1, params.preview_size / max(width, height))
            width, height = max(1, round(width * scale)), max(1, round(height * scale))
        geometry, camera = atlas.geometry, atlas.geometry.camera.to_core()
        pedestal = atlas.photometry.pedestal if atlas.photometry else 0
        output_scale = atlas.photometry.output_scale if atlas.photometry else 1
        offset = 0 if view.mode == "panorama" else view.time_seconds
        dt = [f.seconds - geometry.epoch for f in geometry.frames]
        if not min(dt) - 0.001 <= offset <= max(dt) + 0.001:
            raise InvalidInputError("显示时间超出已验证的拍摄范围")
        rotation = Rotation.from_rotvec(np.asarray(geometry.axis_rate) * offset).as_matrix()
        extent = atlas.extent.to_core()
        sky = np.load(atlas.path(atlas.file), mmap_mode="r")
        coverage = np.load(atlas.path(atlas.coverage_file), mmap_mode="r")
        mask = np.load(atlas.path(atlas.mask_file))
        proxies = atlas.proxies.bind(atlas.path("."))
        ground = None
        ground_frame = next((f for f in geometry.frames if f.frame.id == view.ground_frame), None)
        if view.mode == "view" and view.ground_frame:
            if ground_frame is None:
                raise InvalidInputError("所选地景不在本次全景的有效源片中")
            if ctx.scale == "proxy":
                proxy = next(p for p in proxies.frames if p.id == view.ground_frame)
                ground = np.load(proxies.path(proxy.file), mmap_mode="r")
            else:
                ground = load_linear_u16(
                    Path(ground_frame.frame.source),
                    white_balance=proxies.settings.white_balance,
                    hot_pixels=proxies.hot_pixel_map(),
                    calibration=proxies.calibration_frames(),
                )
        out = np.lib.format.open_memmap(
            ctx.workdir / "view.npy", mode="w+", dtype=np.float32, shape=(height, width, 3)
        )
        alpha = np.lib.format.open_memmap(
            ctx.workdir / "alpha.npy", mode="w+", dtype=np.float32, shape=(height, width)
        )
        covered = 0.0
        try:
            for y0 in range(0, height, _TILE):
                ctx.check_cancelled()
                ys = slice(y0, min(height, y0 + _TILE))
                for x0 in range(0, width, _TILE):
                    xs = slice(x0, min(width, x0 + _TILE))
                    yy, xx = np.mgrid[ys, xs]
                    rays = (
                        extent.rays(xx, yy, width, height)
                        if view.mode == "panorama"
                        else view_rays(
                            xx,
                            yy,
                            width,
                            height,
                            view.projection,
                            math.radians(view.fov_degrees),
                            math.radians(view.yaw_degrees),
                            math.radians(view.pitch_degrees),
                            math.radians(view.roll_degrees),
                        )
                    )
                    ax, ay = extent.pixels(rays @ rotation.T, atlas.width, atlas.height)
                    opacity = sample_region(coverage, ax, ay, binary=True)
                    block = sample_region(sky, ax, ay) / np.maximum(opacity[..., None], 1e-10)
                    if ground is not None:
                        gx, gy = camera.ray_to_pixel(rays.reshape(-1, 3))
                        gx, gy = (
                            gx.reshape(xx.shape).astype(np.float32),
                            gy.reshape(xx.shape).astype(np.float32),
                        )
                        mx, my = (
                            (gx + 0.5) * mask.shape[1] / camera.width - 0.5,
                            (gy + 0.5) * mask.shape[0] / camera.height - 0.5,
                        )
                        in_ground = (
                            np.isfinite(gx)
                            & np.isfinite(gy)
                            & (gx >= 0)
                            & (gy >= 0)
                            & (gx <= camera.width - 1)
                            & (gy <= camera.height - 1)
                        )
                        ground_weight = (1 - sample_region(mask, mx, my)) * in_ground
                        sx, sy = (
                            (gx + 0.5) * ground.shape[1] / camera.width - 0.5,
                            (gy + 0.5) * ground.shape[0] / camera.height - 0.5,
                        )
                        terrain = sample_region(ground, sx, sy) / 65535
                        combined_alpha = opacity * (1 - ground_weight) + ground_weight
                        block = (
                            block * opacity[..., None] * (1 - ground_weight[..., None])
                            + terrain * ground_weight[..., None]
                        ) / np.maximum(combined_alpha[..., None], 1e-10)
                        opacity = combined_alpha
                    if pedestal or output_scale != 1:
                        block = np.where(
                            opacity[..., None] > 0,
                            (block + np.float32(pedestal)) * np.float32(output_scale),
                            0,
                        )
                    out[ys, xs] = block
                    alpha[ys, xs] = opacity
                    covered += float(opacity.sum())
                ctx.progress(min(y0 + _TILE, height), height, "渲染当前取景")
            stride = max(1, math.ceil(max(atlas.width, atlas.height) / 1280))
            display_sample = np.asarray(sky[::stride, ::stride])
            if pedestal or output_scale != 1:
                display_sample = np.where(
                    np.asarray(coverage[::stride, ::stride])[..., None] > 0,
                    (display_sample + np.float32(pedestal)) * np.float32(output_scale),
                    0,
                )
            display = stretch_params(display_sample, ignore_zero=True)
            _preview(ctx, out, alpha, display)
            out.flush()
            alpha.flush()
        finally:
            _close(sky)
            _close(coverage)
            _close(out)
            _close(alpha)
            if isinstance(ground, np.memmap):
                _close(ground)
        ctx.metric("view_coverage_fraction", covered / (width * height))
        return {
            "render": PanoramaRender(
                width=width, height=height, view=view, valid_fraction=covered / (width * height)
            )
        }


class PanoramaExportParams(BaseModel):
    format: Literal["png16", "tiff16"] = Field(
        "png16",
        title="导出格式",
        description="16-bit线性RGBA PNG或BigTIFF，缺失天空和地景保持透明。",
    )


class PanoramaExportOperator(Operator[PanoramaExportParams]):
    id: ClassVar[str] = "panorama_export"
    version: ClassVar[int] = 3
    title: ClassVar[str] = "导出全景取景"
    description: ClassVar[str] = "逐条带导出全尺寸线性RGBA和取景来源记录，支持超大透明图像。"
    params_model = PanoramaExportParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "render": PanoramaRender,
        "input": PanoramaRenderInput,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"files": ExportFiles}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: PanoramaExportParams
    ) -> Mapping[str, Artifact]:
        render = get_input(inputs, "render", PanoramaRender)
        request = get_input(inputs, "input", PanoramaRenderInput)
        atlas = request.resolve()
        image = np.load(render.path(render.file), mmap_mode="r")
        alpha = np.load(render.path(render.alpha_file), mmap_mode="r")
        name = "sky_panorama_linear_16bit." + ("png" if params.format == "png16" else "tif")
        try:
            write_rgba16(
                ctx.workdir / name,
                image,
                alpha,
                check=ctx.check_cancelled,
                progress=lambda i, n: ctx.progress(i, n, "写出透明成片"),
            )
        finally:
            _close(image)
            _close(alpha)
        metadata = {
            "atlas_key": request.atlas_key,
            "view": render.view.model_dump(mode="json"),
            "width": render.width,
            "height": render.height,
            "epoch_seconds": atlas.geometry.epoch,
            "axis_rate": atlas.geometry.axis_rate,
            "extent": atlas.extent.model_dump(),
            "max_frames": atlas.max_frames,
            "used_frames": atlas.used_frames,
            "photometry": atlas.photometry.model_dump() if atlas.photometry else None,
            "seam": atlas.seam.model_dump() if atlas.seam else None,
            "fusion": atlas.fusion,
            "valid_fraction": render.valid_fraction,
            "sources": [
                {
                    "id": f.frame.id,
                    "captured_local": f.frame.metadata.captured_local,
                    "captured_utc": f.frame.metadata.captured_utc,
                }
                for f in atlas.geometry.frames
            ],
            "description": "跨时间观测合成；显示时刻仅决定恒星方向。"
            "不重现当时云与天光，缺失区透明。",
        }
        info_name = "sky_panorama_sources.json"
        (ctx.workdir / info_name).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {
            "files": ExportFiles(
                files=[
                    ExportedFile(
                        name=name, format=params.format, size=(ctx.workdir / name).stat().st_size
                    ),
                    ExportedFile(
                        name=info_name,
                        format="metadata",
                        size=(ctx.workdir / info_name).stat().st_size,
                    ),
                ]
            )
        }
