"""按需启用的外部观测后处理；正常关闭路径不运行这些算子。"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
from pydantic import BaseModel, Field

from tentaikansoku.core.background import exclusion_mask
from tentaikansoku.core.display import stretch_params
from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.halpha import (
    apply_enhancement,
    coverage_weight,
    galactic_pixels,
    galactic_rays,
    sample_car,
    star_transmission,
    validity_weight,
)
from tentaikansoku.core.segment import Stroke, mask_rows
from tentaikansoku.pipeline.alignment import TransformSet
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer, artifact_type
from tentaikansoku.pipeline.frames import FrameAnalysis
from tentaikansoku.pipeline.halpha import (
    SURVEY_FILES,
    HalphaEnhancement,
    HalphaRegionsInput,
    HalphaSnapshotInput,
    HalphaSurveyInput,
)
from tentaikansoku.pipeline.meteors import MeteorLayer
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input, get_optional_input
from tentaikansoku.pipeline.operators.export import (
    ExportedFile,
    ExportFiles,
    ExportOperator,
    ExportParams,
    _write,
)
from tentaikansoku.pipeline.operators.halpha_prototype import (
    HalphaProjection,
    HalphaSolveOperator,
    HalphaSource,
    ProjectParams,
    SkySolution,
    SolveParams,
)
from tentaikansoku.pipeline.operators.stack import downscale
from tentaikansoku.pipeline.panorama import PanoramaView
from tentaikansoku.pipeline.segmentation import SkyMask
from tentaikansoku.pipeline.stacking import ViewGroundLayer

SURVEY_HASHES = {
    "Halpha_map.fits": "9a5150f8cfffe9510729a5b0cf7071d050ae8fa79780ae9cbd89c7ab6005deea",
    "Halpha_error.fits": "509aea87aa517dd49eb9136caf85829667bba15cc57e2218a782ce0bda1cc964",
    "Halpha_mask.fits": "a468686dcd2ce0f3708963b6710105212fcbfed3d79328a0383c8453394a8aa8",
}


class NoParams(BaseModel):
    pass


class HalphaSolve(Operator[SolveParams]):
    id = "halpha_solve"
    version = 1
    title = "Hα 天球定位"
    params_model = SolveParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "analysis": FrameAnalysis,
        "transforms": TransformSet,
        "mask": SkyMask,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"solution": SkySolution}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: SolveParams
    ) -> Mapping[str, Artifact]:
        analysis = get_input(inputs, "analysis", FrameAnalysis)
        transforms = get_input(inputs, "transforms", TransformSet)
        mask = get_input(inputs, "mask", SkyMask)
        reference = next((f for f in analysis.frames if f.id == transforms.reference), None)
        if transforms.camera is None or reference is None or reference.stars is None:
            raise InvalidInputError("Hα 定位需要可用的镜头模型与基准帧星表，请先完成三维旋转对齐")
        source = HalphaSource(
            image_file="",
            mask_file=str(mask.path(mask.file)),
            stars_file=str(analysis.path(reference.stars)),
            camera=transforms.camera,
            survey_dir="",
            fingerprints={},
            clear_above=0.65,
            provenance={},
        )
        try:
            return HalphaSolveOperator().run(ctx, {"source": source}, params)
        except ImportError as exc:
            raise InvalidInputError("Hα 可选组件未安装，请安装 halpha 扩展后重试") from exc


class HalphaProject(Operator[ProjectParams]):
    id = "halpha_project"
    version = 2  # 可投影到全景视角：视角像素 → 显示时刻的相机方向 → 基准帧天球方向
    title = "Hα 巡天投影"
    params_model = ProjectParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "survey": HalphaSurveyInput,
        "solution": SkySolution,
        "view": PanoramaView,
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset({"view"})
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"projection": HalphaProjection}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: ProjectParams
    ) -> Mapping[str, Artifact]:
        survey = get_input(inputs, "survey", HalphaSurveyInput)
        solution = get_input(inputs, "solution", SkySolution)
        paths = {Path(f.path).name: Path(f.path) for f in survey.files}
        if set(paths) != set(SURVEY_FILES):
            raise InvalidInputError("缺少 Hα 强度、误差或掩码 FITS")
        hashes = {}
        for i, f in enumerate(survey.files):
            path = Path(f.path)
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (f.size, f.mtime_ns):
                raise InvalidInputError("Hα 来源文件已改变，请重新选择来源目录")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                while block := stream.read(1 << 20):
                    ctx.check_cancelled()
                    digest.update(block)
            hashes[path.name] = digest.hexdigest()
            if hashes[path.name] != SURVEY_HASHES[path.name]:
                raise InvalidInputError(f"{path.name} 与受支持的 Finkbeiner v1.1 数据校验值不符")
            ctx.progress(i + 1, 3, "校验 Hα 来源", fraction=0.08 * (i + 1) / 3)
        try:
            fits = importlib.import_module("astropy.io.fits")
            wcs_class = importlib.import_module("astropy.wcs").WCS
        except ImportError as exc:
            raise InvalidInputError("Hα 可选组件未安装，请安装 halpha 扩展后重试") from exc
        camera = solution.camera.to_core()
        view = get_optional_input(inputs, "view", PanoramaView)
        geometry = None if view is None or view.native else view.geometry()
        full_w, full_h = (
            (camera.width, camera.height) if geometry is None else (geometry.width, geometry.height)
        )
        rotation = np.asarray(solution.rotation)
        width = full_w if ctx.scale == "full" else min(full_w, params.proxy_width)
        height = round(full_h * width / full_w)
        with (
            fits.open(paths[SURVEY_FILES[0]], memmap=True) as values,
            fits.open(paths[SURVEY_FILES[1]], memmap=True) as errors,
            fits.open(paths[SURVEY_FILES[2]], memmap=True) as flags,
        ):
            wcs = wcs_class(values[0].header)
            if values[0].header.get("BUNIT", "").strip() != "R" or list(wcs.wcs.ctype) != [
                "GLON-CAR",
                "GLAT-CAR",
            ]:
                raise InvalidInputError("Hα 数据必须使用 Rayleigh 单位与 Galactic CAR 投影")
            if any(not wcs.wcs.compare(wcs_class(h[0].header).wcs) for h in [errors, flags]):
                raise InvalidInputError("Hα 三个来源的 WCS 不一致")
            # 固定统计网格，与代理 / 全尺寸无关，避免归一化随预览分辨率改变。
            sw = min(1536, full_w)
            sh = round(full_h * sw / full_w)
            for file, w, h in [("projection.npy", width, height), ("statistics.npy", sw, sh)]:
                out = np.lib.format.open_memmap(
                    ctx.workdir / file, mode="w+", dtype=np.float32, shape=(h, w, 3)
                )
                rows = max(1, min(128, ctx.memory_budget // max(w * 256, 1)))
                for y0 in range(0, h, rows):
                    ctx.check_cancelled()
                    y1 = min(h, y0 + rows)
                    yy, xx = np.mgrid[y0:y1, :w]
                    xy = np.column_stack(
                        (
                            (xx.ravel() + 0.5) * full_w / w - 0.5,
                            (yy.ravel() + 0.5) * full_h / h - 0.5,
                        )
                    )
                    if geometry is None or view is None:
                        world = galactic_pixels(camera, rotation, xy)
                    else:
                        rays = geometry.pixel_to_ray(xy[:, 0], xy[:, 1]) @ view.sky_rotation().T
                        world = galactic_rays(rays, rotation)
                    pixels = wcs.all_world2pix(world, 0)
                    out[y0:y1] = np.stack(
                        sample_car(values[0].data, errors[0].data, flags[0].data, pixels), axis=-1
                    ).reshape(y1 - y0, w, 3)
                    completed = y1 if file == "projection.npy" else height + y1
                    ctx.progress(
                        completed,
                        height + sh,
                        "投影 Hα 巡天",
                        fraction=min(1.0, 0.08 + 0.92 * completed / (height + sh)),
                    )
                out.flush()
                del out
        ctx.log.info("Hα 来源校验与投影完成", source=survey.source, sha256=hashes)
        return {
            "projection": HalphaProjection(
                file="projection.npy",
                width=width,
                height=height,
                stats_file="statistics.npy",
                hashes=hashes,
                panorama=geometry is not None,
            )
        }


class HalphaLayer(Operator[NoParams]):
    id = "halpha_layer"
    version = 2  # 全景视角的投影不再限制在定位星凸包内
    title = "Hα 保护区域"
    params_model = NoParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "image": ImageLayer,
        "mask": SkyMask,
        "projection": HalphaProjection,
        "solution": SkySolution,
        "regions": HalphaRegionsInput,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "enhancement": HalphaEnhancement,
        "image": ImageLayer,
    }

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: NoParams
    ) -> Mapping[str, Artifact]:
        base = get_input(inputs, "image", ImageLayer)
        mask = get_input(inputs, "mask", SkyMask).load()
        projection = get_input(inputs, "projection", HalphaProjection)
        solution = get_input(inputs, "solution", SkySolution)
        regions = get_input(inputs, "regions", HalphaRegionsInput)
        original = np.load(base.path(base.file), mmap_mode="r")
        data = np.load(projection.path(projection.file), mmap_mode="r")
        if projection.stats_file is None:
            raise InvalidInputError("Hα 投影缺少共享统计，请重新投影")
        statistics = np.load(projection.path(projection.stats_file))
        sh, sw = statistics.shape[:2]
        proxy = downscale(original, sw)
        strokes = [
            Stroke(label=s.label, radius=s.radius, points=tuple(s.points)) for s in regions.strokes
        ]
        if projection.panorama:  # 整幅天空都已按星空对齐；无覆盖处由视角蒙版排除
            support = np.ones((sh, sw), dtype=np.float32)
        else:
            support = coverage_weight(
                np.asarray(solution.support), sw, sh, solution.camera.width, solution.camera.height
            )
        valid_weight = validity_weight(statistics[..., 2]) * support
        pmask = cv2.resize(mask, (sw, sh))
        clear = np.clip((regions.clear_above - np.arange(sh)[:, None] / sh) / 0.03, 0, 1)
        excluded = exclusion_mask(strokes, sw, sh)
        good = (pmask > 0.99) & (valid_weight > 0.99) & (clear > 0.99) & ~excluded
        if good.sum() < 100:
            raise InvalidInputError("有验证星支持的晴空范围太少，请检查定位、晴空范围与排除区域")
        baseline = float(np.percentile(statistics[..., 0][good], 20))
        signals = np.maximum(statistics[..., 0] - baseline - 2 * statistics[..., 1], 0)
        normalizer = max(float(np.percentile(signals[good], 99)), 1e-6)
        scale = float(np.median(proxy.mean(axis=2)[good]))
        w, h = projection.width, projection.height
        hard_excluded = exclusion_mask(strokes, w, h)
        soft_excluded = validity_weight((~excluded).astype(np.float32))
        quality = valid_weight * soft_excluded
        out = np.lib.format.open_memmap(
            ctx.workdir / "enhancement.npy", mode="w+", dtype=np.float32, shape=(h, w)
        )
        size = max(3, round(13 * w / base.width) | 1)
        pad = size * 2 + 6
        for y0 in range(0, h, 128):
            ctx.check_cancelled()
            y1 = min(h, y0 + 128)
            a0, a1 = max(0, y0 - pad), min(h, y1 + pad)
            if (h, w) == original.shape[:2]:
                strip = np.asarray(original[a0:a1])
            else:
                xx = np.broadcast_to(
                    ((np.arange(w) + 0.5) * base.width / w - 0.5).astype(np.float32), (a1 - a0, w)
                )
                yy = np.broadcast_to(
                    ((np.arange(a0, a1) + 0.5) * base.height / h - 0.5).astype(np.float32)[:, None],
                    (a1 - a0, w),
                )
                strip = cv2.remap(
                    original, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
            star = star_transmission(strip, size=size, threshold=max(scale * 0.8, 1e-5))[
                y0 - a0 : y1 - a0
            ]
            weight = np.clip((mask_rows(mask, w, h, y0, y1) - 0.95) / 0.05, 0, 1)
            weight *= np.clip((regions.clear_above - np.arange(y0, y1)[:, None] / h) / 0.03, 0, 1)
            weight *= (
                mask_rows(quality, w, h, y0, y1)
                * data[y0:y1, :, 2]
                * star
                * (~hard_excluded[y0:y1])
            )
            signal = np.clip(
                (data[y0:y1, :, 0] - baseline - 2 * data[y0:y1, :, 1]) / normalizer, 0, 1
            )
            out[y0:y1] = np.float32(scale) * weight * signal
            ctx.progress(y1, h, "保护地景、星核与排除区域")
        out.flush()
        preview = downscale(np.asarray(out), 1600)
        ctx.preview(
            "layer",
            np.asarray(np.clip(preview / max(scale, 1e-8), 0, 1) * 255 + 0.5, dtype=np.uint8),
        )
        for name, value in [
            ("baseline_rayleigh", baseline),
            ("normalizer_rayleigh", normalizer),
            ("rgb_scale", scale),
        ]:
            ctx.metric(name, value)
        metadata = {
            "source": "Finkbeiner v1.1, WHAM/VTSS/SHASSA",
            "url": "https://lambda.gsfc.nasa.gov/product/foreground/fg_halpha_info.html",
            "license_url": "https://amundsen.swarthmore.edu/ack.html",
            "sha256": projection.hashes,
            "clear_above": regions.clear_above,
            "validation_rms_px": solution.validation_rms_px,
            "validation_p95_px": solution.validation_p95_px,
            "baseline_rayleigh": baseline,
            "normalizer_rayleigh": normalizer,
            "rgb_scale": scale,
            "label": "External H-alpha observation enhancement; display composite, not photometry",
        }
        (ctx.workdir / "provenance.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        del out
        return {
            "enhancement": HalphaEnhancement(
                file="enhancement.npy",
                width=w,
                height=h,
                baseline=baseline,
                normalizer=normalizer,
                rgb_scale=scale,
                source_hashes=projection.hashes,
            ),
            "image": ImageLayer(file="enhancement.npy", width=w, height=h, channels=1),
        }


class HalphaApplyParams(BaseModel):
    strength: float = Field(
        0.35,
        ge=0,
        le=1,
        title="Hα 图层强度",
        description="0 保留原图；仅调整外部观测层，不重算定位与投影。",
        json_schema_extra={"x-ui": {"basic": True}},
    )


class HalphaApply(Operator[HalphaApplyParams]):
    id = "halpha_apply"
    version = 1
    title = "融合 Hα"
    params_model = HalphaApplyParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "image": ImageLayer,
        "enhancement": HalphaEnhancement,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "image": ImageLayer,
        "layer": HalphaEnhancement,
    }

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: HalphaApplyParams
    ) -> Mapping[str, Artifact]:
        base = get_input(inputs, "image", ImageLayer)
        layer = get_input(inputs, "enhancement", HalphaEnhancement)
        original = np.load(base.path(base.file), mmap_mode="r")
        enhancement = np.load(layer.path(layer.file), mmap_mode="r")
        h, w = enhancement.shape
        out = np.lib.format.open_memmap(
            ctx.workdir / "result.npy", mode="w+", dtype=np.float32, shape=(h, w, 3)
        )
        for y0 in range(0, h, 128):
            ctx.check_cancelled()
            y1 = min(h, y0 + 128)
            if (h, w) == original.shape[:2]:
                strip = np.asarray(original[y0:y1])
            else:
                xx = np.broadcast_to(
                    ((np.arange(w) + 0.5) * base.width / w - 0.5).astype(np.float32), (y1 - y0, w)
                )
                yy = np.broadcast_to(
                    ((np.arange(y0, y1) + 0.5) * base.height / h - 0.5).astype(np.float32)[:, None],
                    (y1 - y0, w),
                )
                strip = cv2.remap(
                    original, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
            out[y0:y1] = apply_enhancement(strip, enhancement[y0:y1], params.strength)
            ctx.progress(y1, h, "融合外部 Hα 观测")
        out.flush()
        ctx.preview(
            "result",
            (
                stretch_params(downscale(original, 1600)).apply(downscale(out, 1600)) * 255 + 0.5
            ).astype(np.uint8),
        )
        del out
        shutil.copyfile(layer.path(layer.file), ctx.workdir / "halpha.npy")
        provenance = layer.path(layer.provenance_file)
        metadata = (
            json.loads(provenance.read_text(encoding="utf-8")) if provenance.is_file() else {}
        )
        metadata["strength"] = params.strength
        (ctx.workdir / "provenance.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        return {
            "image": ImageLayer(file="result.npy", width=w, height=h, channels=3),
            "layer": layer.model_copy(update={"file": "halpha.npy", "strength": params.strength}),
        }


class HalphaSnapshot(Operator[NoParams]):
    id = "halpha_snapshot"
    version = 2  # 另冻结全景视角与视角坐标蒙版
    title = "准备 Hα 草稿"
    params_model = NoParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {"snapshot": HalphaSnapshotInput}
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "image": ImageLayer,
        "protection": ImageLayer,
        "mask": SkyMask,
        "view_mask": SkyMask,
        "view": PanoramaView,
        "analysis": FrameAnalysis,
        "transforms": TransformSet,
    }

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: NoParams
    ) -> Mapping[str, Artifact]:
        snapshot = get_input(inputs, "snapshot", HalphaSnapshotInput)
        outputs = {}
        for name, ref in snapshot.artifacts.items():
            ctx.check_cancelled()
            art = artifact_type(ref.kind).model_validate(ref.data).bind(snapshot.path(ref.key))
            if isinstance(art, FrameAnalysis):
                # 只冻结解算所需的基准星表，帧表由服务缩为一帧。
                for frame in art.frames:
                    if frame.stars:
                        target = ctx.workdir / frame.stars
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(art.path(frame.stars), target)
            elif isinstance(art, (ImageLayer, SkyMask)):
                target = ctx.workdir / f"{name}.npy"
                # 缓存产物不可变，硬链接保持快照自包含；跨盘 / 不支持时复制。
                try:
                    os.link(art.path(art.file), target)
                except OSError:
                    shutil.copyfile(art.path(art.file), target)
                art = art.model_copy(update={"file": target.name})
            outputs[name] = art
        return outputs


class HalphaCompare(Operator[NoParams]):
    id = "halpha_compare"
    version = 2
    title = "Hα 底图草稿对比"
    params_model = NoParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer, "base": ImageLayer}
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: NoParams
    ) -> Mapping[str, Artifact]:
        ctx.check_cancelled()
        image = get_input(inputs, "image", ImageLayer)
        base = get_input(inputs, "base", ImageLayer)
        after = np.load(image.path(image.file), mmap_mode="r")
        original = np.load(base.path(base.file), mmap_mode="r")
        width = min(image.width, 2048)
        height = round(image.height * width / image.width)

        def sample(data: np.ndarray) -> np.ndarray:
            if data.shape[:2] == (height, width):
                return np.asarray(data, dtype=np.float32)
            # 与 apply 逐条带采样使用相同的像素中心与 OpenCV 插值量化。
            xx = np.broadcast_to(
                ((np.arange(width) + 0.5) * data.shape[1] / width - 0.5).astype(np.float32),
                (height, width),
            )
            yy = np.broadcast_to(
                ((np.arange(height) + 0.5) * data.shape[0] / height - 0.5).astype(np.float32)[
                    :, None
                ],
                (height, width),
            )
            return np.asarray(
                cv2.remap(data, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                dtype=np.float32,
            )

        ctx.progress(0, 1, "准备共同拉伸对比")
        result, before = sample(after), sample(original)
        display = stretch_params(before)
        ctx.preview("before", (display.apply(before) * 255 + 0.5).astype(np.uint8))
        ctx.preview("result", (display.apply(result) * 255 + 0.5).astype(np.uint8))
        np.save(ctx.workdir / "result.npy", result)
        ctx.progress(1, 1, "Hα 草稿完成")
        return {"image": ImageLayer(file="result.npy", width=width, height=height, channels=3)}


class HalphaExport(Operator[ExportParams]):
    """沿用原导出并附带外部图层 / 来源，不改变关闭路径的 export 版本或缓存。"""

    id = "halpha_export"
    version = 3  # 与 export v5 一致：可选导出按视角对齐的地景层
    title = "导出外部观测合成"
    params_model = ExportParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "image": ImageLayer,
        "meteors": MeteorLayer,
        "halpha": HalphaEnhancement,
        "alpha": ImageLayer,
        "ground": ViewGroundLayer,
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset({"alpha", "ground"})
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"files": ExportFiles}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: ExportParams
    ) -> Mapping[str, Artifact]:
        outputs = ExportOperator().run(ctx, inputs, params)
        files = outputs["files"]
        assert isinstance(files, ExportFiles)
        layer = get_input(inputs, "halpha", HalphaEnhancement)
        enhancement = np.load(layer.path(layer.file), mmap_mode="r")
        tmp = ctx.workdir / "halpha_bgr.npy"
        rgb = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.uint16, shape=(layer.height, layer.width, 3)
        )
        color = np.array([0.28, 0.12, 1], np.float32) * np.float32(layer.strength * 65535)
        for y0 in range(0, layer.height, 128):
            ctx.check_cancelled()
            y1 = min(layer.height, y0 + 128)
            rgb[y0:y1] = np.clip(enhancement[y0:y1, :, None] * color + 0.5, 0, 65535).astype(
                np.uint16
            )
        rgb.flush()
        name = "halpha_enhancement_linear_16bit.tif"
        written = _write(ctx.workdir / name, rgb, "layer_tiff16")
        del rgb
        tmp.unlink()
        metadata = "halpha_provenance.json"
        shutil.copyfile(layer.path(layer.provenance_file), ctx.workdir / metadata)
        return {
            "files": ExportFiles(
                files=[
                    *files.files,
                    written,
                    ExportedFile(
                        name=metadata,
                        format="metadata",
                        size=(ctx.workdir / metadata).stat().st_size,
                    ),
                ]
            )
        }
