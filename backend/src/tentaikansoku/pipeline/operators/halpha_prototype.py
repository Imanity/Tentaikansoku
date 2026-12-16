"""POST-11 实验算子，仅由原型脚本注册，尚不进入正式模板 / API。"""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np
from pydantic import BaseModel, Field
from scipy.spatial import ConvexHull

from tentaikansoku.core.display import stretch_params
from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.halpha import (
    fit_sky,
    fuse_halpha,
    galactic_pixels,
    radec_vectors,
    sample_car,
    star_transmission,
)
from tentaikansoku.core.segment import mask_rows
from tentaikansoku.pipeline.alignment import CameraSpec
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer, register_artifact
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.operators.stack import downscale


@register_artifact
class HalphaSource(Artifact):
    """只读快照的结构化项目输入；脚本把文件 SHA256 和来源一起持久化。"""

    kind: ClassVar[str] = "halpha_prototype_source"
    image_file: str
    mask_file: str
    stars_file: str
    camera: CameraSpec
    survey_dir: str
    fingerprints: dict[str, str]
    clear_above: float = Field(ge=0, le=1)
    provenance: dict[str, str]


@register_artifact
class SkySolution(Artifact):
    kind: ClassVar[str] = "halpha_sky_solution"
    camera: CameraSpec
    rotation: list[list[float]]
    matches: int
    validation_rms_px: float
    validation_p95_px: float
    file: str = "solution.json"
    support: list[tuple[float, float]] = Field(default_factory=list)


@register_artifact
class HalphaProjection(Artifact):
    kind: ClassVar[str] = "halpha_projection"
    file: str
    width: int
    height: int
    stats_file: str | None = None
    hashes: dict[str, str] = Field(default_factory=dict)
    panorama: bool = Field(
        False,
        description="投影在全景视角中：整幅天空都已按星空对齐到基准帧，不再限制在定位星的凸包内",
    )


class SolveParams(BaseModel):
    fov: float = Field(
        25,
        ge=12,
        le=28,
        title="局部解算视场（度）",
        description="把畸变射线投影到虚拟针孔视场后离线匹配；默认星库支持 10–30 度。",
    )


class _NumpyCompat:
    """仅替换 tetra3 模块的 np 引用，兼容它调用已移除的 np.math；不修改 NumPy。"""

    math = math

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)


def tetra_solver() -> Any:
    """延迟加载可选 Apache-2.0 解算器；正常管线不加载它或其星库。"""
    module = importlib.import_module("tetra3.tetra3")
    module.__dict__["np"] = _NumpyCompat()
    return module.Tetra3()


class HalphaSolveOperator(Operator[SolveParams]):
    id = "halpha_solve_prototype"
    version = 3
    title = "Hα 天球解算原型"
    params_model = SolveParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {"source": HalphaSource}
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"solution": SkySolution}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: SolveParams
    ) -> Mapping[str, Artifact]:
        source = get_input(inputs, "source", HalphaSource)
        c = source.camera.to_core()
        stars = np.load(source.stars_file)
        mask = np.load(source.mask_file)
        xx = np.clip((stars["x"] * mask.shape[1] / c.width).astype(int), 0, mask.shape[1] - 1)
        yy = np.clip((stars["y"] * mask.shape[0] / c.height).astype(int), 0, mask.shape[0] - 1)
        stars = stars[(mask[yy, xx] > 250) & (stars["ecc"] < 0.85)]
        rays = c.pixel_to_ray(stars["x"], stars["y"])
        solver = tetra_solver()
        pairs: dict[int, tuple[Any, Any]] = {}
        crops = []
        points = [(x, y) for y in [0.14, 0.36, 0.59, 0.76] for x in [0.10, 0.30, 0.50, 0.70, 0.90]]
        f = 1024 / (2 * np.tan(np.deg2rad(params.fov) / 2))
        for i, (x, y) in enumerate(points):
            ctx.check_cancelled()
            z = c.pixel_to_ray([x * c.width], [y * c.height])[0]
            right = np.cross([0, 1, 0], z)
            right /= np.linalg.norm(right)
            basis = np.stack([right, np.cross(z, right), z], axis=1)
            r = rays @ basis
            p = r[:, :2] / r[:, 2:] * f + 512
            good = (r[:, 2] > 0) & np.all((p > 0) & (p < 1024), axis=1)
            ids = np.flatnonzero(good)[:70]
            if len(ids) >= 12:
                result = solver.solve_from_centroids(
                    p[ids][:, ::-1],
                    (1024, 1024),
                    fov_estimate=params.fov,
                    fov_max_error=1,
                    match_radius=0.003,
                    solve_timeout=1500,
                    return_matches=True,
                )
                if result["RA"] is not None and result["Matches"] >= 12:
                    sky = radec_vectors(np.asarray(result["matched_stars"], np.float64)[:, :2])
                    for centroid, vector in zip(result["matched_centroids"], sky, strict=True):
                        # tetra3 坐标中心为 size/2；虚拟图构造同样如此，避免引入半像素偏移。
                        idx = int(
                            ids[
                                np.argmin(
                                    np.linalg.norm(p[ids] - np.asarray(centroid)[::-1], axis=1)
                                )
                            ]
                        )
                        pairs[idx] = (np.array([stars["x"][idx], stars["y"][idx]]), vector)
                    crops.append(
                        {"x_fraction": x, "y_fraction": y, "matches": int(result["Matches"])}
                    )
            ctx.progress(i + 1, len(points), "匹配星表")
        if len(pairs) < 40:
            raise InvalidInputError("已识别恒星不足 40 颗，不能自动融合 Hα")
        xy = np.asarray([p[0] for p in pairs.values()], np.float64)
        sky = np.asarray([p[1] for p in pairs.values()], np.float64)
        # 固定种子的独立留出，不把拟合残差冒充验证误差。
        order = np.random.default_rng(20261205).permutation(len(xy))
        hold, train = order[: max(12, len(xy) // 4)], order[max(12, len(xy) // 4) :]
        check = fit_sky(xy[train], sky[train], c)
        px, py = check.camera.ray_to_pixel(sky[hold] @ check.rotation.T)
        errors = np.linalg.norm(np.column_stack((px, py)) - xy[hold], axis=1)
        rms, p95 = float(np.sqrt(np.mean(errors**2))), float(np.percentile(errors, 95))
        ctx.metric("validation_rms_px", rms)
        ctx.metric("validation_p95_px", p95)
        if not np.isfinite(errors).all() or p95 > 4:
            raise InvalidInputError(f"Hα 留出星点误差过大（P95 {p95:.2f}px），拒绝自动融合")
        fit = fit_sky(xy, sky, c)
        solution = SkySolution(
            camera=CameraSpec(**asdict(fit.camera)),
            rotation=fit.rotation.tolist(),
            matches=len(xy),
            validation_rms_px=rms,
            validation_p95_px=p95,
            support=[tuple(map(float, p)) for p in xy[ConvexHull(xy).vertices]],
        )
        report = {
            **solution.model_dump(),
            "crops": crops,
            "xy": xy.tolist(),
            "sky": sky.tolist(),
            "fit_residual_px": fit.residual_px.tolist(),
            "holdout_indices": hold.tolist(),
            "holdout_errors_px": errors.tolist(),
        }
        import json

        (ctx.workdir / solution.file).write_text(json.dumps(report, indent=2), encoding="utf-8")
        ctx.log.info("绝对天球解算完成", matches=len(xy), validation_rms_px=rms)
        return {"solution": solution}


class ProjectParams(BaseModel):
    proxy_width: int = Field(
        2048,
        ge=256,
        le=4096,
        title="代理宽度",
        description="交互验证只计算代理；full 渲染按原图尺寸逐条带投影。",
    )


class HalphaProjectOperator(Operator[ProjectParams]):
    id = "halpha_project_prototype"
    version = 2
    title = "Hα 巡天投影原型"
    params_model = ProjectParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "source": HalphaSource,
        "solution": SkySolution,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"projection": HalphaProjection}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: ProjectParams
    ) -> Mapping[str, Artifact]:
        # 科学 FITS 独立读取，保留物理单位 / WCS / NaN / 掩码，不经过照片解码器。
        fits = importlib.import_module("astropy.io.fits")
        wcs_module = importlib.import_module("astropy.wcs")
        source = get_input(inputs, "source", HalphaSource)
        solution = get_input(inputs, "solution", SkySolution)
        camera = solution.camera.to_core()
        width = camera.width if ctx.scale == "full" else min(params.proxy_width, camera.width)
        height = round(camera.height * width / camera.width)
        root = Path(source.survey_dir)
        with (
            fits.open(root / "Halpha_map.fits", memmap=True) as value,
            fits.open(root / "Halpha_error.fits", memmap=True) as error,
            fits.open(root / "Halpha_mask.fits", memmap=True) as mask,
        ):
            header = value[0].header
            wcs = wcs_module.WCS(header)
            if header.get("BUNIT", "").strip() != "R" or list(wcs.wcs.ctype) != [
                "GLON-CAR",
                "GLAT-CAR",
            ]:
                raise InvalidInputError("原型仅接受 Rayleigh 单位的 Finkbeiner Galactic CAR 数据")
            for other in [error, mask]:
                if not wcs.wcs.compare(wcs_module.WCS(other[0].header).wcs):
                    raise InvalidInputError("巡天强度、误差、标志图的 WCS 不一致")
            out = np.lib.format.open_memmap(
                ctx.workdir / "projection.npy",
                mode="w+",
                dtype=np.float32,
                shape=(height, width, 3),
            )
            rows = max(1, min(128, ctx.memory_budget // max(width * 256, 1)))
            for y0 in range(0, height, rows):
                ctx.check_cancelled()
                y1 = min(height, y0 + rows)
                y, x = np.mgrid[y0:y1, :width]
                xy = np.column_stack(
                    (
                        (x.ravel() + 0.5) * camera.width / width - 0.5,
                        (y.ravel() + 0.5) * camera.height / height - 0.5,
                    )
                )
                world = galactic_pixels(camera, np.asarray(solution.rotation), xy)
                source_pixels = wcs.all_world2pix(world, 0)
                sampled = sample_car(value[0].data, error[0].data, mask[0].data, source_pixels)
                out[y0:y1] = np.stack(sampled, axis=-1).reshape(y1 - y0, width, 3)
                ctx.progress(y1, height, "按天球坐标投影 Hα")
            out.flush()
        return {"projection": HalphaProjection(file="projection.npy", width=width, height=height)}


class FuseParams(BaseModel):
    strength: float = Field(
        0.35,
        ge=0,
        le=1,
        title="Hα 融合强度",
        description="0 位精确恢复底图；独立增强外部巡天观测，不代表本次曝光的信号。",
        json_schema_extra={"x-ui": {"basic": True}},
    )


class HalphaFuseOperator(Operator[FuseParams]):
    id = "halpha_fuse_prototype"
    version = 3
    title = "Hα 线性融合原型"
    params_model = FuseParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "source": HalphaSource,
        "projection": HalphaProjection,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: FuseParams
    ) -> Mapping[str, Artifact]:
        source = get_input(inputs, "source", HalphaSource)
        projection = get_input(inputs, "projection", HalphaProjection)
        original = np.load(source.image_file, mmap_mode="r")
        survey = np.load(projection.path(projection.file), mmap_mode="r")
        mask = np.load(source.mask_file).astype(np.float32) / 255
        w, h = projection.width, projection.height
        # 只在代理上估计整体显示尺度，条带间共用；禁止每条独立归一化造成接缝。
        proxy = downscale(original, 1536)
        ps = cv2.resize(
            np.asarray(survey), (proxy.shape[1], proxy.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        pm = cv2.resize(mask, (proxy.shape[1], proxy.shape[0]))
        clear = np.arange(proxy.shape[0])[:, None] / proxy.shape[0] < source.clear_above - 0.03
        valid = (pm > 0.99) & (ps[..., 2] > 0.99) & clear
        if valid.sum() < 100 and params.strength > 0:
            raise InvalidInputError("可用的晴空巡天覆盖太少")
        baseline = float(np.percentile(ps[..., 0][valid], 20)) if valid.any() else 0.0
        signal = np.maximum(ps[..., 0] - baseline - 2 * ps[..., 1], 0)
        normalizer = max(float(np.percentile(signal[valid], 99)), 1e-6) if valid.any() else 1.0
        scale = float(np.median(proxy.mean(axis=2)[valid])) if valid.any() else 0.0
        threshold = max(scale * 0.8, 1e-5)
        size = max(3, round(13 * w / source.camera.width) | 1)
        pad = 2 * size + 6
        out = np.lib.format.open_memmap(
            ctx.workdir / "result.npy", mode="w+", dtype=np.float32, shape=(h, w, 3)
        )
        rows = max(1, min(128, ctx.memory_budget // max(w * 128, 1)))
        changed = covered = 0
        for y0 in range(0, h, rows):
            ctx.check_cancelled()
            y1 = min(h, y0 + rows)
            a0, a1 = max(0, y0 - pad), min(h, y1 + pad)
            # 预览先按全图坐标抽取对应源区域，再缩放，避免整幅全分辨率常驻内存。
            if (h, w) == original.shape[:2]:
                strip = np.asarray(original[a0:a1])
            else:
                xmap = np.broadcast_to(
                    ((np.arange(w) + 0.5) * original.shape[1] / w - 0.5).astype(np.float32),
                    (a1 - a0, w),
                )
                ymap = np.broadcast_to(
                    ((np.arange(a0, a1) + 0.5) * original.shape[0] / h - 0.5).astype(np.float32)[
                        :, None
                    ],
                    (a1 - a0, w),
                )
                strip = cv2.remap(
                    original, xmap, ymap, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
            core = slice(y0 - a0, y1 - a0)
            star_weight = star_transmission(strip, size=size, threshold=threshold)[core]
            sky = np.clip((mask_rows(mask, w, h, y0, y1) - 0.95) / 0.05, 0, 1)
            clear_weight = np.clip(
                (source.clear_above - np.arange(y0, y1)[:, None] / h) / 0.03, 0, 1
            )
            weight = sky * clear_weight * survey[y0:y1, :, 2] * star_weight
            signal = np.clip(
                (survey[y0:y1, :, 0] - baseline - 2 * survey[y0:y1, :, 1]) / normalizer, 0, 1
            )
            out[y0:y1] = fuse_halpha(
                strip[core], signal, weight, strength=params.strength, scale=scale
            )
            changed += int(np.count_nonzero(weight * signal))
            covered += int(np.count_nonzero(survey[y0:y1, :, 2]))
            ctx.progress(y1, h, "保护星点并融合 Hα")
        out.flush()
        before = np.asarray(downscale(original, 1600), dtype=np.float32)
        after = np.asarray(
            cv2.resize(
                np.asarray(out), (before.shape[1], before.shape[0]), interpolation=cv2.INTER_AREA
            ),
            dtype=np.float32,
        )
        stretch = stretch_params(before)
        ctx.preview("before", (stretch.apply(before) * 255 + 0.5).astype(np.uint8))
        ctx.preview("after", (stretch.apply(after) * 255 + 0.5).astype(np.uint8))
        ha = cv2.resize(
            np.asarray(survey), (before.shape[1], before.shape[0]), interpolation=cv2.INTER_AREA
        )
        display = np.clip((ha[..., 0] - baseline - 2 * ha[..., 1]) / normalizer, 0, 1) * ha[..., 2]
        ctx.preview("halpha", (display * 255 + 0.5).astype(np.uint8))
        for name, number in {
            "baseline_rayleigh": baseline,
            "normalizer_rayleigh": normalizer,
            "rgb_scale": scale,
            "survey_coverage": covered / (h * w),
            "changed_fraction": changed / (h * w),
        }.items():
            ctx.metric(name, number)
        import json

        (ctx.workdir / "provenance.json").write_text(
            json.dumps(
                {
                    "provenance": source.provenance,
                    "fingerprints": source.fingerprints,
                    "baseline_rayleigh": baseline,
                    "normalizer_rayleigh": normalizer,
                    "rgb_scale": scale,
                    "strength": params.strength,
                    "clear_above_fraction": source.clear_above,
                    "label": (
                        "RGB + external H-alpha composite; not a measurement from this exposure"
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return {"image": ImageLayer(file="result.npy", width=w, height=h, channels=3)}
