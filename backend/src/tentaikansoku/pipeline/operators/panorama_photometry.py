"""用共同天区的代理像素估计加性RGB背景，独立缓存以复用选帧。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar, Literal

import numpy as np
from pydantic import BaseModel, Field

from tentaikansoku.core.panorama import sample_region
from tentaikansoku.core.panorama_photometry import BackgroundOverlap, fit_background_offsets
from tentaikansoku.core.panorama_shared import safe_constant_headroom
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import ProxyFrames
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.operators.panorama_regional import publish_regional
from tentaikansoku.pipeline.operators.panorama_spatial import (
    sample_shared_background,
    sample_spatial_background,
)
from tentaikansoku.pipeline.panorama import (
    PanoramaGeometry,
    PanoramaPhotometry,
    PanoramaSources,
    SharedBackgroundValidation,
)
from tentaikansoku.pipeline.panorama_sampling import (
    close_mapping as _close,
)
from tentaikansoku.pipeline.panorama_sampling import (
    source_pixels as _source_pixels,
)
from tentaikansoku.pipeline.panorama_sampling import (
    valid_sky as _valid_sky,
)
from tentaikansoku.pipeline.segmentation import SkyMask


class PanoramaPhotometryParams(BaseModel):
    shadow_fraction: float = Field(
        0.5,
        ge=0,
        le=1,
        title="暗部保护比例",
        description="负修正最多使用源片天空0.1%低分位亮度的此比例，保护暗角与暗星；0禁止负修正。",
    )
    mode: Literal["none", "offset", "quadratic", "shared"] = Field(
        "offset",
        title="天空背景匹配",
        description=(
            "offset匹配常量；quadratic拟合逐帧低频差异；shared拟合共享背景，"
            "先比较相同采样的常量与空间场，并验证逐通道 / 色差，"
            "统一黑位 / 曝光预留高光，验证不足回退。不使用局部增益。"
        ),
        json_schema_extra={"x-ui": {"basic": True}},
    )
    max_correction: float = Field(
        0.05,
        ge=0.001,
        le=0.2,
        title="最大背景修正",
        description="线性满量程的每通道绝对修正上限；过大时保留原始背景，避免无约束外推。",
    )


class PanoramaPhotometryOperator(Operator[PanoramaPhotometryParams]):
    id: ClassVar[str] = "panorama_photometry"
    version: ClassVar[int] = 10
    title: ClassVar[str] = "匹配天空背景"
    description: ClassVar[str] = (
        "在共同天区做RGB差分；常量 / 逐帧二维保留锚点，共享场统一黑位和曝光，减少背景接缝。"
    )
    params_model = PanoramaPhotometryParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "sources": PanoramaSources,
        "geometry": PanoramaGeometry,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"photometry": PanoramaPhotometry}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: PanoramaPhotometryParams
    ) -> Mapping[str, Artifact]:
        sources = get_input(inputs, "sources", PanoramaSources)
        geometry = get_input(inputs, "geometry", PanoramaGeometry)
        identities = [f.frame.id for f in geometry.frames]
        if params.mode == "none":
            return {
                "photometry": PanoramaPhotometry(
                    frame_ids=identities,
                    offsets=np.zeros((len(identities), 3)).tolist(),
                    model="none",
                )
            }
        proxies, mask_art = sources.resolve("proxies"), sources.resolve("mask")
        assert isinstance(proxies, ProxyFrames)
        assert isinstance(mask_art, SkyMask)
        sky, camera = mask_art.load(), geometry.camera.to_core()
        proxy_index = {frame.id: frame for frame in proxies.frames}
        grid_x, grid_y = np.meshgrid(
            np.linspace(4, camera.width - 5, 18), np.linspace(4, camera.height - 5, 12)
        )
        gx, gy = grid_x.astype(np.float32), grid_y.astype(np.float32)
        own_valid = _valid_sky(sky, camera, gx, gy) > 0.95
        camera_rays = camera.pixel_to_ray(gx, gy)
        overlaps: list[BackgroundOverlap] = []
        lower_bounds = np.zeros((len(identities), 3), np.float32)
        for i, frame in enumerate(geometry.frames):
            ctx.check_cancelled()
            proxy = proxy_index[frame.frame.id]
            image = np.load(proxies.path(proxy.file), mmap_mode="r")
            try:
                step = max(1, int(np.ceil(max(image.shape[:2]) / 256)))
                rows, cols = np.mgrid[0 : image.shape[0] : step, 0 : image.shape[1] : step]
                full_x = ((cols + 0.5) * camera.width / image.shape[1] - 0.5).astype(np.float32)
                full_y = ((rows + 0.5) * camera.height / image.shape[0] - 0.5).astype(np.float32)
                shadow_sky = _valid_sky(sky, camera, full_x, full_y) > 0.95
                if shadow_sky.any():
                    sample = np.asarray(image[::step, ::step], dtype=np.float32) / 65535
                    lower_bounds[i] = (
                        -np.quantile(sample[shadow_sky], 0.001, axis=0) * params.shadow_fraction
                    )
                x, y = (
                    (gx + 0.5) * image.shape[1] / camera.width - 0.5,
                    (gy + 0.5) * image.shape[0] / camera.height - 0.5,
                )
                left = sample_region(image, x, y) / 65535
                world = (camera_rays @ np.asarray(frame.rotation.matrix).T).reshape(*gx.shape, 3)
                for gap in (1, 4, 16):
                    j = i - gap
                    if j < 0:
                        continue
                    ctx.check_cancelled()
                    other = geometry.frames[j]
                    target = np.load(proxies.path(proxy_index[other.frame.id].file), mmap_mode="r")
                    try:
                        sx, sy = _source_pixels(camera, world, other.rotation)
                        valid = own_valid & (_valid_sky(sky, camera, sx, sy) > 0.95)
                        tx, ty = (
                            (sx + 0.5) * target.shape[1] / camera.width - 0.5,
                            (sy + 0.5) * target.shape[0] / camera.height - 0.5,
                        )
                        right = sample_region(target, tx, ty) / 65535
                        valid &= (left.min(axis=2) > 1e-5) & (right.min(axis=2) > 1e-5)
                        valid &= (left.max(axis=2) < 0.95) & (right.max(axis=2) < 0.95)
                        difference = (right - left)[valid]
                        if len(difference) >= 25:
                            take = np.linspace(
                                0, len(difference) - 1, min(128, len(difference))
                            ).astype(int)
                            overlaps.append(BackgroundOverlap(i, j, difference[take]))
                    finally:
                        _close(target)
            finally:
                _close(image)
            ctx.progress(
                i + 1, len(identities), "取样共同天区背景", fraction=0.8 * (i + 1) / len(identities)
            )
        fit = fit_background_offsets(
            len(identities),
            overlaps,
            anchor=identities.index(geometry.anchor),
            check=ctx.check_cancelled,
            max_correction=params.max_correction,
            lower_bounds=lower_bounds,
        )
        shared_reason: str | None = None
        shared_validation: SharedBackgroundValidation | None = None
        shared_rank = 0
        shared_constraint_refined, shared_candidate_peak, shared_peak = False, 0.0, 0.0
        if params.mode == "shared":
            shared = sample_shared_background(
                ctx,
                geometry,
                proxies,
                sky,
                fit.offsets,
                shadow_fraction=params.shadow_fraction,
                max_correction=params.max_correction,
            )
            shared_reason, shared_rank = shared.reason, shared.rank
            shared_validation = SharedBackgroundValidation(
                constant_valid=shared.matched_valid,
                constant_error=shared.matched_baseline,
                constant_chroma=shared.matched_chroma,
                spatial_error=shared.spatial_validation,
                spatial_reason=shared.spatial_reason,
                chosen_chroma=shared.validation_chroma if shared.accepted else None,
                regional=shared.regional,
                regional_model=shared.regional_model,
            )
            if shared.regional is not None:
                publish_regional(ctx, shared.regional)
            shared_constraint_refined, shared_candidate_peak, shared_peak = (
                shared.constraint_refined,
                shared.candidate_peak,
                shared.peak,
            )
            ctx.metric(
                "photometry_shared_applied", float(shared.accepted and shared.model == "shared")
            )
            ctx.metric(
                "photometry_matched_constant_applied",
                float(shared.accepted and shared.model == "constant"),
            )
            ctx.metric("photometry_matched_constant_valid", float(shared.matched_valid))
            ctx.metric("photometry_matched_constant_error", shared.matched_baseline)
            ctx.metric("photometry_matched_constant_chroma", shared.matched_chroma)
            ctx.metric("photometry_spatial_candidate_error", shared.spatial_validation)
            if shared.accepted:
                ctx.metric("photometry_selected_chroma", shared.validation_chroma)
            ctx.metric("photometry_shared_rank", shared.rank)
            ctx.metric("photometry_shared_baseline", shared.baseline)
            ctx.metric("photometry_shared_validation", shared.after)
            ctx.metric("photometry_shared_worsened_pairs", shared.worsened_pairs)
            ctx.metric("photometry_shared_candidate_peak", shared.candidate_peak)
            ctx.metric("photometry_shared_peak", shared.peak)
            ctx.metric("photometry_shared_constraint_refined", float(shared.constraint_refined))
            ctx.log.info(
                "共享背景验证完成",
                applied=shared.accepted,
                reason=shared.reason,
                rank=shared.rank,
                baseline=shared.baseline,
                validation=shared.after,
            )
            if shared.accepted:
                ctx.metric("photometry_applied", 1)
                ctx.metric("photometry_samples", shared.samples)
                ctx.metric("photometry_validation_before", shared.before)
                ctx.metric("photometry_validation_after", shared.after)
                ctx.metric("photometry_pedestal", shared.pedestal)
                ctx.metric("photometry_output_scale", shared.output_scale)
                ctx.progress(1, 1, "共享背景验证完成")
                return {
                    "photometry": PanoramaPhotometry(
                        frame_ids=identities,
                        offsets=shared.offsets.tolist(),
                        shared_coefficients=shared.coefficients.tolist(),
                        shared_validation=shared_validation,
                        shared_fallback=shared.model == "constant",
                        shared_reason=shared.reason,
                        shared_rank=shared.rank,
                        shared_constraint_refined=shared.constraint_refined,
                        shared_candidate_peak=shared.candidate_peak,
                        shared_peak=shared.peak,
                        pedestal=shared.pedestal,
                        output_scale=shared.output_scale,
                        model="shared" if shared.model == "shared" else "constant_headroom",
                        applied=True,
                        connected=identities,
                        samples=shared.samples,
                        validation_before=shared.before,
                        validation_after=shared.after,
                    )
                }
        if params.mode == "quadratic":
            spatial = sample_spatial_background(
                ctx,
                geometry,
                proxies,
                sky,
                fit.offsets,
                lower_bounds,
                shadow_fraction=params.shadow_fraction,
                max_correction=params.max_correction,
            )
            ctx.metric("photometry_spatial_applied", float(spatial.accepted))
            ctx.metric("photometry_spatial_baseline", spatial.baseline)
            ctx.metric("photometry_spatial_validation", spatial.after)
            ctx.metric("photometry_spatial_worsened_pairs", spatial.worsened_pairs)
            ctx.log.info(
                "二维天空背景验证完成",
                applied=spatial.accepted,
                constant_error=spatial.baseline,
                spatial_error=spatial.after,
            )
            if spatial.accepted:
                ctx.metric("photometry_applied", 1)
                ctx.metric("photometry_samples", spatial.samples)
                ctx.metric("photometry_validation_before", spatial.before)
                ctx.metric("photometry_validation_after", spatial.after)
                ctx.metric("photometry_shadow_limited_frames", spatial.limited_frames)
                ctx.progress(1, 1, "二维背景验证完成")
                return {
                    "photometry": PanoramaPhotometry(
                        frame_ids=identities,
                        offsets=np.zeros_like(fit.offsets).tolist(),
                        coefficients=spatial.coefficients.tolist(),
                        floors=lower_bounds.tolist(),
                        model="quadratic",
                        applied=True,
                        connected=[identities[i] for i in spatial.connected],
                        samples=spatial.samples,
                        validation_before=spatial.before,
                        validation_after=spatial.after,
                        shadow_limited_frames=spatial.limited_frames,
                    )
                }
        fallback_offsets = fit.offsets
        fallback_applied = fit.accepted
        pedestal, output_scale = 0.0, 1.0
        if params.mode == "shared" and fallback_applied:
            headroom = safe_constant_headroom(fallback_offsets, params.max_correction)
            if headroom is None:
                fallback_offsets = np.zeros_like(fallback_offsets)
                fallback_applied = False
            else:
                pedestal, output_scale = headroom
        ctx.metric("photometry_applied", float(fallback_applied))
        ctx.metric("photometry_samples", fit.samples)
        ctx.metric("photometry_validation_before", fit.validation_before)
        ctx.metric("photometry_validation_after", fit.validation_after)
        ctx.metric("photometry_shadow_limited_frames", fit.limited_frames)
        ctx.log.info(
            "天空背景匹配完成",
            applied=fallback_applied,
            connected=len(fit.connected),
            samples=fit.samples,
            validation_before=fit.validation_before,
            validation_after=fit.validation_after,
        )
        ctx.progress(1, 1, "天空背景验证完成")
        return {
            "photometry": PanoramaPhotometry(
                frame_ids=identities,
                offsets=fallback_offsets.tolist(),
                connected=[identities[i] for i in fit.connected],
                applied=fallback_applied,
                validation_before=fit.validation_before,
                validation_after=fit.validation_after,
                samples=fit.samples,
                shadow_limited_frames=fit.limited_frames,
                model="offset" if fallback_applied else "none",
                pedestal=pedestal,
                output_scale=output_scale,
                spatial_fallback=params.mode == "quadratic",
                shared_fallback=params.mode == "shared",
                shared_reason=shared_reason,
                shared_validation=shared_validation,
                shared_rank=shared_rank,
                shared_constraint_refined=shared_constraint_refined,
                shared_candidate_peak=shared_candidate_peak,
                shared_peak=shared_peak,
            )
        }
