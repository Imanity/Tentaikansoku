"""用共同天区的代理像素估计加性RGB背景，独立缓存以复用选帧。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar, Literal

import numpy as np
from pydantic import BaseModel, Field

from tentaikansoku.core.panorama import sample_region
from tentaikansoku.core.panorama_photometry import BackgroundOverlap, fit_background_offsets
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import ProxyFrames
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.operators.panorama import _close, _source_pixels, _valid_sky
from tentaikansoku.pipeline.panorama import PanoramaGeometry, PanoramaPhotometry, PanoramaSources
from tentaikansoku.pipeline.segmentation import SkyMask


class PanoramaPhotometryParams(BaseModel):
    shadow_fraction: float = Field(
        0.5,
        ge=0,
        le=1,
        title="暗部保护比例",
        description="负修正最多使用源片天空0.1%低分位亮度的此比例，保护暗角与暗星；0禁止负修正。",
    )
    mode: Literal["none", "offset"] = Field(
        "offset",
        title="天空背景匹配",
        description="用重叠天区的RGB差校正各源片背景；只加常量，不缩放星点通量。留出验证不通过时不应用。",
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
    version: ClassVar[int] = 1
    title: ClassVar[str] = "匹配天空背景"
    description: ClassVar[str] = (
        "在共同天区做稳健RGB差分，锚点颜色不变；减少不同时刻源片的背景接缝。"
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
                    frame_ids=identities, offsets=np.zeros((len(identities), 3)).tolist()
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
        ctx.metric("photometry_applied", float(fit.accepted))
        ctx.metric("photometry_samples", fit.samples)
        ctx.metric("photometry_validation_before", fit.validation_before)
        ctx.metric("photometry_validation_after", fit.validation_after)
        ctx.metric("photometry_shadow_limited_frames", fit.limited_frames)
        ctx.log.info(
            "天空背景匹配完成",
            applied=fit.accepted,
            connected=len(fit.connected),
            samples=fit.samples,
            validation_before=fit.validation_before,
            validation_after=fit.validation_after,
        )
        ctx.progress(1, 1, "天空背景验证完成")
        return {
            "photometry": PanoramaPhotometry(
                frame_ids=identities,
                offsets=fit.offsets.tolist(),
                connected=[identities[i] for i in fit.connected],
                applied=fit.accepted,
                validation_before=fit.validation_before,
                validation_after=fit.validation_after,
                samples=fit.samples,
                shadow_limited_frames=fit.limited_frames,
            )
        }
