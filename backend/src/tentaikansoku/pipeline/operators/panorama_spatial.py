"""二维天空背景的有界代理采样；大图计算仍在天空合并的瓦片中执行。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from tentaikansoku.core.panorama import sample_region
from tentaikansoku.core.panorama_background import (
    F32,
    BackgroundSupport,
    SpatialBackgroundFit,
    SpatialOverlap,
    fit_spatial_background,
)
from tentaikansoku.core.panorama_sampling import (
    background_candidate_grid,
    balanced_background_samples,
    safe_background_mask,
)
from tentaikansoku.core.panorama_shared import SharedBackgroundFit, fit_shared_background
from tentaikansoku.pipeline.frames import ProxyFrames
from tentaikansoku.pipeline.operator import OpContext
from tentaikansoku.pipeline.panorama import PanoramaGeometry
from tentaikansoku.pipeline.panorama_sampling import (
    close_mapping as _close,
)
from tentaikansoku.pipeline.panorama_sampling import (
    source_pixels as _source_pixels,
)
from tentaikansoku.pipeline.panorama_sampling import (
    valid_sky as _valid_sky,
)


@dataclass(frozen=True)
class BackgroundSamples:
    overlaps: tuple[SpatialOverlap, ...]
    support: tuple[BackgroundSupport, ...]


def _sample_background(
    ctx: OpContext,
    geometry: PanoramaGeometry,
    proxies: ProxyFrames,
    sky: F32,
    *,
    shadow_fraction: float,
    balanced: bool = False,
) -> BackgroundSamples:
    """最多同时读取两个代理，统一天球宏块留出。"""
    camera = geometry.camera.to_core()
    proxy_index = {f.id: f for f in proxies.frames}
    proxy_width = min(proxy_index[f.frame.id].width for f in geometry.frames)
    proxy_height = min(proxy_index[f.frame.id].height for f in geometry.frames)
    mask_distance = cv2.distanceTransform((sky > 0.95).astype(np.uint8), cv2.DIST_L2, 3)
    sampling_sky = safe_background_mask(sky, proxy_width, proxy_height) if balanced else sky
    if balanced:
        gx, gy = background_candidate_grid(camera.width, camera.height, proxy_width, proxy_height)
    else:
        gx, gy = (
            a.astype(np.float32)
            for a in np.meshgrid(
                np.linspace(4, camera.width - 5, 36), np.linspace(4, camera.height - 5, 28)
            )
        )
    own_sky = _valid_sky(sampling_sky, camera, gx, gy) > 0.95
    rays = camera.pixel_to_ray(gx, gy)
    pairs = sum(max(0, len(geometry.frames) - gap) for gap in (1, 4, 16))
    cap = min(256, 48000 // max(1, pairs))

    def edge_flags(x: F32, y: F32, width: int, height: int) -> npt.NDArray[np.uint8]:
        px, py = (x + 0.5) * width / camera.width - 0.5, (y + 0.5) * height / camera.height - 0.5
        band = 0.1 * min(width, height)
        tags = (
            (px < band).astype(np.uint8)
            | ((px > width - 1 - band).astype(np.uint8) << 1)
            | ((py < band).astype(np.uint8) << 2)
            | ((py > height - 1 - band).astype(np.uint8) << 3)
        )
        mx, my = (
            (x + 0.5) * sky.shape[1] / camera.width - 0.5,
            (y + 0.5) * sky.shape[0] / camera.height - 0.5,
        )
        distance = sample_region(mask_distance, mx, my) * min(
            width / sky.shape[1], height / sky.shape[0]
        )
        return np.asarray(tags | ((distance < band).astype(np.uint8) << 4), dtype=np.uint8)

    overlaps: list[SpatialOverlap] = []
    support: list[BackgroundSupport] = []
    for i, frame in enumerate(geometry.frames):
        ctx.check_cancelled()
        image = np.load(proxies.path(proxy_index[frame.frame.id].file), mmap_mode="r")
        try:
            # 中值先抑制局部星点，防止亮星提高暗部保护所允许的负修正。
            smooth = cv2.medianBlur(image, 5)
            sx, sy = np.meshgrid(
                np.linspace(0, camera.width - 1, 65, dtype=np.float32),
                np.linspace(0, camera.height - 1, 49, dtype=np.float32),
            )
            sx, sy = sx.astype(np.float32), sy.astype(np.float32)
            valid_support = _valid_sky(sky, camera, sx, sy) > 0.95
            px, py = (
                (sx + 0.5) * image.shape[1] / camera.width - 0.5,
                (sy + 0.5) * image.shape[0] / camera.height - 0.5,
            )
            floor = np.asarray(
                -sample_region(smooth, px, py)[valid_support] / 65535 * shadow_fraction,
                dtype=np.float32,
            )
            support.append(
                BackgroundSupport(
                    np.column_stack(
                        [
                            2 * (sx[valid_support] + 0.5) / camera.width - 1,
                            2 * (sy[valid_support] + 0.5) / camera.height - 1,
                        ]
                    ).astype(np.float32),
                    floor,
                )
            )
            px, py = (
                (gx + 0.5) * image.shape[1] / camera.width - 0.5,
                (gy + 0.5) * image.shape[0] / camera.height - 0.5,
            )
            left = sample_region(smooth, px, py) / 65535
            del smooth
            world = (rays @ np.asarray(frame.rotation.matrix).T).reshape(*gx.shape, 3)
            # 所有边按同一天球宏块留出，避免同一位置从别的配对泄漏到训练集。
            longitude = np.arctan2(world[..., 0], world[..., 2])
            latitude = np.arctan2(-world[..., 1], np.hypot(world[..., 0], world[..., 2]))
            held_out = (np.floor(longitude / 0.18) + 2 * np.floor(latitude / 0.18)) % 5 == 0
            blocks = np.stack(
                (np.floor(longitude / 0.18), np.floor(latitude / 0.18)), axis=-1
            ).astype(np.int32)
            for gap in (1, 4, 16):
                j = i - gap
                if j < 0:
                    continue
                ctx.check_cancelled()
                other = geometry.frames[j]
                target = np.load(proxies.path(proxy_index[other.frame.id].file), mmap_mode="r")
                try:
                    tx, ty = _source_pixels(camera, world, other.rotation)
                    valid = own_sky & (_valid_sky(sampling_sky, camera, tx, ty) > 0.95)
                    px, py = (
                        (tx + 0.5) * target.shape[1] / camera.width - 0.5,
                        (ty + 0.5) * target.shape[0] / camera.height - 0.5,
                    )
                    right = sample_region(cv2.medianBlur(target, 5), px, py) / 65535
                    valid &= (left.min(axis=2) > 1e-5) & (right.min(axis=2) > 1e-5)
                    valid &= (left.max(axis=2) < 0.95) & (right.max(axis=2) < 0.95)
                    if valid.sum() >= 48:
                        take = np.linspace(
                            0, int(valid.sum()) - 1, min(256, int(valid.sum()))
                        ).astype(int)
                        source_xy = np.stack(
                            [2 * (gx + 0.5) / camera.width - 1, 2 * (gy + 0.5) / camera.height - 1],
                            axis=-1,
                        )[valid][take]
                        target_xy = np.stack(
                            [2 * (tx + 0.5) / camera.width - 1, 2 * (ty + 0.5) / camera.height - 1],
                            axis=-1,
                        )[valid][take]
                        edge_tags = None
                        report = None
                        if balanced:
                            tags = np.stack(
                                (
                                    edge_flags(gx, gy, image.shape[1], image.shape[0]),
                                    edge_flags(tx, ty, target.shape[1], target.shape[0]),
                                ),
                                axis=-1,
                            )[valid]
                            positions = np.stack(
                                (
                                    (gx + 0.5) * image.shape[1] / camera.width - 0.5,
                                    (gy + 0.5) * image.shape[0] / camera.height - 0.5,
                                    px,
                                    py,
                                ),
                                axis=-1,
                            )[valid]
                            selection = balanced_background_samples(
                                positions,
                                blocks[valid],
                                held_out[valid],
                                cap=cap,
                                edge_tags=tags,
                                check=ctx.check_cancelled,
                            )
                            take = selection.indices
                            report = selection.report
                            edge_tags = tags[take]
                            source_xy = np.stack(
                                (
                                    2 * (gx + 0.5) / camera.width - 1,
                                    2 * (gy + 0.5) / camera.height - 1,
                                ),
                                axis=-1,
                            )[valid][take]
                            target_xy = np.stack(
                                (
                                    2 * (tx + 0.5) / camera.width - 1,
                                    2 * (ty + 0.5) / camera.height - 1,
                                ),
                                axis=-1,
                            )[valid][take]
                        overlaps.append(
                            SpatialOverlap(
                                i,
                                j,
                                source_xy,
                                target_xy,
                                (right - left)[valid][take],
                                held_out[valid][take],
                                blocks[valid][take],
                                edge_tags,
                                report,
                            )
                        )
                finally:
                    _close(target)
        finally:
            _close(image)
        ctx.progress(
            i + 1,
            len(geometry.frames),
            "取样二维背景与暗部",
            fraction=0.8 + 0.15 * (i + 1) / len(geometry.frames),
        )
    return BackgroundSamples(tuple(overlaps), tuple(support))


def sample_spatial_background(
    ctx: OpContext,
    geometry: PanoramaGeometry,
    proxies: ProxyFrames,
    sky: F32,
    baseline: F32,
    lower_bounds: F32,
    *,
    shadow_fraction: float,
    max_correction: float,
) -> SpatialBackgroundFit:
    """采样并拟合每帧二维背景，保留原有常量回退策略。"""
    if len(geometry.frames) > 300:
        return SpatialBackgroundFit(np.zeros((len(geometry.frames), 6, 3), np.float32), False)
    samples = _sample_background(ctx, geometry, proxies, sky, shadow_fraction=shadow_fraction)
    return fit_spatial_background(
        len(geometry.frames),
        samples.overlaps,
        samples.support,
        anchor=next(i for i, f in enumerate(geometry.frames) if f.frame.id == geometry.anchor),
        baseline=baseline,
        check=ctx.check_cancelled,
        max_correction=max_correction,
        lower_bounds=lower_bounds,
    )


def sample_shared_background(
    ctx: OpContext,
    geometry: PanoramaGeometry,
    proxies: ProxyFrames,
    sky: F32,
    baseline: F32,
    *,
    shadow_fraction: float,
    max_correction: float,
) -> SharedBackgroundFit:
    """复用同一有界取样，拟合共享相机场与逐帧常量。"""
    if len(geometry.frames) > 300:
        return SharedBackgroundFit(
            np.zeros((len(geometry.frames), 3), np.float32), np.zeros((6, 3), np.float32)
        )
    samples = _sample_background(
        ctx, geometry, proxies, sky, shadow_fraction=shadow_fraction, balanced=True
    )
    rows, columns = np.nonzero(sky > 0)
    domain = np.array([[-1, -1], [1, 1]], np.float32)
    if len(rows):
        domain = np.clip(
            np.array(
                [
                    [
                        2 * (columns.min() - 1) / sky.shape[1] - 1,
                        2 * (rows.min() - 1) / sky.shape[0] - 1,
                    ],
                    [
                        2 * (columns.max() + 2) / sky.shape[1] - 1,
                        2 * (rows.max() + 2) / sky.shape[0] - 1,
                    ],
                ],
                np.float32,
            ),
            -1,
            1,
        )
    return fit_shared_background(
        len(geometry.frames),
        samples.overlaps,
        anchor=next(i for i, f in enumerate(geometry.frames) if f.frame.id == geometry.anchor),
        baseline=baseline,
        check=ctx.check_cancelled,
        max_correction=max_correction,
        domain=domain,
        memory_budget=max(1, ctx.memory_budget // 2),
    )
