"""代理分辨率接缝规划：同时只保留一对源图，不累计整序列图像。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tentaikansoku.core.panorama import F32, SphereBounds, sample_region
from tentaikansoku.core.panorama_background import evaluate_background
from tentaikansoku.core.panorama_seam import I32, SeamSource, optimize_pair_seam
from tentaikansoku.core.panorama_shared import evaluate_shared_background
from tentaikansoku.pipeline.frames import ProxyFrames
from tentaikansoku.pipeline.operator import OpContext
from tentaikansoku.pipeline.panorama import PanoramaGeometry, PanoramaPhotometry, PanoramaSeamStats
from tentaikansoku.pipeline.panorama_sampling import (
    close_mapping,
    source_pixels,
    source_score,
    valid_sky,
)


@dataclass(frozen=True)
class SeamPlan:
    preferred: I32
    score: F32
    stats: PanoramaSeamStats


def plan_seams(
    ctx: OpContext,
    geometry: PanoramaGeometry,
    proxies: ProxyFrames,
    sky: F32,
    photometry: PanoramaPhotometry,
    extent: SphereBounds,
    labels: I32,
    scores: F32,
) -> SeamPlan:
    """在长边≤1200代理图规划单源图割，每对最多10万图节点。"""
    ph, pw = labels.shape
    ratio = min(1, 1200 / max(pw, ph))
    w, h = max(8, round(pw * ratio)), max(8, round(ph * ratio))
    yy, xx = np.mgrid[:h, :w]
    py = np.minimum(ph - 1, ((yy + 0.5) * ph / h).astype(int))
    px = np.minimum(pw - 1, ((xx + 0.5) * pw / w).astype(int))
    original = labels[py, px].copy()
    current = original.copy()
    reference = scores[py, px]
    camera = geometry.camera.to_core()
    world = extent.rays(xx, yy, w, h)
    qualities = np.asarray([f.quality for f in geometry.frames])
    ranks = np.argsort(np.argsort(qualities)) / max(1, len(qualities) - 1)
    proxy_index = {f.id: f for f in proxies.frames}
    corrections = dict(zip(photometry.frame_ids, photometry.offsets, strict=True))

    def warp(i: int) -> SeamSource:
        frame = geometry.frames[i]
        sx, sy = source_pixels(camera, world, frame.rotation)
        valid = valid_sky(sky, camera, sx, sy) > 0.95
        score = source_score(camera, sx, sy, float(ranks[i]))
        image = np.load(proxies.path(proxy_index[frame.frame.id].file), mmap_mode="r")
        try:
            x = (sx + 0.5) * image.shape[1] / camera.width - 0.5
            y = (sy + 0.5) * image.shape[0] / camera.height - 0.5
            color = np.asarray(sample_region(image, x, y) / 65535, dtype=np.float32)
            if photometry.model == "quadratic" and photometry.coefficients:
                xy = np.stack(
                    [2 * (sx + 0.5) / camera.width - 1, 2 * (sy + 0.5) / camera.height - 1], axis=-1
                ).astype(np.float32)
                floor = np.asarray(photometry.floors[i], np.float32) if photometry.floors else None
                color += evaluate_background(
                    np.asarray(photometry.coefficients[i], np.float32), xy, floor
                )
            elif photometry.model == "shared" and photometry.shared_coefficients:
                xy = np.stack(
                    [2 * (sx + 0.5) / camera.width - 1, 2 * (sy + 0.5) / camera.height - 1], axis=-1
                ).astype(np.float32)
                color += np.asarray(corrections.get(frame.frame.id, [0, 0, 0]), np.float32)
                color += evaluate_shared_background(
                    np.asarray(photometry.shared_coefficients, np.float32), xy
                )
            else:
                color += np.asarray(corrections.get(frame.frame.id, [0, 0, 0]), np.float32)
            if photometry.pedestal or photometry.output_scale != 1:
                color = (color + np.float32(photometry.pedestal)) * np.float32(
                    photometry.output_scale
                )
            color[~valid] = 0
        finally:
            close_mapping(image)
        return SeamSource(color, valid, score)

    pair_set: set[tuple[int, int]] = set()
    for left, right in ((original[:, :-1], original[:, 1:]), (original[:-1], original[1:])):
        good = (left >= 0) & (right >= 0) & (left != right)
        for a, b in np.unique(
            np.stack(
                [np.minimum(left[good], right[good]), np.maximum(left[good], right[good])], axis=1
            ),
            axis=0,
        ):
            pair_set.add((int(a), int(b)))
    pairs = sorted(pair_set)[:128]
    stats = PanoramaSeamStats(pairs=len(pairs), total_pairs=len(pair_set))
    if stats.pairs < stats.total_pairs:
        ctx.log.info("按有界预算优化部分接缝", pairs=stats.pairs, total=stats.total_pairs)
    for done, (a, b) in enumerate(pairs):
        ctx.check_cancelled()
        left, right = warp(a), warp(b)
        cut = optimize_pair_seam(left, right, current, (a, b), reference, check=ctx.check_cancelled)
        current = cut.labels
        stats.limited_pairs += int(cut.budget_limited)
        stats.changed_pairs += int(cut.changed > 0)
        stats.energy_before += cut.before
        stats.energy_after += cut.after
        del left, right
        ctx.progress(
            done + 1,
            len(pairs),
            "优化单源接缝",
            fraction=0.2 + 0.1 * (done + 1) / max(1, len(pairs)),
        )
    yy, xx = np.mgrid[:ph, :pw]
    cy = np.minimum(h - 1, ((yy + 0.5) * h / ph).astype(int))
    cx = np.minimum(w - 1, ((xx + 0.5) * w / pw).astype(int))
    desired = current[cy, cx]
    changed = desired != original[cy, cx]
    preferred = np.where(changed, desired, labels).astype(np.int32)
    preferred_score = scores.copy()
    # 放回较细计划后再次检查真实几何与质量，边缘回退原先来源。
    for i in np.unique(preferred[changed & (preferred >= 0)]):
        ctx.check_cancelled()
        selected = changed & (preferred == i)
        sx, sy = source_pixels(
            camera,
            extent.rays(xx[selected], yy[selected], pw, ph),
            geometry.frames[int(i)].rotation,
        )
        valid = valid_sky(sky, camera, sx, sy) > 0.95
        quality = source_score(camera, sx, sy, float(ranks[i]))
        valid &= quality >= scores[selected] - 0.06
        values = preferred[selected].copy()
        values[~valid] = labels[selected][~valid]
        preferred[selected] = values
        preferred_score[selected] = np.where(valid, quality, scores[selected])
    stats.changed_fraction = float(np.count_nonzero(preferred != labels)) / max(
        1, int((labels >= 0).sum())
    )
    ctx.metric("seam_pairs", stats.pairs)
    ctx.metric("seam_changed_pairs", stats.changed_pairs)
    ctx.metric("seam_limited_pairs", stats.limited_pairs)
    ctx.metric("seam_changed_fraction", stats.changed_fraction)
    ctx.metric("seam_energy_before", stats.energy_before)
    ctx.metric("seam_energy_after", stats.energy_after)
    return SeamPlan(preferred, preferred_score, stats)


def prioritize_plan(labels: I32, scores: F32, preferred: I32, preferred_score: F32) -> None:
    """按128行把首选来源插入第0槽，其余原候选顺序不变，避免重复来源。"""
    for y in range(0, preferred.shape[0], 128):
        ys = slice(y, y + 128)
        old = np.asarray(labels[:, ys, :]).copy()
        old_score = np.asarray(scores[:, ys, :]).copy()
        order = np.argsort(old == preferred[ys, :], axis=0, kind="stable")
        labels[1:, ys, :] = np.take_along_axis(old, order, axis=0)[:-1]
        scores[1:, ys, :] = np.take_along_axis(old_score, order, axis=0)[:-1]
        labels[0, ys, :] = preferred[ys, :]
        scores[0, ys, :] = preferred_score[ys, :]
