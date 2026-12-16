"""堆栈的局部择优选帧与覆盖元数据；不改变全序列的剔除 / 流星识别输入。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import ClassVar

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import Field

from tentaikansoku.core.stack.selection import GroundQuality, ground_quality
from tentaikansoku.pipeline.alignment import FrameAlignment
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer, register_artifact
from tentaikansoku.pipeline.frames import (
    FrameAnalysis,
    FrameInfo,
    ProxyFrames,
    capture_seconds,
)
from tentaikansoku.pipeline.operator import OpContext
from tentaikansoku.pipeline.segmentation import SkyMask


@register_artifact
class StackCoverage(ImageLayer):
    """覆盖计数图及真正参与堆栈的帧；计数门槛不能用全序列帧数计算。"""

    kind: ClassVar[str] = "stack_coverage"
    frames: list[str] = Field(default_factory=list)
    reference: str


@register_artifact
class ViewGroundLayer(Artifact):
    """按输出视角重采样的地景层（手动拼地景用）：``(H, W, 4)`` float32 ``.npy``。

    前三个通道是线性 RGB，不乘蒙版（相机画面以外、地景堆栈未保存的地景顶部以上为 0）；
    第 4 通道是合成时地景的权重 ``(1 − m) · 画面内``。因此「只输出天空」的结果加上
    ``RGB · A`` 就是贴回地景的结果。
    ``file`` 为 None 表示没有地景（原相机视角且蒙版全是天空）。
    """

    kind: ClassVar[str] = "view_ground_layer"
    file: str | None = None
    width: int = 0
    height: int = 0


def _distances(frames: Sequence[FrameInfo], reference: str) -> dict[str, float]:
    center = next((f for f in frames if f.id == reference), frames[len(frames) // 2])
    known = all(capture_seconds(f) is not None for f in frames)
    t0 = capture_seconds(center)
    return {
        f.id: (
            abs((capture_seconds(f) or 0.0) - (t0 or 0.0))
            if known
            else float(abs(f.index - center.index))
        )
        for f in frames
    }


def nearby_frames(frames: Sequence[FrameInfo], reference: str, limit: int) -> list[FrameInfo]:
    """限制择优候选为基准附近最近的 2N 帧；缺 EXIF 时整组退回序号距离。"""
    if limit <= 0 or len(frames) <= limit:
        return list(frames)
    distance = _distances(frames, reference)
    ranked = sorted(frames, key=lambda f: (distance[f.id], f.index, f.id))
    ids = {f.id for f in ranked[: 2 * limit]}
    return [f for f in frames if f.id in ids]


def _ranks(values: Sequence[float]) -> list[float]:
    """严格更小的值所占比例；并列分数相同，非有限数排在末尾。"""
    a = np.array([v if math.isfinite(v) else math.inf for v in values])
    ordered = np.sort(a)
    return [float(np.searchsorted(ordered, v, side="left")) / max(1, len(a)) for v in a]


def select_sky_frames(
    ctx: OpContext,
    frames: Sequence[FrameInfo],
    usable: list[FrameAlignment],
    analysis: FrameAnalysis,
    reference: str,
    limit: int,
) -> list[FrameAlignment]:
    """先就近，再按异常、综合质量 / 噪声 / 对齐误差择优；保留可用基准帧。"""
    if limit <= 0 or len(usable) <= limit:
        return usable
    allowed = {f.id for f in usable}
    pool = nearby_frames([f for f in frames if f.id in allowed], reference, limit)
    quality = {q.id: q for q in analysis.frames}
    aligned = {f.id: f for f in usable}
    score = _ranks([-quality[f.id].score if f.id in quality else math.inf for f in pool])
    noise = _ranks([quality[f.id].noise if f.id in quality else math.inf for f in pool])
    rms = _ranks(
        [f.rms_px if f.rms_px is not None else math.inf for f in [aligned[p.id] for p in pool]]
    )
    distance = _distances(pool, reference)
    ranked = sorted(
        range(len(pool)),
        key=lambda i: (
            len(quality[pool[i].id].flags) if pool[i].id in quality else 100,
            score[i] + 0.5 * noise[i] + 0.5 * rms[i],
            distance[pool[i].id],
            pool[i].index,
        ),
    )
    selected = [pool[i].id for i in ranked[:limit]]
    if reference in allowed and reference not in selected:
        selected[-1] = reference
    ids = set(selected)
    ctx.log.info("择优选择天空帧", available=len(usable), candidates=len(pool), selected=len(ids))
    return [f for f in usable if f.id in ids]


def select_ground_frames(
    ctx: OpContext,
    frames: list[FrameInfo],
    proxies: ProxyFrames,
    mask: SkyMask,
    reference: str,
    limit: int,
) -> list[FrameInfo]:
    """仅在有可靠地景区域时评分；纹理不足 / 缺代理图时优先最近帧。"""
    if limit <= 0 or len(frames) <= limit:
        return frames
    pool = nearby_frames(frames, reference, limit)
    distance = _distances(frames, reference)
    by_id = {p.id: p for p in proxies.frames}
    ref = by_id.get(reference)
    if ref is None:
        ids = {f.id for f in sorted(pool, key=lambda f: (distance[f.id], f.index))[:limit]}
        return [f for f in pool if f.id in ids]
    size = (
        max(1, round(ref.width * min(1.0, 768 / max(ref.width, ref.height)))),
        max(1, round(ref.height * min(1.0, 768 / max(ref.width, ref.height)))),
    )

    def load(fid: str) -> npt.NDArray[np.float32]:
        raw = np.load(proxies.path(by_id[fid].file), mmap_mode="r")
        return np.asarray(
            np.asarray(cv2.resize(raw, size, interpolation=cv2.INTER_AREA), dtype=np.float32)
            / np.float32(65535.0),
            dtype=np.float32,
        )

    ref_image = load(reference)
    small_mask = np.asarray(
        cv2.resize(mask.load(), size, interpolation=cv2.INTER_LINEAR), dtype=np.float32
    )
    metrics: list[GroundQuality | None] = []
    for i, f in enumerate(pool):
        ctx.check_cancelled()
        quality = ground_quality(load(f.id), small_mask, ref_image) if f.id in by_id else None
        metrics.append(quality)
        if quality is not None:
            ctx.metric("ground_selection_sharpness", quality.sharpness, frame_id=f.id)
        ctx.progress(i + 1, len(pool), "评价地景候选", fraction=0.01 * (i + 1) / len(pool))
    sharp = _ranks([-q.sharpness if q else math.inf for q in metrics])
    noise = _ranks([q.noise if q else math.inf for q in metrics])
    level0 = float(np.median([q.level for q in metrics if q])) if any(metrics) else 1.0
    light = _ranks([abs(math.log(q.level / level0)) if q else math.inf for q in metrics])

    def unreliable(q: GroundQuality | None) -> int:
        return int(q is None or q.correlation < 0.3 or q.shift_px > size[0] * 0.05)

    ranked = sorted(
        range(len(pool)),
        key=lambda i: (
            unreliable(metrics[i]),
            2 * sharp[i] + noise[i] + light[i],
            distance[pool[i].id],
            pool[i].index,
        ),
    )
    ids = {pool[i].id for i in ranked[:limit]}
    ctx.log.info("择优选择地景帧", available=len(frames), candidates=len(pool), selected=len(ids))
    return [f for f in frames if f.id in ids]
