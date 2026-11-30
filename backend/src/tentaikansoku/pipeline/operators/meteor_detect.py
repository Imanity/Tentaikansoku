"""meteor_detect：流星识别（algorithms.md §7）。

在代理分辨率上检测：每帧代理图按对齐变换重采样到基准帧（源位置在地景上的样本记为无效），
减去前后各 k 帧的逐像素中值得到残差，找线状候选，再跨帧关联、按规则分类。候选几何换算到
全分辨率基准帧坐标；全部候选都从天空堆栈中剔除，被接受的流星由 meteor_paste 贴回。
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
from pydantic import BaseModel, Field

from tentaikansoku.core.align.transform import ScaledTransform
from tentaikansoku.core.meteors import (
    Classification,
    DetectParams,
    Streak,
    associate,
    classify,
    find_streaks,
    star_mask,
    temporal_background,
)
from tentaikansoku.core.stack.warp import warp_strips
from tentaikansoku.pipeline.alignment import CameraSpec, TransformSet, TransformSpec
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import FrameIndex, ProxyFrames
from tentaikansoku.pipeline.meteors import MeteorCandidate, MeteorCandidates, candidate_id
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.segmentation import SkyMask

_PRE_BLUR = 1.0
# 源图中离地景多远（代理像素）以内的样本不用：预模糊把地面灯光、树梢渗进天空边缘，
# 而地景在基准帧坐标中随天空变换移动，这些渗出的亮斑会成为线状残差
_GROUND_MARGIN = 5
_CROP_PAD = 24  # 裁剪图在线段外留出的边距（代理像素）
_CROP_MIN = 96
_CROP_MAX_EDGE = 320
_KIND_COLORS = {  # 预览图中的颜色（RGB）
    "meteor": (80, 230, 120),
    "plane": (255, 90, 90),
    "satellite": (90, 170, 255),
    "other": (170, 170, 170),
}


class MeteorParams(BaseModel):
    sensitivity: float = Field(
        4.0,
        ge=2.5,
        le=8.0,
        title="检测阈值（σ）",
        description="残差（平滑后）超过噪声的多少倍才算线状目标。越小越灵敏，能找到更暗的流星，"
        "但误检也更多。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "slider", "step": 0.25}},
    )
    window: int = Field(
        3,
        ge=1,
        le=8,
        title="背景帧数（前后各）",
        description="用前后各几帧的逐像素中值作背景。帧越多背景越干净，但云快速变化时残差更大。",
    )
    min_length: float = Field(
        0.006,
        ge=0.002,
        le=0.05,
        title="最短长度",
        description="线状目标的最短长度（占画面宽度的比例）。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 0.001}},
    )
    accept_confidence: float = Field(
        0.7,
        ge=0.0,
        le=1.0,
        title="自动接受的置信度",
        description="分类为流星且置信度不低于此值的候选，在没有人工审核时默认贴回；"
        "低于此值的流星候选需要审核。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "slider", "step": 0.05}},
    )


def warp_luminance(
    item: tuple[int, str, TransformSpec],
    *,
    out_dir: str,
    camera: CameraSpec | None,
    width: int,
    height: int,
    scale: float,
    mask_path: str | None,
) -> None:
    """计算进程中执行：一帧代理图重采样到基准帧（代理分辨率），存亮度（float16，NaN = 无数据）。"""
    index, proxy, spec = item
    # 轻微模糊：代理图上的星点只有一两个像素宽，重采样的亚像素相位会让峰值起伏很大，
    # 逐帧不同就成了残差；模糊后各帧的星点形状一致，长的线状目标几乎不受影响
    rgb = np.asarray(cv2.GaussianBlur(np.load(proxy), (0, 0), _PRE_BLUR), dtype=np.uint16)
    mask = None
    if mask_path is not None:
        mask = np.load(mask_path).astype(np.float32) / np.float32(255.0)
        r = max(1, round(_GROUND_MARGIN * mask.shape[1] / rgb.shape[1]))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        mask = np.asarray(cv2.erode(mask, kernel), dtype=np.float32)
    transform = ScaledTransform(spec.to_core(camera), scale)
    lum = np.full((height, width), np.nan, dtype=np.float32)
    for y0, y1, block in warp_strips(
        rgb, transform, width, height, strip=height, interpolation="linear", source_mask=mask
    ):
        part = block.mean(axis=2, dtype=np.float32) / np.float32(65535.0)
        part[block.min(axis=2) == 0] = np.nan
        lum[y0:y1] = part
    np.save(Path(out_dir) / f"{index}.npy", lum.astype(np.float16))


def detect_frame(
    index: int,
    *,
    files: list[str],
    sky_path: str,
    window: int,
    params: DetectParams,
) -> list[Streak]:
    """计算进程中执行：第 ``index`` 帧的残差与线状候选（坐标为基准帧代理像素）。"""
    lo, hi = max(0, index - window), min(len(files), index + window + 1)
    frames = [np.load(files[j]).astype(np.float32) for j in range(lo, hi)]
    background = temporal_background(frames, index - lo)
    residual = np.asarray(frames[index - lo] - background, dtype=np.float32)
    return find_streaks(
        residual, index, sky=np.load(sky_path), exclude=star_mask(background), params=params
    )


class MeteorDetectOperator(Operator[MeteorParams]):
    id: ClassVar[str] = "meteor_detect"
    version: ClassVar[int] = 1
    title: ClassVar[str] = "流星识别"
    description: ClassVar[str] = (
        "在对齐后的帧上找出流星、飞机、卫星等线状瞬态目标并分类。全部候选都不进入天空堆栈；"
        "被接受的流星在合成后贴回。飞机、卫星在相邻帧沿同一直线出现，可据此与流星区分。"
    )
    params_model = MeteorParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "frames": FrameIndex,
        "proxies": ProxyFrames,
        "transforms": TransformSet,
        "mask": SkyMask,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"candidates": MeteorCandidates}
    reviewable: ClassVar[bool] = True

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: MeteorParams
    ) -> Mapping[str, Artifact]:
        index = get_input(inputs, "frames", FrameIndex)
        proxies = get_input(inputs, "proxies", ProxyFrames)
        transforms = get_input(inputs, "transforms", TransformSet)
        mask = get_input(inputs, "mask", SkyMask)
        by_id = {p.id: p for p in proxies.frames}
        order = {f.id: i for i, f in enumerate(index.frames)}
        usable = sorted(
            (f for f in transforms.usable() if f.transform is not None and f.id in by_id),
            key=lambda f: order.get(f.id, 0),
        )
        empty = MeteorCandidates(width=transforms.width, height=transforms.height)
        if len(usable) < 3:
            ctx.log.info("可用帧少于 3，跳过流星识别", frames=len(usable))
            return {"candidates": empty}
        ref = by_id.get(transforms.reference) or by_id[usable[0].id]
        pw, ph, scale = ref.width, ref.height, ref.scale
        sky = mask.load()
        if sky.shape != (ph, pw):
            sky = np.asarray(cv2.resize(sky, (pw, ph), interpolation=cv2.INTER_LINEAR))
        sky_path = ctx.workdir / "_sky.npy"
        # 地平线附近留出余量：地景剪影随对齐移动，边缘会留下残差
        inner = cv2.erode((sky >= 0.5).astype(np.uint8), np.ones((9, 9), np.uint8))
        np.save(sky_path, inner.astype(bool))
        mask_path = str(mask.path(mask.file)) if mask.has_ground else None
        warped = ctx.workdir / "_warped"
        warped.mkdir(exist_ok=True)
        detect = DetectParams(
            k_sigma=params.sensitivity,
            min_length=max(10.0, params.min_length * pw),
            max_width=max(6.0, 0.004 * pw),
        )
        ctx.log.info("开始流星识别", frames=len(usable), proxy=f"{pw}x{ph}", window=params.window)
        try:
            ctx.map(
                warp_luminance,
                [
                    (i, str(proxies.path(by_id[f.id].file)), f.transform)
                    for i, f in enumerate(usable)
                ],
                label="重采样到基准帧",
                out_dir=str(warped),
                camera=transforms.camera,
                width=pw,
                height=ph,
                scale=scale,
                mask_path=mask_path,
            )
            files = [str(warped / f"{i}.npy") for i in range(len(usable))]
            per_frame = ctx.map(
                detect_frame,
                list(range(len(usable))),
                label="检测线状目标",
                files=files,
                sky_path=str(sky_path),
                window=params.window,
                params=detect,
            )
        finally:
            shutil.rmtree(warped, ignore_errors=True)
            sky_path.unlink(missing_ok=True)

        streaks = [s for frame_streaks in per_frame for s in frame_streaks]
        classes = classify(
            streaks, associate(streaks, tolerance=max(4.0, 0.002 * pw)), image_width=pw
        )
        candidates = [
            self._candidate(
                ctx, s, c, usable[s.frame].id, order, scale, params, proxies, transforms
            )
            for s, c in zip(streaks, classes, strict=True)
        ]
        self._publish(ctx, candidates, len(usable), ref.view, proxies, scale, params)
        return {
            "candidates": MeteorCandidates(
                width=transforms.width,
                height=transforms.height,
                frames_checked=len(usable),
                candidates=candidates,
            )
        }

    def _candidate(
        self,
        ctx: OpContext,
        s: Streak,
        c: Classification,
        frame_id: str,
        order: Mapping[str, int],
        scale: float,
        params: MeteorParams,
        proxies: ProxyFrames,
        transforms: TransformSet,
    ) -> MeteorCandidate:
        def full(v: float) -> float:
            return (v + 0.5) / scale - 0.5

        x0, y0, x1, y1 = full(s.x0), full(s.y0), full(s.x1), full(s.y1)
        cid = candidate_id(frame_id, x0, y0, x1, y1)
        crop = self._crop(ctx, cid, frame_id, (x0, y0, x1, y1), scale, proxies, transforms)
        return MeteorCandidate(
            id=cid,
            frame_id=frame_id,
            frame_index=order.get(frame_id, s.frame),  # 在帧列表中的序号（含被剔除的帧）
            kind=c.kind,
            confidence=c.confidence,
            track=c.track,
            accept_default=c.kind == "meteor" and c.confidence >= params.accept_confidence,
            x0=round(x0, 2),
            y0=round(y0, 2),
            x1=round(x1, 2),
            y1=round(y1, 2),
            width=round(s.width / scale, 2),
            snr=round(s.snr, 2),
            peak_snr=round(s.peak_snr, 2),
            reasons=[r for r in c.reasons if r],
            crop=crop,
        )

    def _crop(
        self,
        ctx: OpContext,
        cid: str,
        frame_id: str,
        segment: tuple[float, float, float, float],
        scale: float,
        proxies: ProxyFrames,
        transforms: TransformSet,
    ) -> str | None:
        """审核用裁剪图：在该帧自己的显示图上（未对齐的原始构图）截取线段附近。"""
        frame = next((p for p in proxies.frames if p.id == frame_id), None)
        aligned = next((f for f in transforms.frames if f.id == frame_id), None)
        if frame is None or aligned is None or aligned.transform is None:
            return None
        view = cv2.imdecode(np.fromfile(proxies.path(frame.view), np.uint8), cv2.IMREAD_COLOR)
        if view is None:
            return None
        t = aligned.transform.to_core(transforms.camera)
        fx, fy = t.from_reference(np.array(segment[0::2]), np.array(segment[1::2]))
        px, py = (np.asarray(fx) + 0.5) * scale - 0.5, (np.asarray(fy) + 0.5) * scale - 0.5
        h, w = view.shape[:2]
        cx, cy = float(px.mean()), float(py.mean())
        half_w = max(_CROP_MIN, float(px.max() - px.min()) + 2 * _CROP_PAD) / 2
        half_h = max(_CROP_MIN, float(py.max() - py.min()) + 2 * _CROP_PAD) / 2
        xa, xb = int(max(0, cx - half_w)), int(min(w, cx + half_w))
        ya, yb = int(max(0, cy - half_h)), int(min(h, cy + half_h))
        if xb - xa < 8 or yb - ya < 8:
            return None
        crop = view[ya:yb, xa:xb]
        factor = _CROP_MAX_EDGE / max(crop.shape[:2])
        if factor < 1:
            crop = cv2.resize(crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        elif factor > 2:
            crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        (ctx.workdir / "crops").mkdir(exist_ok=True)
        name = f"crops/{cid}.jpg"
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            return None
        buf.tofile(ctx.workdir / name)
        return name

    def _publish(
        self,
        ctx: OpContext,
        candidates: list[MeteorCandidate],
        frames: int,
        ref_view: str,
        proxies: ProxyFrames,
        scale: float,
        params: MeteorParams,
    ) -> None:
        counts = {k: sum(c.kind == k for c in candidates) for k in _KIND_COLORS}
        for kind, n in counts.items():
            ctx.metric(f"{kind}_count", n)
        accepted = sum(c.accept_default for c in candidates)
        ctx.metric("candidate_count", len(candidates))
        ctx.metric("meteor_accepted_default", accepted)
        view = cv2.imdecode(np.fromfile(proxies.path(ref_view), np.uint8), cv2.IMREAD_COLOR)
        if view is not None:
            rgb = np.asarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), dtype=np.uint8)
            for c in candidates:
                p0 = (round((c.x0 + 0.5) * scale - 0.5), round((c.y0 + 0.5) * scale - 0.5))
                p1 = (round((c.x1 + 0.5) * scale - 0.5), round((c.y1 + 0.5) * scale - 0.5))
                cv2.line(rgb, p0, p1, _KIND_COLORS[c.kind], 2, cv2.LINE_AA)
            ctx.preview("meteors", rgb)
        uncertain = [c for c in candidates if c.kind == "meteor" and not c.accept_default]
        if uncertain:
            ctx.request_review(
                f"有 {len(uncertain)} 个流星候选置信度不高（低于 {params.accept_confidence:.2f}），"
                "默认不贴回。请在「流星」视图中逐个确认（A 接受 / R 否决）。"
            )
        ctx.log.info(
            "流星识别完成",
            frames=frames,
            candidates=len(candidates),
            meteors=counts["meteor"],
            planes=counts["plane"],
            satellites=counts["satellite"],
            accepted_default=accepted,
        )
