"""meteor_detect：流星识别（algorithms.md §7）。

在代理分辨率上、**每帧自己的坐标中**检测：前后各 k 帧按相对变换重采样到本帧（源位置在地景上的
样本记为无效），减去逐像素中值得到残差，找线状候选，再跨帧关联、按规则分类。候选同时记录帧坐标
与换算到基准帧的坐标；全部候选都从天空堆栈中剔除，被接受的流星由 meteor_paste 贴回。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.acceleration import ComputeDevice, resolve_device
from tentaikansoku.core.align.transform import ScaledTransform, Transform, relative_transform
from tentaikansoku.core.errors import AccelerationUnavailableError
from tentaikansoku.core.gpu import temporal_background_cuda
from tentaikansoku.core.metal import temporal_background_metal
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
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.alignment import (
    CameraSpec,
    FrameAlignment,
    TransformSet,
    TransformSpec,
)
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import FrameIndex, ProxyFrames
from tentaikansoku.pipeline.meteors import (
    MeteorCandidate,
    MeteorCandidates,
    MeteorFeatures,
    candidate_id,
)
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.segmentation import SkyMask

Float32Array = npt.NDArray[np.float32]
_PRE_BLUR = 1.0
# 源图中离地景多远（代理像素）以内的样本不用：预模糊把地面灯光、树梢渗进天空边缘，
# 而地景在基准帧坐标中随天空变换移动，这些渗出的亮斑会成为线状残差
_GROUND_MARGIN = 5
_DRIFT_PAIRS = 50  # 估计相邻帧位移时最多取这么多对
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
    background_device: ComputeDevice = Field(
        "auto",
        title="背景计算设备",
        description="自动：Apple Silicon 用 Metal，其他平台沿用 CUDA。"
        "也可显式选择 CPU、CUDA 或 Metal；需安装对应可选依赖，不可用时回退 CPU。"
        "只加速时间背景中值，其余识别仍在 CPU 上。",
        json_schema_extra={
            "x-ui": {
                "widget": "select",
                "labels": {
                    "auto": "自动（优先 GPU）",
                    "cuda": "GPU（CUDA）",
                    "metal": "Apple GPU（Metal）",
                    "cpu": "CPU",
                },
            }
        },
    )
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


def _source_mask(mask_path: str | None, proxy_width: int) -> Float32Array | None:
    """地景蒙版向天空一侧腐蚀：源位置离地景太近的样本不用（见 ``_GROUND_MARGIN``）。"""
    if mask_path is None:
        return None
    mask = np.load(mask_path).astype(np.float32) / np.float32(255.0)
    r = max(1, round(_GROUND_MARGIN * mask.shape[1] / proxy_width))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return np.asarray(cv2.erode(mask, kernel), dtype=np.float32)


def warp_luminance(
    proxy: str,
    transform: Transform,
    *,
    width: int,
    height: int,
    scale: float,
    mask: Float32Array | None,
) -> Float32Array:
    """一帧代理图按 ``transform`` 重采样（代理分辨率）后的亮度，float32，NaN = 无数据。"""
    # 轻微模糊：代理图上的星点只有一两个像素宽，重采样的亚像素相位会让峰值起伏很大，
    # 逐帧不同就成了残差；模糊后各帧的星点形状一致，长的线状目标几乎不受影响
    rgb = np.asarray(cv2.GaussianBlur(np.load(proxy), (0, 0), _PRE_BLUR), dtype=np.uint16)
    lum = np.full((height, width), np.nan, dtype=np.float32)
    for y0, y1, block in warp_strips(
        rgb,
        ScaledTransform(transform, scale),
        width,
        height,
        strip=height,
        interpolation="linear",
        source_mask=mask,
    ):
        part = block.mean(axis=2, dtype=np.float32) / np.float32(65535.0)
        part[block.min(axis=2) == 0] = np.nan
        lum[y0:y1] = part
    return lum


def detect_frame(
    index: int,
    *,
    sources: list[tuple[str, TransformSpec]],
    camera: CameraSpec | None,
    width: int,
    height: int,
    scale: float,
    mask_path: str | None,
    sky_path: str,
    window: int,
    params: DetectParams,
    background_device: ComputeDevice = "cuda",
    parallelism: int = 1,
    memory_budget: int = 512 << 20,
) -> list[Streak]:
    """计算进程中执行：在第 ``index`` 帧**自己的坐标**中找线状目标（坐标为该帧代理像素）。

    前后各 ``window`` 帧按相对变换重采样到本帧，逐像素中值作背景。整夜序列中离基准帧很远的帧
    大半天区落在基准帧画面以外，在本帧坐标中检测才不会丢流星。
    """
    lo, hi = max(0, index - window), min(len(sources), index + window + 1)
    mask = _source_mask(mask_path, width)
    target = sources[index][1].to_core(camera)
    frames = []
    for j in range(lo, hi):
        workers.check_cancelled()
        frames.append(
            warp_luminance(
                sources[j][0],
                relative_transform(target, sources[j][1].to_core(camera)),
                width=width,
                height=height,
                scale=scale,
                mask=mask,
            )
        )
    background = None
    background_device = resolve_device(background_device)
    if background_device == "metal":
        try:
            background = temporal_background_metal(frames, index - lo, memory_budget=memory_budget)
            workers.log_once("metal_background", "info", "Metal 时间背景已启用")
        except AccelerationUnavailableError as exc:
            workers.log_once(
                "metal_fallback", "warning", "Metal 背景计算不可用，回退 CPU", reason=str(exc)
            )
    if background_device == "cuda":
        try:
            background = temporal_background_cuda(frames, index - lo, parallelism=parallelism)
        except AccelerationUnavailableError as exc:
            workers.log_once(
                "cuda_fallback", "warning", "CUDA 背景计算不可用，回退 CPU", reason=str(exc)
            )
    if background is None:
        background = temporal_background(frames, index - lo)
    workers.check_cancelled()
    residual = np.asarray(frames[index - lo] - background, dtype=np.float32)
    return find_streaks(
        residual,
        index,
        sky=np.load(sky_path),
        exclude=star_mask(background),
        params=params,
        check_cancelled=workers.check_cancelled,
    )


def frame_drift(
    specs: list[TransformSpec], camera: CameraSpec | None, width: int, height: int
) -> float:
    """相邻帧之间星空的典型位移（全分辨率像素）：在帧坐标中关联跨帧轨迹时放宽的容差。"""
    if len(specs) < 2:
        return 0.0
    gx, gy = np.meshgrid(np.linspace(0, width - 1, 3), np.linspace(0, height - 1, 3))
    steps = min(_DRIFT_PAIRS, len(specs) - 1)
    picks = sorted({round(k * (len(specs) - 2) / max(1, steps - 1)) for k in range(steps)})
    shifts = []
    for k in picks:
        rel = relative_transform(specs[k].to_core(camera), specs[k + 1].to_core(camera))
        x, y = rel.to_reference(gx.ravel(), gy.ravel())
        d = np.hypot(np.asarray(x) - gx.ravel(), np.asarray(y) - gy.ravel())
        if np.isfinite(d).any():
            shifts.append(float(np.nanmax(d)))
    return float(np.median(shifts)) if shifts else 0.0


class MeteorDetectOperator(Operator[MeteorParams]):
    id: ClassVar[str] = "meteor_detect"
    version: ClassVar[int] = 6  # 自动平台设备选择与可选 Metal 时间中值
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
        detect = DetectParams(
            k_sigma=params.sensitivity,
            min_length=max(10.0, params.min_length * pw),
            max_width=max(6.0, 0.004 * pw),
        )
        specs = [f.transform for f in usable if f.transform is not None]
        drift = frame_drift(specs, transforms.camera, transforms.width, transforms.height) * scale
        ctx.log.info(
            "开始流星识别",
            frames=len(usable),
            proxy=f"{pw}x{ph}",
            window=params.window,
            drift_px=round(drift, 2),
            background_device=params.background_device,
        )
        try:
            # 时间中值还会复制邻域数组；同时在途的检测任务也受内存预算约束。
            frame_bytes = pw * ph * ((2 * params.window + 1) * 12 + 80)
            per_frame = ctx.map(
                detect_frame,
                list(range(len(usable))),
                label="检测线状目标",
                progress_range=(0.0, 0.85),
                max_parallel=max(1, ctx.memory_budget // frame_bytes),
                sources=[(str(proxies.path(by_id[f.id].file)), f.transform) for f in usable],
                camera=transforms.camera,
                width=pw,
                height=ph,
                scale=scale,
                mask_path=mask_path,
                sky_path=str(sky_path),
                window=params.window,
                params=detect,
                background_device=params.background_device,
                parallelism=ctx.parallelism,
                memory_budget=max(1, ctx.memory_budget // ctx.parallelism),
            )
        finally:
            sky_path.unlink(missing_ok=True)
            if params.background_device != "cpu":
                ctx.release_workers()

        streaks = [s for frame_streaks in per_frame for s in frame_streaks]
        # 各线段在自己帧的坐标中；相邻帧之间星空只移动 drift 像素，关联时放宽相应的容差
        tolerance = max(4.0, 0.002 * pw) + 2.0 * drift
        # 只保存数值特征，不保存原图、本机路径或审核标签，后续可单独复测关联与分类。
        (ctx.workdir / "streaks.json").write_text(
            MeteorFeatures(
                proxy_width=pw, proxy_height=ph, association_tolerance=tolerance, streaks=streaks
            ).model_dump_json(),
            encoding="utf-8",
        )
        ctx.progress(0, 1, "关联跨帧轨迹", fraction=0.85)
        tracks = associate(streaks, tolerance=tolerance, check_cancelled=ctx.check_cancelled)
        ctx.metric("tracks_found", len({track for track in tracks if track is not None}))
        ctx.metric("tracked_candidates", sum(track is not None for track in tracks))
        ctx.progress(0, 1, "分类流星候选", fraction=0.88)
        classes = classify(streaks, tracks, image_width=pw, check_cancelled=ctx.check_cancelled)
        candidates: list[MeteorCandidate] = []
        current_frame: int | None = None
        view: npt.NDArray[np.uint8] | None = None
        ctx.progress(0, len(streaks), "生成审核图", fraction=0.90)
        for i, (s, c) in enumerate(zip(streaks, classes, strict=True)):
            ctx.check_cancelled()
            aligned = usable[s.frame]
            if s.frame != current_frame:
                current_frame = s.frame
                frame = by_id[aligned.id]
                decoded = cv2.imdecode(
                    np.fromfile(proxies.path(frame.view), np.uint8), cv2.IMREAD_COLOR
                )
                view = None if decoded is None else np.asarray(decoded, dtype=np.uint8)
            candidates.append(
                self._candidate(ctx, s, c, aligned, order, scale, params, view, transforms)
            )
            ctx.progress(
                i + 1, len(streaks), "生成审核图", fraction=0.90 + 0.08 * (i + 1) / len(streaks)
            )
        del view
        ctx.check_cancelled()
        ctx.progress(0, 1, "生成流星预览", fraction=0.98)
        self._publish(ctx, candidates, len(usable), ref.view, proxies, scale, params)
        ctx.check_cancelled()
        ctx.progress(0, 1, "保存识别结果", fraction=0.99)
        return {
            "candidates": MeteorCandidates(
                width=transforms.width,
                height=transforms.height,
                frames_checked=len(usable),
                candidates=candidates,
                features_file="streaks.json",
            )
        }

    def _candidate(
        self,
        ctx: OpContext,
        s: Streak,
        c: Classification,
        aligned: FrameAlignment,
        order: Mapping[str, int],
        scale: float,
        params: MeteorParams,
        view: npt.NDArray[np.uint8] | None,
        transforms: TransformSet,
    ) -> MeteorCandidate:
        def full(v: float) -> float:
            return (v + 0.5) / scale - 0.5

        frame_id = aligned.id
        fx0, fy0, fx1, fy1 = full(s.x0), full(s.y0), full(s.x1), full(s.y1)
        cid = candidate_id(frame_id, fx0, fy0, fx1, fy1)
        crop = self._crop(ctx, cid, (fx0, fy0, fx1, fy1), scale, view)
        ref = self._to_reference(aligned, (fx0, fy0, fx1, fy1), transforms)
        in_view = ref is not None and _in_view(ref, transforms.width, transforms.height)
        return MeteorCandidate(
            id=cid,
            frame_id=frame_id,
            frame_index=order.get(frame_id, s.frame),  # 在帧列表中的序号（含被剔除的帧）
            kind=c.kind,
            confidence=c.confidence,
            track=c.track,
            accept_default=c.kind == "meteor" and c.confidence >= params.accept_confidence,
            fx0=round(fx0, 2),
            fy0=round(fy0, 2),
            fx1=round(fx1, 2),
            fy1=round(fy1, 2),
            x0=None if ref is None else round(ref[0], 2),
            y0=None if ref is None else round(ref[1], 2),
            x1=None if ref is None else round(ref[2], 2),
            y1=None if ref is None else round(ref[3], 2),
            in_view=in_view,
            width=round(s.width / scale, 2),
            snr=round(s.snr, 2),
            peak_snr=round(s.peak_snr, 2),
            reasons=[r for r in c.reasons if r],
            crop=crop,
        )

    @staticmethod
    def _to_reference(
        aligned: FrameAlignment,
        segment: tuple[float, float, float, float],
        transforms: TransformSet,
    ) -> tuple[float, float, float, float] | None:
        """帧坐标的线段换算到基准帧；离基准帧太远（方向在基准相机背后等）时返回 ``None``。"""
        if aligned.transform is None:
            return None
        t = aligned.transform.to_core(transforms.camera)
        x, y = t.to_reference(np.array(segment[0::2]), np.array(segment[1::2]))
        xs, ys = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
            return None
        return (float(xs[0]), float(ys[0]), float(xs[1]), float(ys[1]))

    def _crop(
        self,
        ctx: OpContext,
        cid: str,
        segment: tuple[float, float, float, float],
        scale: float,
        view: npt.NDArray[np.uint8] | None,
    ) -> str | None:
        """审核用裁剪图：在该帧自己的显示图上（未对齐的原始构图）截取线段附近。"""
        if view is None:
            return None
        px = (np.array(segment[0::2]) + 0.5) * scale - 0.5
        py = (np.array(segment[1::2]) + 0.5) * scale - 0.5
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
            crop = np.asarray(
                cv2.resize(crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA),
                dtype=np.uint8,
            )
        elif factor > 2:
            crop = np.asarray(
                cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), dtype=np.uint8
            )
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
        outside = sum(c.kind == "meteor" and not c.in_view for c in candidates)
        ctx.metric("candidate_count", len(candidates))
        ctx.metric("meteors_outside_view", outside)
        ctx.metric("meteor_accepted_default", accepted)
        view = cv2.imdecode(np.fromfile(proxies.path(ref_view), np.uint8), cv2.IMREAD_COLOR)
        if view is not None:
            rgb = np.asarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), dtype=np.uint8)
            for c in candidates:
                seg = c.reference_segment
                if seg is None or not c.in_view:
                    continue
                p0 = (round((seg[0] + 0.5) * scale - 0.5), round((seg[1] + 0.5) * scale - 0.5))
                p1 = (round((seg[2] + 0.5) * scale - 0.5), round((seg[3] + 0.5) * scale - 0.5))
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
            meteors_outside_view=outside,
        )


def _in_view(seg: tuple[float, float, float, float], width: int, height: int) -> bool:
    """线段（端点或中点）是否落在基准帧画面内。"""
    x0, y0, x1, y1 = seg
    points = ((x0, y0), (x1, y1), ((x0 + x1) / 2, (y0 + y1) / 2))
    return any(0 <= x < width and 0 <= y < height for x, y in points)
