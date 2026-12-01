"""align：星点对齐——每帧到基准帧的变换（algorithms.md §6，ADR-0007）。

流程：
1. 每帧星表与基准帧星表做三角形初配 + RANSAC（并行）；
2. 拟合模型：``rotation3d`` 为全序列联合优化（共享焦距 / 径向畸变 + 每帧旋转），
   ``homography`` 为逐帧单应；
3. 用拟合结果在全部星点中重新关联（更紧的半径），并剔除**静止源**（地景亮斑：位置不随
   天球转动），再拟合一次；
4. 匹配星数过少或 RMS 过大的帧标记为失败，不参与堆栈。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field
from scipy.spatial import cKDTree

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.align.match import match_stars
from tentaikansoku.core.align.models import (
    PointPairs,
    fit_homography,
    fit_rotation,
    refine_rotation_sequence,
    residuals,
)
from tentaikansoku.core.align.transform import (
    HomographyTransform,
    RotationTransform,
    transform_matrix,
)
from tentaikansoku.core.segment import sample_mask
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.alignment import (
    CameraSpec,
    FrameAlignment,
    FrameSelectionInput,
    TransformSet,
    TransformSpec,
)
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.calibration import MasterFrames
from tentaikansoku.pipeline.frames import FrameAnalysis, FrameIndex, FrameInfo
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input, get_optional_input
from tentaikansoku.pipeline.segmentation import SkyMask

Float64Array = npt.NDArray[np.float64]
FitTransform = HomographyTransform | RotationTransform
ModelChoice = Literal["auto", "rotation3d", "homography"]

_REASSOCIATE_PX = 1.5
_SKY_STAR_MIN = 0.95  # 星点所在处蒙版值至少为此（避开地景与过渡带）
_STATIC_PX = 0.7  # 与基准帧位置几乎重合
_STATIC_MIN_MOTION_PX = 2.0  # 而该处天球应已移动超过此值 → 静止源（地景）
_PREVIEW_WIDTH = 1600
_REVIEW_FAILED_FRACTION = 0.25  # 失败帧超过此比例时请求审核
_RESIDUAL_GAIN = 100.0


class AlignParams(BaseModel):
    model: ModelChoice = Field(
        "auto",
        title="变换模型",
        description="auto：有 EXIF 焦距时用 rotation3d（固定机位的天球旋转，"
        "联合估计焦距与镜头畸变，广角四角也准确），否则用 homography（逐帧单应）。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "select"}},
    )
    max_rms_px: float = Field(
        1.0,
        ge=0.1,
        le=10.0,
        title="RMS 上限（像素）",
        description="匹配星的重投影误差 RMS 超过此值的帧视为对齐失败，不参与堆栈。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 0.1}},
    )
    min_matches: int = Field(
        20, ge=6, le=1000, title="最少匹配星数", description="少于此数的帧视为对齐失败。"
    )
    max_stars: int = Field(
        800,
        ge=50,
        le=5000,
        title="参与匹配的星数",
        description="每帧取最亮的若干颗星参与匹配与拟合。",
    )
    fit_distortion: bool = Field(
        True,
        title="估计镜头畸变",
        description="rotation3d 时联合估计径向畸变 k1、k2（广角镜头建议开启）。",
    )


@dataclass(frozen=True)
class SkyFilter:
    """只保留蒙版内（天空深处）的星。蒙版为代理分辨率，坐标按全分辨率换算。"""

    mask_path: str
    width: int
    height: int


def _load_xy(path: str, limit: int, sky: SkyFilter | None = None) -> Float64Array:
    stars = np.load(path)
    xy = np.stack([stars["x"], stars["y"]], axis=1).astype(np.float64)
    if sky is not None:
        mask = np.load(sky.mask_path).astype(np.float32) / 255.0
        inside = sample_mask(mask, xy[:, 0], xy[:, 1], sky.width, sky.height) >= _SKY_STAR_MIN
        xy = xy[inside]
    return xy[:limit]


def _match_frame(
    item: tuple[str, str], *, ref_stars: str, max_stars: int, sky: SkyFilter | None
) -> tuple[str, Float64Array | None, Float64Array | None]:
    """计算进程中执行：一帧与基准帧的星点匹配，返回 ``(帧 ID, 帧坐标, 基准坐标)``。"""
    frame_id, path = item
    src = _load_xy(path, max_stars, sky)
    dst = _load_xy(ref_stars, max_stars, sky)
    result = match_stars(src, dst)
    if result is None:
        workers.log("warning", "星点匹配失败", frame_id=frame_id)
        return frame_id, None, None
    return frame_id, src[result.src_idx], dst[result.dst_idx]


def _choose_reference(
    frames: list[FrameInfo], analysis: FrameAnalysis, selection: FrameSelectionInput
) -> FrameInfo:
    usable = [f for f in frames if f.id not in set(selection.excluded)]
    if not usable:
        raise ValueError("所有帧都被剔除了")
    by_id = {f.id: f for f in usable}
    for candidate in (selection.reference, analysis.recommended_reference):
        if candidate in by_id:
            return by_id[candidate]
    return usable[len(usable) // 2]


def _reassociate(
    transform: FitTransform, frame_xy: Float64Array, tree: cKDTree, ref_xy: Float64Array
) -> tuple[Float64Array, Float64Array]:
    """用拟合好的变换把帧星点映射到基准帧，在半径内取互为唯一的最近邻。"""
    px, py = transform.to_reference(frame_xy[:, 0], frame_xy[:, 1])
    proj = np.stack([px, py], axis=1)
    finite = np.all(np.isfinite(proj), axis=1)
    dist = np.full(len(proj), np.inf)
    idx = np.full(len(proj), len(ref_xy))
    dist[finite], idx[finite] = tree.query(proj[finite], distance_upper_bound=_REASSOCIATE_PX)
    ok = np.isfinite(dist)
    src, dst, d = np.flatnonzero(ok), idx[ok], dist[ok]
    order = np.argsort(d)
    _, first = np.unique(dst[order], return_index=True)
    keep = order[first]
    return frame_xy[src[keep]], ref_xy[dst[keep]]


def _static_ref_stars(
    transforms: Mapping[str, FitTransform], stars: Mapping[str, Float64Array], ref_xy: Float64Array
) -> npt.NDArray[np.bool_]:
    """找出静止源：某帧中同一位置也有源，而按天球运动该处本应移动明显（地景亮斑）。"""
    static = np.zeros(len(ref_xy), dtype=bool)
    for fid, t in transforms.items():
        fx, fy = t.from_reference(ref_xy[:, 0], ref_xy[:, 1])
        motion = np.hypot(fx - ref_xy[:, 0], fy - ref_xy[:, 1])
        candidates = np.flatnonzero(np.nan_to_num(motion) > _STATIC_MIN_MOTION_PX)
        if candidates.size == 0 or len(stars[fid]) == 0:
            continue
        dist, _ = cKDTree(stars[fid]).query(ref_xy[candidates], distance_upper_bound=_STATIC_PX)
        static[candidates[np.isfinite(dist)]] = True
    return static


def _fit(
    model: Literal["rotation3d", "homography"],
    camera: CameraModel | None,
    pairs: Mapping[str, PointPairs],
    fit_distortion: bool,
) -> tuple[dict[str, FitTransform], CameraModel | None]:
    if model == "homography" or camera is None:
        return {fid: fit_homography(p) for fid, p in pairs.items()}, None
    ids = list(pairs)
    initial = [fit_rotation(camera, pairs[i]) for i in ids]
    fit = refine_rotation_sequence(
        camera, [pairs[i] for i in ids], initial, fit_distortion=fit_distortion
    )
    return dict(zip(ids, fit.transforms, strict=True)), fit.camera


def _residual_preview(
    width: int,
    height: int,
    transforms: Mapping[str, FitTransform],
    pairs: Mapping[str, PointPairs],
) -> npt.NDArray[np.uint8]:
    """残差矢量图：所有帧匹配星在基准帧上的残差（放大 100 倍），用于发现系统性偏差。"""
    scale = _PREVIEW_WIDTH / width
    canvas = np.full((round(height * scale), _PREVIEW_WIDTH, 3), 16, dtype=np.uint8)
    for fid, p in pairs.items():
        x, y = transforms[fid].to_reference(p.frame[:, 0], p.frame[:, 1])
        for (rx, ry), ex, ey in zip(p.ref, x - p.ref[:, 0], y - p.ref[:, 1], strict=True):
            if not (math.isfinite(ex) and math.isfinite(ey)):
                continue
            start = (round(rx * scale), round(ry * scale))
            end = (
                round((rx + ex * _RESIDUAL_GAIN) * scale),
                round((ry + ey * _RESIDUAL_GAIN) * scale),
            )
            cv2.line(canvas, start, end, (255, 170, 60), 1, cv2.LINE_AA)
    cv2.putText(
        canvas, "residual x100", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 1
    )
    return canvas


class AlignOperator(Operator[AlignParams]):
    id: ClassVar[str] = "align"
    version: ClassVar[int] = 4  # M5：lensfun 畸变作为初值
    title: ClassVar[str] = "星点对齐"
    description: ClassVar[str] = (
        "把每帧的星点与基准帧匹配并估计几何变换。广角固定机位默认使用三维旋转模型，"
        "并联合估计焦距与镜头畸变；对齐失败的帧不参与堆栈。"
    )
    params_model = AlignParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "frames": FrameIndex,
        "analysis": FrameAnalysis,
        "selection": FrameSelectionInput,
        "mask": SkyMask,
        "masters": MasterFrames,
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset({"masters"})
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"transforms": TransformSet}
    reviewable: ClassVar[bool] = True

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: AlignParams
    ) -> Mapping[str, Artifact]:
        index = get_input(inputs, "frames", FrameIndex)
        analysis = get_input(inputs, "analysis", FrameAnalysis)
        selection = get_input(inputs, "selection", FrameSelectionInput)
        mask = get_input(inputs, "mask", SkyMask)
        sky = (
            SkyFilter(str(mask.path(mask.file)), mask.width, mask.height)
            if mask.has_ground
            else None
        )
        star_files = {q.id: str(analysis.path(q.stars)) for q in analysis.frames if q.stars}
        ref = _choose_reference(index.frames, analysis, selection)
        if ref.id not in star_files:
            raise ValueError("基准帧没有星表，请先运行质量分析")
        excluded = set(selection.excluded)
        targets = [f for f in index.frames if f.id != ref.id and f.id not in excluded]

        f35 = ref.metadata.focal_length_35mm
        auto: Literal["rotation3d", "homography"] = "rotation3d" if f35 else "homography"
        model: Literal["rotation3d", "homography"] = (
            auto if params.model == "auto" else params.model
        )
        camera = CameraModel.from_focal_35mm(ref.width, ref.height, f35) if f35 else None
        masters = get_optional_input(inputs, "masters", MasterFrames)
        if camera is not None and masters is not None and masters.distortion is not None:
            k1, k2 = masters.distortion
            camera = camera.with_intrinsics(camera.focal_px, k1, k2)
            ctx.log.info("使用 lensfun 畸变作为初值", k1=round(k1, 5), k2=round(k2, 5))
        if model == "rotation3d" and camera is None:
            ctx.log.warning("缺少 35mm 等效焦距，改用 homography")
            model = "homography"
        ctx.log.info(
            "开始对齐",
            frames=len(targets) + 1,
            reference=Path(ref.source).name,
            model=model,
            focal_35mm=f35,
        )

        matches = ctx.map(
            _match_frame,
            [(f.id, star_files[f.id]) for f in targets if f.id in star_files],
            label="星点匹配",
            ref_stars=star_files[ref.id],
            max_stars=params.max_stars,
            sky=sky,
        )
        pairs: dict[str, PointPairs] = {}
        reasons: dict[str, str] = {f.id: "没有星表" for f in targets if f.id not in star_files}
        for fid, frame_xy, ref_xy in matches:
            if frame_xy is None or ref_xy is None:
                reasons[fid] = "星点匹配失败"
            elif len(frame_xy) < params.min_matches:
                reasons[fid] = f"匹配星数不足（{len(frame_xy)}）"
            else:
                pairs[fid] = PointPairs(frame_xy, ref_xy)
        ctx.check_cancelled()

        transforms, fitted_camera = _fit(model, camera, pairs, params.fit_distortion)
        # 第二轮：用拟合模型在全部星点中重新关联，剔除静止源（地景）后再拟合
        ref_xy_all = _load_xy(star_files[ref.id], params.max_stars, sky)
        all_stars = {fid: _load_xy(star_files[fid], params.max_stars, sky) for fid in pairs}
        static = _static_ref_stars(transforms, all_stars, ref_xy_all)
        sky_ref = ref_xy_all[~static]
        tree = cKDTree(sky_ref)
        refined: dict[str, PointPairs] = {}
        for fid in pairs:
            frame_xy, ref_xy = _reassociate(transforms[fid], all_stars[fid], tree, sky_ref)
            if len(frame_xy) >= params.min_matches:
                refined[fid] = PointPairs(frame_xy, ref_xy)
            else:
                reasons[fid] = f"匹配星数不足（{len(frame_xy)}）"
        ctx.check_cancelled()
        transforms, fitted_camera = _fit(
            model, fitted_camera or camera, refined, params.fit_distortion
        )
        if static.any():
            ctx.log.info("剔除静止源（地景亮斑）", count=int(static.sum()))

        # 质量判定；失败帧剔除后再拟合一次，避免拉偏共享内参
        stats: dict[str, tuple[float, float]] = {}
        for fid, p in refined.items():
            res = residuals(transforms[fid], p)
            stats[fid] = (float(np.sqrt(np.mean(res**2))), float(res.max()))
        bad = {fid for fid, (rms, _) in stats.items() if rms > params.max_rms_px}
        if bad and len(refined) > len(bad):
            good = {fid: p for fid, p in refined.items() if fid not in bad}
            transforms_good, fitted_camera = _fit(
                model, fitted_camera or camera, good, params.fit_distortion
            )
            transforms.update(transforms_good)
            for fid in good:
                res = residuals(transforms[fid], good[fid])
                stats[fid] = (float(np.sqrt(np.mean(res**2))), float(res.max()))

        camera_spec = CameraSpec.from_core(fitted_camera) if fitted_camera else None
        results: list[FrameAlignment] = []
        for frame in index.frames:
            if frame.id == ref.id:
                results.append(
                    FrameAlignment(
                        id=frame.id,
                        status="reference",
                        matched=len(ref_xy_all),
                        rms_px=0.0,
                        max_px=0.0,
                        transform=TransformSpec(model=model, matrix=np.eye(3).tolist()),
                    )
                )
            elif frame.id in excluded:
                results.append(FrameAlignment(id=frame.id, status="excluded", reason="用户剔除"))
            elif frame.id in stats:
                rms, mx = stats[frame.id]
                ok = rms <= params.max_rms_px
                matrix = transform_matrix(transforms[frame.id])
                results.append(
                    FrameAlignment(
                        id=frame.id,
                        status="ok" if ok else "failed",
                        matched=len(refined[frame.id].frame),
                        rms_px=round(rms, 4),
                        max_px=round(mx, 4),
                        transform=TransformSpec(model=model, matrix=np.asarray(matrix).tolist()),
                        reason=None if ok else f"RMS {rms:.2f}px 超过上限",
                    )
                )
                ctx.metric("align_rms_px", rms, frame_id=frame.id)
                ctx.metric("align_matched", len(refined[frame.id].frame), frame_id=frame.id)
            else:
                reason = reasons.get(frame.id, "未对齐")
                results.append(FrameAlignment(id=frame.id, status="failed", reason=reason))

        failed = [r for r in results if r.status == "failed"]
        for r in failed:
            ctx.log.warning("对齐失败", frame_id=r.id, reason=r.reason)
        ok_rms = [r.rms_px for r in results if r.status == "ok" and r.rms_px is not None]
        if ok_rms:
            ctx.metric("align_rms_median_px", float(np.median(ok_rms)))
        if fitted_camera is not None:
            ctx.metric("focal_35mm", fitted_camera.focal_35mm)
            ctx.metric("k1", fitted_camera.k1)
            ctx.metric("k2", fitted_camera.k2)
        ctx.metric("failed_count", len(failed))
        attempted = len(failed) + len(ok_rms)
        if attempted and len(failed) / attempted > _REVIEW_FAILED_FRACTION:
            ctx.request_review(
                f"{len(failed)} 帧对齐失败（占 {len(failed) / attempted:.0%}），"
                "可能是云、拖线或基准帧不佳。建议在质量曲线中查看失败的帧（红点），"
                "剔除坏帧或更换基准帧后再继续。"
            )
        ctx.preview(
            "residuals",
            _residual_preview(ref.width, ref.height, transforms, refined),
        )
        ctx.log.info(
            "对齐完成",
            aligned=sum(r.status == "ok" for r in results),
            failed=len(failed),
            rms_median_px=round(float(np.median(ok_rms)), 3) if ok_rms else None,
            focal_35mm=round(fitted_camera.focal_35mm, 2) if fitted_camera else None,
        )
        return {
            "transforms": TransformSet(
                reference=ref.id,
                model=model,
                camera=camera_spec,
                width=ref.width,
                height=ref.height,
                frames=results,
            )
        }
