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
from tentaikansoku.core.align.pole import fit_pole, match_predicted
from tentaikansoku.core.align.residual import ResidualFit, fit_residual_grid
from tentaikansoku.core.align.transform import (
    HomographyTransform,
    RotationTransform,
    Transform,
    transform_matrix,
)
from tentaikansoku.core.segment import sample_mask
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.alignment import (
    CameraSpec,
    FrameAlignment,
    FrameSelectionInput,
    ResidualGridSpec,
    TransformSet,
    TransformSpec,
)
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.calibration import MasterFrames
from tentaikansoku.pipeline.frames import (
    FrameAnalysis,
    FrameIndex,
    FrameInfo,
    capture_seconds,
)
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
_PREVIEW_FRAMES = 60  # 残差图最多画这么多帧
_JOINT_MAX = 200  # 联合估计内参时最多用这么多帧；其余帧固定内参分块解旋转
_MIN_CORE = 3  # 用来估计内参的帧少于这么多时，改用全部帧
_INTRINSICS_WINDOW_S = 1800.0  # 内参由基准帧前后 30 分钟内的帧估计（与天空堆栈的默认窗口一致）
_TRUST_S = 600.0  # 基准帧前后 10 分钟内的直接匹配可信，用来起算天极；更远的帧按时间预测重配
_RING_GROWTH = 1.5  # 每圈向外扩大的倍数
_PREDICT_RADIUS_PX = 8.0  # 预测位置附近找星的半径下限（全分辨率像素）
_PREDICT_RADIUS_FRACTION = 0.003  # 或画宽的这个比例（7000 宽约 21 像素）
_PREDICT_REFINE_PX = 3.0
_RADIUS_MAX_SCALE = 4.0  # 外推很远时找星半径最多放大到这么多倍


class AlignParams(BaseModel):
    local_refinement: bool = Field(
        True,
        title="局部残差修正",
        description="全局对齐后，用额外星点估计平滑的小幅修正。"
        "至少 200 对星点且独立留出验证改善才应用；"
        "最大修正 3 像素，星少或验证无改善时保留原变换。",
    )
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
        description="每帧取最亮的若干颗星参与全局匹配与拟合。"
        "启用局部残差修正时，额外检查已保存的星表以覆盖较暗边角。",
    )
    fit_distortion: bool = Field(
        True,
        title="估计镜头畸变",
        description="rotation3d 时联合估计径向畸变 k1、k2（广角镜头建议开启）。",
    )
    long_range: bool = Field(
        True,
        title="长序列按时间预测对齐",
        description="rotation3d 时，与基准帧直接匹配失败的帧（整夜序列中离基准帧几十分钟以上，"
        "星空转动大）按拍摄时间与天极转动预测位置，再与基准帧的星配对。"
        "固定机位整夜流星合成需要开启。",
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


def _match_predicted(
    item: tuple[str, str, list[list[float]], float],
    *,
    ref_stars: str,
    max_stars: int,
    sky: SkyFilter | None,
    camera: CameraSpec,
    refine_radius: float,
) -> tuple[str, Float64Array | None, Float64Array | None]:
    """计算进程中执行：从按时间预测的旋转出发，在 ``radius`` 内把一帧的星与基准帧配对。"""
    frame_id, path, rotation, radius = item
    pairs = match_predicted(
        camera.to_core(),
        np.asarray(rotation, dtype=np.float64),
        _load_xy(path, max_stars, sky),
        _load_xy(ref_stars, max_stars, sky),
        radius=radius,
        refine_radius=refine_radius,
    )
    if pairs is None:
        return frame_id, None, None
    return frame_id, pairs.frame, pairs.ref


def _near_reference(index: FrameIndex, ref: FrameInfo) -> set[str] | None:
    """拍摄时间在基准帧前后 ``_INTRINSICS_WINDOW_S`` 内的帧；没有拍摄时间时返回 ``None``。"""
    t_ref = capture_seconds(ref)
    if t_ref is None:
        return None
    out = set()
    for f in index.frames:
        t = capture_seconds(f)
        if t is not None and abs(t - t_ref) <= _INTRINSICS_WINDOW_S:
            out.add(f.id)
    return out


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
    order: Mapping[str, int],
    primary: set[str] | None = None,
) -> tuple[dict[str, FitTransform], CameraModel | None]:
    """拟合各帧变换。

    焦距与畸变只由 ``primary``（基准帧附近、会参与堆栈的帧）联合估计：远处的帧星点高度角变了，
    大气折射不同，会把共享内参拉偏。帧很多时按时间等间隔取至多 ``_JOINT_MAX`` 帧联合估计，
    其余帧固定内参、分块只解各自的旋转。"""
    if model == "homography" or camera is None:
        return {fid: fit_homography(p) for fid, p in pairs.items()}, None
    ids = sorted(pairs, key=lambda fid: order.get(fid, 0))
    core = [i for i in ids if primary is None or i in primary]
    if len(core) < _MIN_CORE:
        core = ids
    if len(core) == len(ids) and len(ids) <= _JOINT_MAX:
        initial = [fit_rotation(camera, pairs[i]) for i in ids]
        fit = refine_rotation_sequence(
            camera, [pairs[i] for i in ids], initial, fit_distortion=fit_distortion
        )
        return dict(zip(ids, fit.transforms, strict=True)), fit.camera
    count = min(len(core), _JOINT_MAX)
    picks = sorted({round(k * (len(core) - 1) / max(1, count - 1)) for k in range(count)})
    subset = [core[k] for k in picks]
    fit = refine_rotation_sequence(
        camera,
        [pairs[i] for i in subset],
        [fit_rotation(camera, pairs[i]) for i in subset],
        fit_distortion=fit_distortion,
    )
    cam = fit.camera
    out: dict[str, FitTransform] = dict(zip(subset, fit.transforms, strict=True))
    rest = [i for i in ids if i not in out]
    for k in range(0, len(rest), _JOINT_MAX):
        chunk = rest[k : k + _JOINT_MAX]
        part = refine_rotation_sequence(
            cam,
            [pairs[i] for i in chunk],
            [fit_rotation(cam, pairs[i]) for i in chunk],
            fit_focal=False,
            fit_distortion=False,
        )
        out.update(zip(chunk, part.transforms, strict=True))
    return out, cam


def _residual_preview(
    width: int,
    height: int,
    transforms: Mapping[str, Transform],
    pairs: Mapping[str, PointPairs],
) -> npt.NDArray[np.uint8]:
    """残差矢量图：匹配星在基准帧上的残差（放大 100 倍），用于发现系统性偏差。

    帧很多时只画等间隔的一部分帧（矢量太多既慢又看不清）。"""
    scale = _PREVIEW_WIDTH / width
    canvas = np.full((round(height * scale), _PREVIEW_WIDTH, 3), 16, dtype=np.uint8)
    ids = list(pairs)
    if len(ids) > _PREVIEW_FRAMES:
        ids = [
            ids[round(k * (len(ids) - 1) / (_PREVIEW_FRAMES - 1))] for k in range(_PREVIEW_FRAMES)
        ]
    for fid in ids:
        p = pairs[fid]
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
    version: ClassVar[int] = 6  # 留出验证的局部残差网格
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

        order = {f.id: i for i, f in enumerate(index.frames)}
        primary = _near_reference(index, ref)
        transforms, fitted_camera = _fit(
            model, camera, pairs, params.fit_distortion, order, primary
        )
        if model == "rotation3d" and camera is not None and params.long_range:
            added, dropped = self._extend_by_time(
                ctx,
                index,
                ref,
                targets,
                pairs,
                reasons,
                transforms,
                fitted_camera or camera,
                star_files,
                sky,
                params,
            )
            for fid in dropped:
                pairs.pop(fid, None)
            if added or dropped:
                pairs.update(added)
                transforms, fitted_camera = _fit(
                    model, fitted_camera or camera, pairs, params.fit_distortion, order, primary
                )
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
            model, fitted_camera or camera, refined, params.fit_distortion, order, primary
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
                model, fitted_camera or camera, good, params.fit_distortion, order, primary
            )
            transforms.update(transforms_good)
            for fid in good:
                res = residuals(transforms[fid], good[fid])
                stats[fid] = (float(np.sqrt(np.mean(res**2))), float(res.max()))

        camera_spec = CameraSpec.from_core(fitted_camera) if fitted_camera else None
        local: dict[str, ResidualFit] = {}
        if params.local_refinement:
            # 全局拟合仍使用用户的 max_stars；局部检查使用已存星表，以覆盖较暗的边角。
            local_ref = _load_xy(star_files[ref.id], max(2000, params.max_stars), sky)
            local_tree = cKDTree(local_ref)
            for number, (fid, (rms, _)) in enumerate(stats.items()):
                ctx.check_cancelled()
                ctx.progress(number, len(stats), "验证局部残差")
                if rms > params.max_rms_px:
                    continue
                src = _load_xy(star_files[fid], max(2000, params.max_stars), sky)
                px, py = transforms[fid].to_reference(src[:, 0], src[:, 1])
                predicted = np.column_stack([px, py])
                finite = np.isfinite(predicted).all(axis=1)
                predicted = predicted[finite]
                if not len(predicted) or not len(local_ref):
                    continue
                distance, indices = local_tree.query(predicted)
                back = cKDTree(predicted).query(local_ref)[1]
                matched = (distance < 2.5) & (back[indices] == np.arange(len(predicted)))
                fit = fit_residual_grid(
                    predicted[matched], local_ref[indices[matched]], ref.width, ref.height
                )
                if fit is not None:
                    local[fid] = fit
                    ctx.metric("local_validation_before_px", fit.validation_before, frame_id=fid)
                    ctx.metric("local_validation_after_px", fit.validation_after, frame_id=fid)
        ctx.metric("local_refined_frames", len(local))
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
                        transform=TransformSpec(
                            model=model,
                            matrix=np.asarray(matrix).tolist(),
                            residual_grid=(
                                ResidualGridSpec(
                                    width=ref.width,
                                    height=ref.height,
                                    offsets=local[frame.id].grid.offsets.tolist(),
                                )
                                if frame.id in local
                                else None
                            ),
                        ),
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
            _residual_preview(
                ref.width,
                ref.height,
                {
                    r.id: r.transform.to_core(camera_spec)
                    for r in results
                    if r.transform is not None and r.id in refined
                },
                refined,
            ),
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

    @staticmethod
    def _extend_by_time(
        ctx: OpContext,
        index: FrameIndex,
        ref: FrameInfo,
        targets: list[FrameInfo],
        pairs: Mapping[str, PointPairs],
        reasons: dict[str, str],
        transforms: Mapping[str, FitTransform],
        camera: CameraModel,
        star_files: Mapping[str, str],
        sky: SkyFilter | None,
        params: AlignParams,
    ) -> tuple[dict[str, PointPairs], set[str]]:
        """长序列：离基准帧超过 ``_TRUST_S`` 的帧按拍摄时间与天极转动预测旋转，由近及远一圈圈
        与基准帧配对（已直接匹配上的也重配：远处的三角形初配可能整组配错）。

        天极由直接匹配的帧投票拟合（配错的帧被排除），每圈结束后加入新对齐的帧重新估计，
        外推误差不累积。

        Returns:
            ``(新的配对, 应丢弃直接配对的帧)``。
        """
        times = {f.id: capture_seconds(f) for f in index.frames}
        t_ref = times.get(ref.id)
        if t_ref is None:
            return {}, set()

        def dt(fid: str) -> float:
            return float(times[fid] or 0.0) - t_ref

        timed = [f for f in targets if f.id in star_files and times.get(f.id) is not None]
        far = [f for f in timed if f.id not in pairs or abs(dt(f.id)) > _TRUST_S]
        if not far:
            return {}, set()
        direct = {
            fid: t.r
            for fid, t in transforms.items()
            if isinstance(t, RotationTransform) and fid in pairs and times.get(fid) is not None
        }
        rotations = dict(direct)  # 配错的远处帧由 fit_pole 的一致性投票排除
        limit = _TRUST_S * _RING_GROWTH
        base_radius = max(_PREDICT_RADIUS_PX, _PREDICT_RADIUS_FRACTION * ref.width)

        def radius(fid: str) -> float:
            """外推得越远（相对已对齐帧的时间跨度），预测误差越大，找星的半径相应放大。"""
            reach = max((abs(dt(f)) for f in rotations), default=0.0)
            ratio = abs(dt(fid)) / max(reach, _TRUST_S)
            return base_radius * min(_RADIUS_MAX_SCALE, max(1.0, ratio))

        spec = CameraSpec.from_core(camera)
        added: dict[str, PointPairs] = {}
        dropped: set[str] = set()
        while far:
            pole = fit_pole(list(rotations.values()), [dt(f) for f in rotations])
            if pole is None:
                ctx.log.info(
                    "已对齐帧的星空转动太小或不像固定机位，不按时间预测对齐",
                    aligned=len(rotations),
                    pending=len(far),
                )
                break
            ring = [f for f in far if abs(dt(f.id)) <= limit]
            limit *= _RING_GROWTH
            if not ring:
                continue
            ctx.check_cancelled()
            results = ctx.map(
                _match_predicted,
                [
                    (f.id, star_files[f.id], pole.rotation(dt(f.id)).tolist(), radius(f.id))
                    for f in ring
                ],
                label=f"按时间预测对齐（基准帧前后 {limit / _RING_GROWTH / 60:.0f} 分钟）",
                ref_stars=star_files[ref.id],
                max_stars=params.max_stars,
                sky=sky,
                camera=spec,
                refine_radius=_PREDICT_REFINE_PX,
            )
            for fid, frame_xy, ref_xy in results:
                if frame_xy is None or ref_xy is None or len(frame_xy) < params.min_matches:
                    n = 0 if frame_xy is None else len(frame_xy)
                    reasons[fid] = f"按时间预测后匹配星数不足（{n}）：共同天区太少或有云"
                    if fid in pairs:
                        dropped.add(fid)
                    continue
                p = PointPairs(frame_xy, ref_xy)
                added[fid] = p
                rotations[fid] = fit_rotation(camera, p).r
            done = {f.id for f in ring}
            far = [f for f in far if f.id not in done]
        if added:
            ctx.metric("aligned_by_time", len(added))
            ctx.log.info("按时间预测对齐", frames=len(added), dropped=len(dropped))
        return added, dropped
