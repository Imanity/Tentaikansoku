"""panorama_view：把用户选的全景设置解析为具体的输出几何（algorithms.md §12.6）。

输入是结果页保存的 ``project.panorama``（投影、显示时刻、朝向、比例、裁切）。输出尺寸、主点由
裁切框决定；自动裁切取「该时刻全部天空覆盖范围 ∪ 相机画幅」的外接框。改了视角只重算本步骤及下游
（天空堆栈从原片重新重采样到新视角）。

同时输出视角坐标的天空蒙版：相机画面内为重投影的天地分离蒙版，画面外有天空覆盖处为天空、
没有任何帧覆盖处为 0（梯度、缩星、流星贴回与 Hα 都不在那里取样）。它只取决于天地分离、
全序列天空与视角，改地景帧或天空堆栈参数不会让流星重新提取。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import ClassVar

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.align.view import (
    GroundViewTransform,
    ViewGeometry,
    frame_outline_rays,
    level_rotation,
    orientation,
)
from tentaikansoku.core.segment import sample_mask
from tentaikansoku.pipeline.alignment import TransformSet
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import GroundFramesInput
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input, get_optional_input
from tentaikansoku.pipeline.panorama import PanoramaView, PanoramaViewInput, SkyAtlas, ViewSpec
from tentaikansoku.pipeline.segmentation import SkyMask
from tentaikansoku.storage.project_file import PanoramaSettings

Bounds = tuple[float, float, float, float]
_GRID = (48, 32)  # 估计天空覆盖范围时每帧取样的网格


class PanoramaViewParams(BaseModel):
    max_pixels: float = Field(
        3.0,
        ge=1.0,
        le=8.0,
        title="输出像素上限",
        description="全景输出的像素数上限（相对相机画幅的倍数）。超出时自动降低中心比例，"
        "避免整夜全景占用过多内存与磁盘。",
    )


def sky_rays(camera: CameraModel, mask: SkyMask | None) -> npt.NDArray[np.float64]:
    """相机画面中天空部分的取样方向 ``(K, 3)``（没有地景时为整个画幅网格）。"""
    gx = np.linspace(0, camera.width - 1, _GRID[0])
    gy = np.linspace(0, camera.height - 1, _GRID[1])
    xs, ys = (a.ravel() for a in np.meshgrid(gx, gy))
    if mask is not None and mask.has_ground:
        m = mask.load()
        mh, mw = m.shape
        small = cv2.resize(m, (_GRID[0], _GRID[1]), interpolation=cv2.INTER_AREA)
        keep = small.ravel() >= 0.5
        del mh, mw
        xs, ys = xs[keep], ys[keep]
    return camera.pixel_to_ray(xs, ys)


def union(a: Bounds | None, b: Bounds | None) -> Bounds | None:
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def view_rotation(settings: PanoramaSettings) -> npt.NDArray[np.float64]:
    """设置中的朝向 → ``Q``（视角局部方向 → 相机方向）。

    校平后先转到水平参考系（``L``），转向 / 俯仰 / 旋转都相对真实地平线：转向绕竖直轴，
    地平线保持水平。未校平时 ``L = I``，与加入校平之前完全相同。
    """
    q = orientation(
        math.radians(settings.yaw_deg),
        math.radians(settings.pitch_deg),
        math.radians(settings.roll_deg),
    )
    if settings.level is None:
        return q
    level = level_rotation(
        math.radians(settings.level.elevation_deg), math.radians(settings.level.tilt_deg)
    )
    out: npt.NDArray[np.float64] = level @ q
    return out


def resolve_view(
    settings: PanoramaSettings,
    atlas: SkyAtlas,
    mask: SkyMask | None,
    *,
    max_pixels: float,
    force_native: bool = False,
) -> PanoramaView:
    """由设置与全序列天空解析出输出几何（也供结果页即时预览使用）。"""
    anchor_time = atlas.anchor_time_s
    if force_native or not atlas.supported or atlas.camera is None:
        camera_spec = atlas.camera
        return PanoramaView(
            camera=camera_spec,
            view=ViewSpec(
                projection="camera",
                width=atlas.width,
                height=atlas.height,
                focal=camera_spec.focal_px if camera_spec else 1.0,
                cx=camera_spec.cx if camera_spec else (atlas.width - 1) / 2,
                cy=camera_spec.cy if camera_spec else (atlas.height - 1) / 2,
            ),
            time_s=anchor_time,
            anchor=atlas.anchor,
            native=True,
        )
    camera = atlas.camera.to_core()
    clock = atlas.clock()
    t = anchor_time if settings.time_s is None else float(settings.time_s)
    sky = np.eye(3) if settings.time_s is None else clock.rotation_at(t)
    q = view_rotation(settings)
    focal = camera.focal_px * settings.scale
    probe = ViewGeometry(settings.projection, 2, 2, focal, 0.0, 0.0, camera, q)
    camera_bounds = probe.plane_bounds(frame_outline_rays(camera))
    rays = sky_rays(camera, mask)
    covered: Bounds | None = None
    for frame in atlas.frames:
        if frame.rotation is None:
            continue
        r_f = np.asarray(frame.rotation, dtype=np.float64)
        covered = union(covered, probe.plane_bounds(rays @ r_f.T @ sky))
    # 自动范围总含相机画幅：与是否贴回地景无关，切换贴回时不必重新堆栈（不贴回时地景处透明）
    canvas = union(camera_bounds, covered) or camera_bounds
    if canvas is None:
        raise ValueError("所选投影看不到相机画面，请调整朝向或投影")
    if settings.frame == "camera":
        crop = camera_bounds or canvas
    elif settings.frame == "custom" and settings.crop is not None:
        crop = settings.crop
    else:
        crop = canvas
    is_camera_frame = (
        settings.projection == "camera"
        and settings.frame == "camera"
        and settings.scale == 1.0
        and settings.yaw_deg == 0
        and settings.pitch_deg == 0
        and settings.roll_deg == 0
        and settings.level is None
    )
    limited = False
    if is_camera_frame:
        view = ViewGeometry.native(camera)
    else:
        x0, y0, x1, y1 = crop
        w = (x1 - x0) * focal
        h = (y1 - y0) * focal
        limit = max_pixels * camera.width * camera.height
        if w * h > limit:
            shrink = math.sqrt(limit / (w * h))
            focal *= shrink
            limited = True
        width = max(16, round((x1 - x0) * focal))
        height = max(16, round((y1 - y0) * focal))
        view = ViewGeometry(
            settings.projection, width, height, focal, -x0 * focal, -y0 * focal, camera, q
        )
    native = view.is_native and settings.time_s is None
    return PanoramaView(
        camera=atlas.camera,
        view=ViewSpec.from_core(view),
        sky=np.asarray(sky).tolist(),
        time_s=t,
        anchor=atlas.anchor,
        native=native,
        canvas=canvas,
        scale_limited=limited,
    )


class PanoramaViewOperator(Operator[PanoramaViewParams]):
    id: ClassVar[str] = "panorama_view"
    # v2：相机蒙版边缘按边缘值采样。是否贴回地景移到合成后，输入里 ground 恒为默认值，
    # 新键只会对应原来「贴回」的设置，其范围本就含相机画幅，结果不变，故不升版本
    version: ClassVar[int] = 2
    title: ClassVar[str] = "全景视角"
    description: ClassVar[str] = (
        "按结果页选择的投影、显示时刻、朝向与裁切，确定全景输出的尺寸与几何；"
        "默认为基准时刻、立体投影、包含全部天空覆盖范围。"
    )
    params_model = PanoramaViewParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "transforms": TransformSet,
        "atlas": SkyAtlas,
        "panorama": PanoramaViewInput,
        "mask": SkyMask,
        "ground_frames": GroundFramesInput,
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset({"ground_frames", "mask"})
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"view": PanoramaView, "mask": SkyMask}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: PanoramaViewParams
    ) -> Mapping[str, Artifact]:
        atlas = get_input(inputs, "atlas", SkyAtlas)
        settings = get_input(inputs, "panorama", PanoramaViewInput).settings
        mask = get_optional_input(inputs, "mask", SkyMask)
        ground_frames = get_optional_input(inputs, "ground_frames", GroundFramesInput)
        tracked = ground_frames is not None and bool(ground_frames.frames)
        if tracked:
            ctx.log.info("跟踪模式使用原相机画幅")
        view = resolve_view(
            settings, atlas, mask, max_pixels=params.max_pixels, force_native=tracked
        )
        if view.scale_limited:
            ctx.log.warning(
                "全景超过像素上限，已自动缩小比例", width=view.width, height=view.height
            )
        ctx.metric("width", view.width)
        ctx.metric("height", view.height)
        ctx.metric("native", int(view.native))
        ctx.metric("time_offset_s", view.time_s - atlas.anchor_time_s)
        view_mask = _view_mask(
            ctx, view, atlas, mask, get_input(inputs, "transforms", TransformSet)
        )
        ctx.log.info(
            "全景视角",
            projection=view.view.projection,
            size=f"{view.width}x{view.height}",
            native=view.native,
            time_offset_s=round(view.time_s - atlas.anchor_time_s, 1),
        )
        return {"view": view, "mask": view_mask}


_MASK_LONG_EDGE = 2048  # 没有相机蒙版时视角蒙版的长边


def _view_mask(
    ctx: OpContext,
    view: PanoramaView,
    atlas: SkyAtlas,
    mask: SkyMask | None,
    transforms: TransformSet,
) -> SkyMask:
    """视角坐标的天空蒙版（与相机蒙版同样的缩小比例）。"""
    cam_w, cam_h = transforms.width, transforms.height
    camera_mask = None if mask is None else mask.load()
    geometry = None if view.native else view.geometry()
    if geometry is None:
        if camera_mask is None:
            k = min(1.0, _MASK_LONG_EDGE / max(cam_w, cam_h))
            camera_mask = np.ones((round(cam_h * k), round(cam_w * k)), np.float32)
        data = camera_mask
    else:
        k = (
            camera_mask.shape[1] / cam_w
            if camera_mask is not None
            else min(1.0, _MASK_LONG_EDGE / max(view.width, view.height))
        )
        mw, mh = max(1, round(view.width * k)), max(1, round(view.height * k))
        ys, xs = np.mgrid[0:mh, 0:mw].astype(np.float64)
        qx = ((xs + 0.5) * (view.width / mw) - 0.5).ravel()
        qy = ((ys + 0.5) * (view.height / mh) - 0.5).ravel()
        px, py = GroundViewTransform(geometry).from_reference(qx, qy)
        inside = np.isfinite(px) & np.isfinite(py)
        inside &= (px >= -0.5) & (px <= cam_w - 0.5) & (py >= -0.5) & (py <= cam_h - 0.5)
        values = np.ones(px.shape, dtype=np.float32)
        if camera_mask is not None and inside.any():
            values[inside] = sample_mask(
                camera_mask, px[inside], py[inside], cam_w, cam_h, replicate=True
            )
        covered = _atlas_covered(atlas, geometry, view.sky_rotation(), qx, qy)
        if covered is not None:
            values[~inside & ~covered] = 0.0
        data = values.reshape(mh, mw)
    stored = np.clip(data * 255.0 + 0.5, 0, 255).astype(np.uint8)
    np.save(ctx.workdir / "mask.npy", stored)
    ctx.metric("view_sky_fraction", float(np.mean(stored >= 128)))
    return SkyMask(
        file="mask.npy",
        width=view.width,
        height=view.height,
        mask_width=stored.shape[1],
        mask_height=stored.shape[0],
        has_ground=bool((stored < 250).any()) if mask is None else mask.has_ground,
        confidence=1.0 if mask is None else mask.confidence,
        method="classic" if mask is None else mask.method,
        model_id=None if mask is None else mask.model_id,
        model_sha256=None if mask is None else mask.model_sha256,
        device=None if mask is None else mask.device,
    )


def _atlas_covered(
    atlas: SkyAtlas,
    geometry: ViewGeometry,
    sky: npt.NDArray[np.float64],
    qx: npt.NDArray[np.float64],
    qy: npt.NDArray[np.float64],
) -> npt.NDArray[np.bool_] | None:
    """视角像素处是否有任何帧看到过天空（全序列天空的覆盖计数，按星空方向取样）。"""
    if atlas.atlas_coverage is None or atlas.atlas_view is None or atlas.camera is None:
        return None
    coverage = np.load(atlas.path(atlas.atlas_coverage))
    atlas_geometry = atlas.atlas_view.to_core(atlas.camera.to_core())
    rays = geometry.pixel_to_ray(qx, qy) @ sky.T
    ax, ay = atlas_geometry.ray_to_pixel(rays)
    ah, aw = coverage.shape[:2]
    ok = np.isfinite(ax) & np.isfinite(ay)
    ix = np.clip(np.rint(np.nan_to_num(ax, nan=-1.0)), 0, aw - 1).astype(np.intp)
    iy = np.clip(np.rint(np.nan_to_num(ay, nan=-1.0)), 0, ah - 1).astype(np.intp)
    ok &= (ax >= -0.5) & (ax <= aw - 0.5) & (ay >= -0.5) & (ay <= ah - 0.5)
    counts = coverage[iy, ix]
    if counts.ndim > 1:
        counts = counts.reshape(len(ix), -1)[:, 0]
    return np.asarray(ok & (counts > 0))
