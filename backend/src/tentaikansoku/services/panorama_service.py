"""全景视角：设置持久化、时间轴信息与结果页的即时预览（algorithms.md §12.6）。

即时预览不经过任务队列：用全序列天空里的代理分辨率天空图（已校正暗角、扣除逐帧背景、剔除云）
与地景中值图，按所选投影 / 显示时刻 / 朝向渲染整个画布，供界面画裁切框。只读缓存，不保存设置。
"""

from __future__ import annotations

import base64
import math

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.align.view import ViewGeometry, fit_horizon
from tentaikansoku.core.background import fit_background, grid_samples, normalized_grid
from tentaikansoku.core.display import stretch_params
from tentaikansoku.core.errors import InvalidInputError
from tentaikansoku.core.segment import sample_mask
from tentaikansoku.core.sky_background import edge_weight
from tentaikansoku.pipeline.operators.compose import STATIC_FEATHER
from tentaikansoku.pipeline.operators.gradient import GradientParams
from tentaikansoku.pipeline.operators.panorama_view import resolve_view, view_rotation
from tentaikansoku.pipeline.panorama import PanoramaView, SkyAtlas
from tentaikansoku.pipeline.segmentation import SkyMask
from tentaikansoku.services.artifact_reader import ArtifactReader
from tentaikansoku.services.errors import ConflictError, InvalidRequestError
from tentaikansoku.services.event_bus import EventBus
from tentaikansoku.services.events import UserInputPayload
from tentaikansoku.services.project_service import OpenProject
from tentaikansoku.storage.project_file import HorizonLevel, PanoramaSettings

_PREVIEW_LONG_EDGE = 1024
_MAX_PIXELS = 3.0  # 与 panorama_view 的默认上限一致（只影响预览里报告的输出尺寸）

Bounds = tuple[float, float, float, float]


class PanoramaFrame(BaseModel):
    time_s: float
    cloud_fraction: float


class PanoramaTimeline(BaseModel):
    """时间轴：拍摄起止、基准时刻与逐帧云量（Unix 秒）。"""

    start_s: float
    end_s: float
    anchor_s: float
    exif_time: bool = Field(description="帧时间来自 EXIF；否则为序号（时间轴只表示先后）")
    rotation_deg_per_hour: float
    frames: list[PanoramaFrame] = Field(default_factory=list)


class PanoramaInfo(BaseModel):
    settings: PanoramaSettings
    ready: bool = Field(description="全序列天空已就绪，可以即时预览")
    supported: bool = Field(True, description="对齐为三维旋转模型，支持全景；否则只能原相机画幅")
    tracked: bool = Field(False, description="赤道仪跟踪项目：固定为原相机画幅")
    timeline: PanoramaTimeline | None = None
    width: int | None = Field(None, description="当前设置下的输出宽度（全分辨率）")
    height: int | None = None
    native: bool | None = None


class PanoramaPreview(BaseModel):
    image: str = Field(description="整个画布的 JPEG（data URL）")
    canvas: Bounds = Field(description="画布在投影平面中的范围 (x0, y0, x1, y1)")
    crop: Bounds = Field(description="当前设置的输出范围（投影平面）")
    camera: Bounds | None = Field(None, description="原相机画幅在投影平面中的范围")
    width: int = Field(description="输出宽度（全分辨率像素）")
    height: int
    scale_limited: bool = False
    native: bool = False
    time_s: float


class PanoramaLevelRequest(BaseModel):
    """地平线校平：当前（预览所用的）设置与预览中点出的地平线点。"""

    settings: PanoramaSettings
    points: list[tuple[float, float]] = Field(
        min_length=2,
        max_length=8,
        description="地平线上的点，投影平面坐标 (x, y)，与预览的 canvas / crop 同单位",
    )


class PanoramaService:
    def __init__(self, reader: ArtifactReader, bus: EventBus) -> None:
        self._reader = reader
        self._bus = bus

    def info(self, project: OpenProject) -> PanoramaInfo:
        snap = self._reader.snapshot(project)
        atlas = snap.resolve("sky_atlas", "atlas").artifact
        view = snap.resolve("panorama_view", "view").artifact
        info = PanoramaInfo(
            settings=project.file.panorama,
            ready=isinstance(atlas, SkyAtlas) and atlas.atlas is not None,
            tracked=bool(project.file.ground_frames) and project.file.template == "tracking",
        )
        if isinstance(atlas, SkyAtlas):
            info.supported = atlas.supported
            info.timeline = _timeline(atlas)
        if isinstance(view, PanoramaView):
            info.width, info.height, info.native = view.width, view.height, view.native
        return info

    def save(self, project: OpenProject, settings: PanoramaSettings) -> PanoramaInfo:
        with project.lock:
            project.file.panorama = settings
            project.file.save(project.layout.project_file)
        summary = settings.model_dump(mode="json", exclude={"crop"})
        self._bus.publish(
            project.id, UserInputPayload(kind="panorama", summary=summary), actor="user"
        )
        return self.info(project)

    def level(self, project: OpenProject, request: PanoramaLevelRequest) -> PanoramaSettings:
        """按地平线上的点校平：返回新设置（不保存），地平线水平地穿过画面中心、中心方位不变。

        转向 / 俯仰 / 旋转改为相对真实地平线：俯仰与旋转归零，转向取原视角中心的方位。
        自定义裁切框在新朝向下不再对应同一范围，回到全部覆盖。
        """
        atlas = self._reader.snapshot(project).resolve("sky_atlas", "atlas").artifact
        if not isinstance(atlas, SkyAtlas) or atlas.camera is None:
            raise ConflictError(
                "全序列天空尚未生成，请先运行到「全序列天空」步骤",
                message_key="errors.panorama_not_ready",
            )
        settings = request.settings
        # 投影平面坐标即焦距 1、主点在原点时的像素坐标
        camera = atlas.camera.to_core()
        rotation = view_rotation(settings)
        probe = ViewGeometry(settings.projection, 2, 2, 1.0, 0.0, 0.0, camera, rotation)
        xs = [p[0] for p in request.points]
        ys = [p[1] for p in request.points]
        try:
            fit = fit_horizon(probe, xs, ys)
        except InvalidInputError as exc:
            raise InvalidRequestError(str(exc), message_key="errors.panorama_level_points") from exc
        update: dict[str, object] = {
            "level": HorizonLevel(
                elevation_deg=math.degrees(fit.elevation), tilt_deg=math.degrees(fit.tilt)
            ),
            "yaw_deg": math.degrees(fit.yaw),
            "pitch_deg": 0.0,
            "roll_deg": 0.0,
        }
        if settings.frame == "custom":
            update |= {"frame": "auto", "crop": None}
        return settings.model_copy(update=update)

    def preview(self, project: OpenProject, settings: PanoramaSettings) -> PanoramaPreview:
        snap = self._reader.snapshot(project)
        atlas = snap.resolve("sky_atlas", "atlas").artifact
        mask = snap.resolve("segment", "mask").artifact
        if not isinstance(atlas, SkyAtlas) or atlas.atlas is None or atlas.camera is None:
            raise ConflictError(
                "全序列天空尚未生成，请先运行到「全序列天空」步骤",
                message_key="errors.panorama_not_ready",
            )
        sky_mask = mask if isinstance(mask, SkyMask) else None
        try:
            resolved = resolve_view(settings, atlas, sky_mask, max_pixels=_MAX_PIXELS)
            canvas_settings = settings.model_copy(update={"frame": "auto", "crop": None})
            full = resolve_view(canvas_settings, atlas, sky_mask, max_pixels=1e9)
        except ValueError as exc:
            raise InvalidRequestError(str(exc), message_key="errors.panorama_invalid") from exc
        geometry = full.geometry()
        if geometry is None:
            raise ConflictError("全序列天空缺少相机参数", message_key="errors.panorama_not_ready")
        k = min(1.0, _PREVIEW_LONG_EDGE / max(geometry.width, geometry.height))
        gradient = next(
            (
                node.params
                for node in snap.graph.nodes.values()
                if node.operator.id == "gradient_remove"
            ),
            None,
        )
        image = render_preview(
            atlas,
            sky_mask,
            geometry.scaled(k),
            full.sky_rotation(),
            settings,
            gradient=gradient if isinstance(gradient, GradientParams) else None,
        )
        ok, buf = cv2.imencode(
            ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85]
        )
        if not ok:
            raise RuntimeError("预览编码失败")
        focal = geometry.focal
        canvas = _plane(geometry, 0, 0, geometry.width, geometry.height, focal)
        crop = _crop(resolved, canvas)
        return PanoramaPreview(
            image="data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii"),
            canvas=canvas,
            crop=crop,
            camera=_camera_bounds(atlas, settings),
            width=resolved.width,
            height=resolved.height,
            scale_limited=resolved.scale_limited,
            native=resolved.native,
            time_s=resolved.time_s,
        )


def _plane(
    geometry: ViewGeometry, x0: float, y0: float, x1: float, y1: float, focal: float
) -> Bounds:
    return (
        (x0 - geometry.cx) / focal,
        (y0 - geometry.cy) / focal,
        (x1 - geometry.cx) / focal,
        (y1 - geometry.cy) / focal,
    )


def _crop(view: PanoramaView, canvas: Bounds) -> Bounds:
    geometry = view.geometry()
    if geometry is None or geometry.projection == "camera":
        return canvas
    return _plane(geometry, 0, 0, geometry.width, geometry.height, geometry.focal)


def _camera_bounds(atlas: SkyAtlas, settings: PanoramaSettings) -> Bounds | None:
    camera_only = settings.model_copy(update={"frame": "camera", "crop": None})
    try:
        view = resolve_view(camera_only, atlas, None, max_pixels=1e9)
    except ValueError:
        return None
    geometry = view.geometry()
    if geometry is None or geometry.projection == "camera":
        return None
    return _plane(geometry, 0, 0, geometry.width, geometry.height, geometry.focal)


def _timeline(atlas: SkyAtlas) -> PanoramaTimeline | None:
    if not atlas.frames:
        return None
    times = [f.time_s for f in atlas.frames]
    rate = float(np.linalg.norm(atlas.omega)) if atlas.omega else 0.0
    return PanoramaTimeline(
        start_s=min(times),
        end_s=max(times),
        anchor_s=atlas.anchor_time_s,
        exif_time=min(times) > 1e8,
        rotation_deg_per_hour=math.degrees(rate) * 3600.0,
        frames=[
            PanoramaFrame(time_s=f.time_s, cloud_fraction=f.cloud_fraction) for f in atlas.frames
        ],
    )


def render_preview(
    atlas: SkyAtlas,
    mask: SkyMask | None,
    view: ViewGeometry,
    sky: npt.NDArray[np.float64],
    settings: PanoramaSettings,
    *,
    gradient: GradientParams | None = None,
) -> npt.NDArray[np.uint8]:
    """代理分辨率的天空图 + 地景中值图渲染到视角，``(h, w, 3)`` uint8（统一拉伸）。

    ``gradient`` 为项目「去除背景梯度」步骤的参数：预览天空先按它压平，颜色与成片接近
    （全序列天空未去梯度，光害的偏色经自动拉伸会被放大）。
    """
    assert atlas.atlas is not None
    assert atlas.atlas_view is not None
    assert atlas.camera is not None
    camera = atlas.camera.to_core()
    h, w = view.height, view.width
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    rays = view.pixel_to_ray(xs.ravel(), ys.ravel())
    sky_image = np.load(atlas.path(atlas.atlas)).astype(np.float32)
    atlas_geometry = atlas.atlas_view.to_core(camera)
    ax, ay = atlas_geometry.ray_to_pixel(rays @ sky.T)
    sky_px = _bilinear(sky_image, ax.reshape(h, w), ay.reshape(h, w))
    px, py = camera.ray_to_pixel(rays)
    inside = np.isfinite(px) & np.isfinite(py)
    inside &= (px >= -0.5) & (px <= camera.width - 0.5) & (py >= -0.5) & (py <= camera.height - 0.5)
    flat = np.ones(h * w, dtype=np.float32)
    if mask is not None and mask.has_ground and inside.any():
        flat[inside] = sample_mask(
            mask.load(), px[inside], py[inside], camera.width, camera.height, replicate=True
        )
    m = flat.reshape(h, w, 1)
    sky_ok = np.isfinite(sky_px).all(axis=2, keepdims=True)
    sky_px = np.where(sky_ok, np.nan_to_num(sky_px), 0.0)
    if atlas.static is not None and inside.any():
        # 与合成一致：相机静止残差按地景坐标加回，相机画面边缘渐隐（原相机视角不渐隐）
        static = np.load(atlas.path(atlas.static)).astype(np.float32)
        sh, sw = static.shape[:2]
        sx = ((px + 0.5) * sw / camera.width - 0.5).reshape(h, w)
        sy = ((py + 0.5) * sh / camera.height - 0.5).reshape(h, w)
        static_px = np.nan_to_num(_bilinear(static, sx, sy, replicate=True))
        if settings.projection == "camera" and settings.frame == "camera":
            weight = inside.astype(np.float32)
        else:
            margin = STATIC_FEATHER * min(camera.width, camera.height)
            weight = edge_weight(px, py, camera.width, camera.height, margin)
        sky_px = sky_px + static_px * (weight.reshape(h, w, 1) * sky_ok)
    if gradient is not None:
        sky_px = _flatten_sky(sky_px, (m[..., 0] >= 0.9) & sky_ok[..., 0], gradient)
    out = sky_px * m
    if settings.ground and atlas.ground is not None:
        ground = np.load(atlas.path(atlas.ground)).astype(np.float32)
        gh, gw = ground.shape[:2]
        gx = (px + 0.5) * gw / camera.width - 0.5
        gy = (py + 0.5) * gh / camera.height - 0.5
        ground_px = _bilinear(ground, gx.reshape(h, w), gy.reshape(h, w))
        ground_px = np.where(inside.reshape(h, w, 1), np.nan_to_num(ground_px), 0.0)
        out = out + ground_px * (1.0 - m)
    out = out.astype(np.float32)
    params = stretch_params(out, ignore_zero=True)
    return np.asarray(params.apply(out) * 255.0 + 0.5, dtype=np.uint8)


def _flatten_sky(
    sky: npt.NDArray[np.float32], region: npt.NDArray[np.bool_], params: GradientParams
) -> npt.NDArray[np.float32]:
    """与去梯度步骤相同的背景模型与目标电平，作用于预览天空 ``(h, w, 3)``；样本不足时原样返回。"""
    method = params.method
    if method == "off":
        return sky
    try:
        samples = grid_samples(sky, region, cells=params.grid)
        model = fit_background(
            samples,
            method=method,
            order=params.order,
            smoothness=params.smoothness,
            clip_sigma=params.clip_sigma,
        )
    except InvalidInputError:
        return sky
    background = model.evaluate(*normalized_grid(*region.shape)).astype(np.float32)
    levels = np.median(background[region], axis=0)
    target = (np.full(3, levels.mean()) if params.neutralize else levels).astype(np.float32)
    if params.mode == "divide":
        flat = sky * (target / np.maximum(background, 1e-6))
    else:
        flat = sky + (target - background)
    valid = (sky != 0).any(axis=2, keepdims=True)  # 覆盖之外保持为 0
    return np.where(valid, flat, sky).astype(np.float32)


def _bilinear(
    image: npt.NDArray[np.float32],
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    *,
    replicate: bool = False,
) -> npt.NDArray[np.float32]:
    """``(h, w)`` 坐标图处双线性取样 ``(H, W, 3)``；画面外或无效处为 NaN（或按边缘延伸）。"""
    sx = np.nan_to_num(x, nan=-1e6).astype(np.float32)
    sy = np.nan_to_num(y, nan=-1e6).astype(np.float32)
    sampled = cv2.remap(
        image,
        sx,
        sy,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE if replicate else cv2.BORDER_CONSTANT,
        borderValue=(np.nan,) * 4,
    )
    return np.asarray(sampled, dtype=np.float32)
