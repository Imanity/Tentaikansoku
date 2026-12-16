"""compose：天空 + 地景合成（algorithms.md §10.1、§12.9）。

``out = sky' · m + ground · (1 − m)``，``m`` 为（向天空一侧内缩后的）软蒙版：

- **视角**：天空堆栈已在输出视角中；地景与天空蒙版在静止相机坐标中，按「视角像素 → 相机像素」
  重投影过来（原相机视角时不需要）。相机画面以外只有天空；
- **暗角**：全序列天空估计了暗角时，地景与补齐帧乘以同一增益，与天空堆栈一致；
- **相机静止残差**：天空堆栈逐帧扣除了固定在相机里的残余光（地平线上方的光害等），这里按
  地景坐标加回天空：光害跟着地景，不随星空转动；全景中相机画面以外为 0，画幅边缘渐隐；
- **防亮边**：蒙版边缘向天空一侧内缩几个像素，过渡带落在地景上，避免天空堆栈中残留的
  地平线亮边透出来；
- **覆盖次数补偿**：地平线附近的天空在部分帧里被地景遮挡，堆栈覆盖次数低、噪声大甚至为空；
  覆盖不足处按比例用显示时刻的那一帧（原相机视角时即基准帧；该处一定是天空）补齐；
- **画幅外低覆盖渐隐**：全景中相机画面以外的天空没有补齐帧，覆盖帧数过少（地平线附近只有
  少数帧、残留条纹）时按覆盖帧数渐隐为透明（预乘，与视角外无数据处一致）；
- **不贴回地景**：视角设置关闭地景时只输出天空，地景处透明。

``mask`` 是视角坐标的天空蒙版（``panorama_view`` 的输出）；同时输出透明度（导出 RGBA 用），
以及重投影到同一视角的地景层（RGB 不乘蒙版，第 4 通道为地景权重），供用户在后期软件里
手动拼合树木等复杂地景。
按行条带处理，内存与画面高度无关。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.align.transform import Transform
from tentaikansoku.core.align.view import GroundViewTransform
from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.io import load_linear_u16
from tentaikansoku.core.segment import erode_sky_fractional, mask_rows
from tentaikansoku.core.sky_background import edge_weight
from tentaikansoku.core.stack.warp import InverseMap, encoding_terms, warp_strips
from tentaikansoku.pipeline.alignment import TransformSet
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.frames import FrameIndex, GroundFramesInput, ProxyFrames
from tentaikansoku.pipeline.operator import (
    OpContext,
    Operator,
    get_input,
    get_optional_input,
)
from tentaikansoku.pipeline.operators.stack import corner_inspector, downscale
from tentaikansoku.pipeline.panorama import PanoramaOutputInput, PanoramaView, SkyAtlas
from tentaikansoku.pipeline.segmentation import SkyMask
from tentaikansoku.pipeline.stacking import StackCoverage, ViewGroundLayer

_STRIP_ROWS = 256
_PREVIEW_LONG_EDGE = 2048
_HORIZON_CROP = 400
STATIC_FEATHER = 0.04  # 静止残差在相机画幅边缘的渐隐宽度（相对短边）


FillSource = Literal["reference", "ground_frame"]


class ComposeParams(BaseModel):
    edge_shift_px: float = Field(
        0.0,
        ge=0.0,
        le=64.0,
        title="边缘内缩（像素）",
        description="合成前把天空蒙版向天空一侧内缩的距离（全分辨率像素），防止地平线出现亮边；"
        "支持小数像素；0 表示自动（约为画面宽度的 1/2000）。",
        json_schema_extra={"x-ui": {"basic": True, "widget": "slider", "step": 0.5}},
    )
    fill_source: FillSource = Field(
        "reference",
        title="补齐来源",
        description="reference：用基准帧补齐覆盖不足的天空（固定机位）；ground_frame：用第一张"
        "指定的地景帧（跟踪拍摄时，基准帧中的地景已移动，地景帧与天空处于同一时刻）。",
        json_schema_extra={"x-ui": {"widget": "select"}},
    )
    min_coverage: float = Field(
        0.3,
        ge=0.0,
        le=1.0,
        title="天空最低覆盖比例",
        description="天空堆栈中参与帧数低于该比例的位置，按比例用显示时刻的那一帧（原相机视角时"
        "即基准帧）补齐（地平线附近常见）。0 表示不补齐。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 0.05}},
    )
    fade_frames: int = Field(
        40,
        ge=0,
        le=1000,
        title="画幅外低覆盖渐隐（帧）",
        description="全景中相机画面以外（没有补齐帧）的天空，参与帧数少于该值时按比例渐隐为"
        "透明（JPEG 中为黑），去掉只有少数帧覆盖的地平线条纹；不超过「天空最低覆盖比例」"
        "对应的帧数。0 表示不渐隐。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 5}},
    )


def _horizon_inspector(
    image: npt.NDArray[np.float32], mask: npt.NDArray[np.float32], height: int
) -> npt.NDArray[np.uint8] | None:
    """沿地平线取左 / 中 / 右三处 100% 裁切，检查亮边、重影与空洞。"""
    mh, mw = mask.shape
    w = image.shape[1]
    c = min(_HORIZON_CROP, w // 3, height)
    cells = []
    for fx in (0.15, 0.5, 0.85):
        col = min(mw - 1, int(fx * mw))
        ground_rows = np.flatnonzero(mask[:, col] < 0.5)
        if ground_rows.size == 0:
            return None
        cy = int(ground_rows[0] * height / mh)
        cx = int(fx * w)
        y0 = int(np.clip(cy - c // 2, 0, height - c))
        x0 = int(np.clip(cx - c // 2, 0, w - c))
        cells.append(np.asarray(image[y0 : y0 + c, x0 : x0 + c], dtype=np.float32))
    out = auto_stretch(np.concatenate(cells, axis=1))
    for k in (1, 2):
        out[:, k * c - 1 : k * c + 1] = 90
    return out


@dataclass(frozen=True)
class _RowOffset:
    """输出行偏移 ``dy`` 的变换：让单个条带复用整幅的「输出 → 源」映射。"""

    inner: Transform
    dy: int

    def from_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        return self.inner.from_reference(x, np.asarray(y, dtype=np.float64) + self.dy)

    def to_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        mx, my = self.inner.to_reference(x, y)
        return mx, my - self.dy


@dataclass
class _Fill:
    """覆盖不足时补齐用的单帧：源坐标中做与天空堆栈相同的校正，再重采样到输出视角。"""

    frame_id: str
    source: Path
    transform: Transform
    width: int
    gain: npt.NDArray[np.float32] | None
    offset: npt.NDArray[np.float32] | None
    proxies: ProxyFrames
    image: npt.NDArray[np.uint16] | None = None

    def rows(self, y0: int, y1: int) -> npt.NDArray[np.float32]:
        if self.image is None:  # 只有确实需要补齐时才解码
            self.image = load_linear_u16(
                self.source,
                white_balance=self.proxies.settings.white_balance,
                hot_pixels=self.proxies.hot_pixel_map(),
                calibration=self.proxies.calibration_frames(),
            )
        encoding = (-0.25, 1.3 * float(self.gain.max()) + 0.3) if self.gain is not None else None
        if encoding is None and self.offset is not None:
            encoding = (-0.25, 1.3)
        blocks = [
            block
            for _, _, block in warp_strips(
                self.image,
                _RowOffset(self.transform, y0),
                self.width,
                y1 - y0,
                strip=y1 - y0,
                interpolation="linear",
                source_gain=self.gain,
                source_offset=self.offset,
                encoding=encoding,
            )
        ]
        raw = blocks[0].astype(np.float32)
        if encoding is None:
            return np.asarray(raw / np.float32(65535.0), dtype=np.float32)
        scale, offset = encoding_terms(encoding)
        value = raw / np.float32(65535.0) * np.float32(scale) + np.float32(offset)
        value[raw == 0] = 0.0
        return np.asarray(value, dtype=np.float32)


def _ground_rows(
    ground: npt.NDArray[np.float32],
    inverse: InverseMap,
    gain: npt.NDArray[np.float32] | None,
    y0: int,
    y1: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """地景堆栈（相机坐标，可为 memmap）重采样到视角的 ``[y0, y1)`` 行。"""
    gh, gw = ground.shape[:2]
    mx, my = inverse.rows(y0, y1)
    inside = np.isfinite(mx) & np.isfinite(my)
    inside &= (mx >= -0.5) & (mx <= gw - 0.5) & (my >= -0.5) & (my <= gh - 0.5)
    out = np.zeros((y1 - y0, inverse.width, 3), dtype=np.float32)
    if not inside.any():
        return out, inside
    r0 = max(0, int(np.floor(my[inside].min())) - 2)
    r1 = min(gh, int(np.ceil(my[inside].max())) + 3)
    band = np.ascontiguousarray(ground[r0:r1], dtype=np.float32)
    sx = np.where(inside, mx, -10.0).astype(np.float32)
    sy = np.where(inside, my - r0, -10.0).astype(np.float32)
    out[:] = cv2.remap(band, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if gain is not None:
        k = gain.shape[1] / gw
        g = cv2.remap(
            gain,
            ((sx + 0.5) * k - 0.5).astype(np.float32),
            ((my + 0.5) * (gain.shape[0] / gh) - 0.5).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        out *= g[..., None]
    out[~inside] = 0.0
    return out, inside


class ComposeOperator(Operator[ComposeParams]):
    id: ClassVar[str] = "compose"
    version: ClassVar[int] = 8  # v7 另输出地景层；v8 相机画面以外覆盖过少的天空渐隐
    title: ClassVar[str] = "天地合成"
    description: ClassVar[str] = (
        "按天空蒙版把天空堆栈与地景堆栈合成为一张图；地景与蒙版重投影到所选视角，"
        "地平线处内缩防亮边，天空覆盖不足处用显示时刻的那一帧补齐；可只输出天空。"
    )
    params_model = ComposeParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "sky": ImageLayer,
        "sky_coverage": ImageLayer,
        "ground": ImageLayer,
        "mask": SkyMask,
        "transforms": TransformSet,
        "frames": FrameIndex,
        "proxies": ProxyFrames,
        "ground_frames": GroundFramesInput,
        "view": PanoramaView,
        "atlas": SkyAtlas,
        "output": PanoramaOutputInput,
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset(
        {"ground_frames", "view", "atlas", "output"}
    )
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "image": ImageLayer,
        "alpha": ImageLayer,
        "ground_layer": ViewGroundLayer,
    }

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: ComposeParams
    ) -> Mapping[str, Artifact]:
        sky_layer = get_input(inputs, "sky", ImageLayer)
        coverage_layer = get_input(inputs, "sky_coverage", ImageLayer)
        ground_layer = get_input(inputs, "ground", ImageLayer)
        mask_art = get_input(inputs, "mask", SkyMask)
        transforms = get_input(inputs, "transforms", TransformSet)
        index = get_input(inputs, "frames", FrameIndex)
        proxies = get_input(inputs, "proxies", ProxyFrames)
        view = get_optional_input(inputs, "view", PanoramaView)
        atlas = get_optional_input(inputs, "atlas", SkyAtlas)

        sky = np.load(sky_layer.path(sky_layer.file), mmap_mode="r")
        coverage = np.load(coverage_layer.path(coverage_layer.file), mmap_mode="r")
        ground = np.load(ground_layer.path(ground_layer.file), mmap_mode="r")
        height, width = sky.shape[:2]
        cam_w, cam_h = transforms.width, transforms.height
        geometry = None if view is None or view.native else view.geometry()
        output = get_optional_input(inputs, "output", PanoramaOutputInput)
        keep_ground = output is None or output.ground
        out_path = ctx.workdir / "result.npy"
        out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=sky.shape)
        alpha = np.lib.format.open_memmap(
            ctx.workdir / "alpha.npy", mode="w+", dtype=np.float32, shape=(height, width)
        )
        result = ImageLayer(file="result.npy", width=width, height=height, channels=3)
        alpha_layer = ImageLayer(file="alpha.npy", width=width, height=height, channels=1)

        view_mask = mask_art.load()  # 视角坐标（原相机视角时即相机蒙版）
        outputs: dict[str, Artifact] = {
            "image": result,
            "alpha": alpha_layer,
            "ground_layer": ViewGroundLayer(),
        }
        vignetting = None if atlas is None else atlas.vignetting_model()
        gain = None
        if vignetting is not None:
            gw = max(2, cam_w // 8)
            gain = vignetting.gain_image(gw, max(2, cam_h // 8), (cam_w, cam_h))
        # 相机静止残差（地平线光害等）：堆栈时逐帧扣除，这里按地景坐标加回天空，跟着地景不动
        static = None
        if atlas is not None:
            grid_h, grid_w = (
                gain.shape if gain is not None else (max(2, cam_h // 8), max(2, cam_w // 8))
            )
            static = atlas.static_image(grid_w, grid_h)
        margin = STATIC_FEATHER * min(cam_w, cam_h)
        if not mask_art.has_ground and geometry is None:
            for y0 in range(0, height, _STRIP_ROWS):
                y1 = min(height, y0 + _STRIP_ROWS)
                covered = (np.asarray(coverage[y0:y1]) > 0).astype(np.float32)
                strip = np.asarray(sky[y0:y1], dtype=np.float32)
                if static is not None:
                    rows = _static_rows(static, None, (cam_w, cam_h), width, y0, y1, margin)
                    strip = strip + covered[..., None] * rows
                out[y0:y1] = strip
                alpha[y0:y1] = covered
            out.flush()
            alpha.flush()
            ctx.log.info("没有地景，结果即天空堆栈")
            ctx.preview("result", auto_stretch(downscale(np.asarray(out), _PREVIEW_LONG_EDGE)))
            return outputs

        shift_full = params.edge_shift_px or max(1.0, cam_w / 2000)
        shift_mask_px = shift_full * view_mask.shape[1] / width
        mask_eff = erode_sky_fractional(view_mask, shift_mask_px)
        if isinstance(coverage_layer, StackCoverage):
            n_sky = len(coverage_layer.frames)
        else:  # 兼容直接调用 / 旧格式；新管线由 stack_sky v9 保证写入真实帧集合。
            n_sky = len(transforms.usable())
            ctx.log.warning("旧覆盖图没有实际帧集合，请重算天空堆栈")
        ctx.metric("sky_frames_stacked", n_sky)
        min_cov = params.min_coverage * n_sky
        ctx.log.info(
            "开始合成",
            edge_shift_px=round(shift_full, 1),
            min_coverage=round(min_cov, 1),
            view="native" if geometry is None else geometry.projection,
            ground=keep_ground,
        )

        fill = _fill_frame(
            params, inputs, view, atlas, transforms, index, proxies, gain, static, width
        )
        inverse = (
            None
            if geometry is None
            else InverseMap(GroundViewTransform(geometry), width, height, step=8)
        )
        layer = np.lib.format.open_memmap(
            ctx.workdir / "ground_layer.npy", mode="w+", dtype=np.float32, shape=(height, width, 4)
        )
        outputs["ground_layer"] = ViewGroundLayer(
            file="ground_layer.npy", width=width, height=height
        )
        filled = 0
        faded = 0
        fade_cov = float(params.fade_frames)
        if min_cov > 0:
            fade_cov = min(fade_cov, min_cov)
        for y0 in range(0, height, _STRIP_ROWS):
            ctx.check_cancelled()
            y1 = min(height, y0 + _STRIP_ROWS)
            m = mask_rows(mask_eff, width, height, y0, y1)[..., None]
            sky_strip = np.asarray(sky[y0:y1], dtype=np.float32)
            raw = cov = np.asarray(coverage[y0:y1], dtype=np.float32)[..., None]
            if inverse is not None:
                ground_strip, inside = _ground_rows(ground, inverse, gain, y0, y1)
                inside_f = inside.astype(np.float32)[..., None]
            else:
                ground_strip = np.asarray(ground[y0:y1], dtype=np.float32)
                if gain is not None:
                    ground_strip = ground_strip * mask_rows(gain, width, height, y0, y1)[..., None]
                inside_f = np.ones_like(m)
            # 相机画面以外、没有补齐帧的天空：覆盖过少时渐隐（只有少数帧的地平线条纹）
            lonely = (raw < fade_cov) & (m > 0.0) & (inside_f < 0.5) if fade_cov > 0 else None
            if min_cov > 0 and fill is not None:
                need = (cov < min_cov) & (m > 0.0)
                if need.any():
                    ref_strip = fill.rows(y0, y1)
                    have = (ref_strip.max(axis=2, keepdims=True) > 0) & need
                    weight = np.where(have, 1.0 - cov / min_cov, 0.0).astype(np.float32)
                    sky_strip = sky_strip * (1.0 - weight) + ref_strip * weight
                    cov = np.maximum(cov, have.astype(np.float32))
                    filled += int(have.sum())
                    if lonely is not None:
                        lonely &= ~have
            sky_alpha = (cov > 0).astype(np.float32)
            if static is not None:
                sky_strip = sky_strip + sky_alpha * _static_rows(
                    static, inverse, (cam_w, cam_h), width, y0, y1, margin
                )
            if lonely is not None and lonely.any():
                fade = np.where(lonely, coverage_fade(raw, fade_cov), 1.0).astype(np.float32)
                sky_strip = sky_strip * fade
                sky_alpha = sky_alpha * fade
                faded += int((lonely & (raw > 0)).sum())
            layer[y0:y1, :, :3] = ground_strip
            layer[y0:y1, :, 3] = ((1.0 - m) * inside_f)[..., 0]
            if keep_ground:
                out[y0:y1] = sky_strip * m + ground_strip * (1.0 - m)
                alpha[y0:y1] = (m * sky_alpha + (1.0 - m) * inside_f)[..., 0]
            else:
                out[y0:y1] = sky_strip * m
                alpha[y0:y1] = (m * sky_alpha)[..., 0]
            ctx.progress(y1, height, "合成")
        out.flush()
        alpha.flush()
        layer.flush()
        del layer

        image = np.asarray(out)
        ctx.preview("result", auto_stretch(downscale(image, _PREVIEW_LONG_EDGE)))
        ctx.preview("corners", corner_inspector(image))
        horizon = _horizon_inspector(image, view_mask, height)
        if horizon is not None:
            ctx.preview("horizon", horizon)
        fill_fraction = filled / max(1, width * height)
        ctx.metric("fill_fraction", fill_fraction)
        ctx.metric("faded_fraction", faded / max(1, width * height))
        ctx.metric("transparent_fraction", float(np.mean(np.asarray(alpha[::8, ::8]) < 0.5)))
        ctx.log.info("合成完成", filled_fraction=round(fill_fraction, 5))
        return outputs


def coverage_fade(coverage: npt.NDArray[np.float32], full: float) -> npt.NDArray[np.float32]:
    """覆盖帧数 → 渐隐权重：0 帧为 0，达到 ``full`` 帧为 1，中间平滑过渡（smoothstep）。"""
    t = np.clip(coverage / max(full, 1e-6), 0.0, 1.0)
    return np.asarray(t * t * (3.0 - 2.0 * t), dtype=np.float32)


def _static_rows(
    static: npt.NDArray[np.float32],
    inverse: InverseMap | None,
    camera_size: tuple[int, int],
    width: int,
    y0: int,
    y1: int,
    margin: float,
) -> npt.NDArray[np.float32]:
    """相机静止残差（相机坐标的粗网格 ``(gh, gw, 3)``）在输出 ``[y0, y1)`` 行的值。

    原相机视角下逐像素对应；全景视角下按地景坐标重投影，相机画面外为 0，并在画面边缘
    ``margin`` 像素内渐隐，避免在相机画幅边界留下台阶。
    """
    gh, gw = static.shape[:2]
    cam_w, cam_h = camera_size
    if inverse is None:
        xs = np.arange(width, dtype=np.float64)
        ys = np.arange(y0, y1, dtype=np.float64)
        mx, my = np.meshgrid(xs, ys)
        weight = np.ones(mx.shape, dtype=np.float32)
    else:
        rx, ry = inverse.rows(y0, y1)
        mx, my = rx.astype(np.float64), ry.astype(np.float64)
        weight = edge_weight(mx, my, cam_w, cam_h, margin)
    sx = np.nan_to_num((mx + 0.5) * gw / cam_w - 0.5, nan=-10.0).astype(np.float32)
    sy = np.nan_to_num((my + 0.5) * gh / cam_h - 0.5, nan=-10.0).astype(np.float32)
    values = cv2.remap(static, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.asarray(values * weight[..., None], dtype=np.float32)


def _fill_frame(
    params: ComposeParams,
    inputs: Mapping[str, Artifact],
    view: PanoramaView | None,
    atlas: SkyAtlas | None,
    transforms: TransformSet,
    index: FrameIndex,
    proxies: ProxyFrames,
    gain: npt.NDArray[np.float32] | None,
    static: npt.NDArray[np.float32] | None,
    width: int,
) -> _Fill | None:
    """补齐来源：跟踪拍摄时为第一张地景帧，否则为显示时刻最近的对齐帧（原相机视角即基准帧）。"""
    if params.min_coverage <= 0:
        return None
    sources = {f.id: f for f in index.frames}
    aligned = {f.id: f for f in transforms.usable() if f.transform is not None}
    fill_id = transforms.reference
    if params.fill_source == "ground_frame":
        ground_input = get_optional_input(inputs, "ground_frames", GroundFramesInput)
        if ground_input is not None and ground_input.frames:
            fill_id = ground_input.frames[0]
    elif view is not None and not view.native and atlas is not None:
        times = {m.id: m.time_s for m in atlas.frames}
        candidates = [i for i in aligned if i in times]
        if candidates:
            fill_id = min(candidates, key=lambda i: abs(times[i] - view.time_s))
    if fill_id not in sources:
        return None
    spec = aligned.get(fill_id)
    if spec is None or spec.transform is None:
        transform: Transform | None = None
    elif view is not None:
        transform = view.sky_transform(spec.transform, transforms.camera)
    else:
        transform = spec.transform.to_core(transforms.camera)
    if transform is None:
        if view is not None and not view.native:
            return None
        transform = _Identity()
    offset = None
    if atlas is not None:
        i = atlas.frame_index().get(fill_id)
        field = None if i is None else atlas.background(i)
        gh, gw = gain.shape if gain is not None else (transforms.height // 8, transforms.width // 8)
        if field is not None:
            offset = field.image(gw, gh)
        if static is not None and static.shape[:2] == (gh, gw):
            offset = static if offset is None else offset + static
    return _Fill(fill_id, Path(sources[fill_id].source), transform, width, gain, offset, proxies)


class _Identity:
    def from_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)

    def to_reference(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
