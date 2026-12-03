"""compose：天空 + 地景合成（algorithms.md §10.1）。

``out = sky' · m + ground · (1 − m)``，``m`` 为（向天空一侧内缩后的）软蒙版：

- **防亮边**：蒙版边缘向天空一侧内缩几个像素，过渡带落在地景上，避免天空堆栈中残留的
  地平线亮边透出来；
- **覆盖次数补偿**：地平线附近的天空在部分帧里被地景遮挡，堆栈覆盖次数低、噪声大甚至为空；
  覆盖不足处按比例用基准帧（该处一定是天空）的原始数据补齐。

按行条带处理，内存与画面高度无关。
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.io import load_linear_u16
from tentaikansoku.core.segment import erode_sky_fractional, mask_rows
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
from tentaikansoku.pipeline.segmentation import SkyMask
from tentaikansoku.pipeline.stacking import StackCoverage

_STRIP_ROWS = 256
_PREVIEW_LONG_EDGE = 2048
_HORIZON_CROP = 400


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
        description="天空堆栈中参与帧数低于该比例的位置，按比例用基准帧补齐（地平线附近常见）。"
        "0 表示不补齐。",
        json_schema_extra={"x-ui": {"widget": "slider", "step": 0.05}},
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


class ComposeOperator(Operator[ComposeParams]):
    id: ClassVar[str] = "compose"
    version: ClassVar[int] = 4  # 亚像素内缩不再被代理分辨率向上取整
    title: ClassVar[str] = "天地合成"
    description: ClassVar[str] = (
        "按天空蒙版把天空堆栈与地景堆栈合成为一张图；地平线处内缩防亮边，"
        "天空覆盖不足处用基准帧补齐。"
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
    }
    optional_inputs: ClassVar[frozenset[str]] = frozenset({"ground_frames"})
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer}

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

        sky = np.load(sky_layer.path(sky_layer.file), mmap_mode="r")
        coverage = np.load(coverage_layer.path(coverage_layer.file), mmap_mode="r")
        ground = np.load(ground_layer.path(ground_layer.file), mmap_mode="r")
        height, width = sky.shape[:2]
        out_path = ctx.workdir / "result.npy"
        out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=sky.shape)
        result = ImageLayer(file="result.npy", width=width, height=height, channels=3)

        if not mask_art.has_ground:
            out[:] = sky
            out.flush()
            ctx.log.info("没有地景，结果即天空堆栈")
            ctx.preview("result", auto_stretch(downscale(np.asarray(out), _PREVIEW_LONG_EDGE)))
            return {"image": result}

        mask = mask_art.load()
        shift_full = params.edge_shift_px or max(1.0, width / 2000)
        shift_mask_px = shift_full * mask_art.mask_width / width
        mask_eff = erode_sky_fractional(mask, shift_mask_px)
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
        )

        reference: npt.NDArray[np.uint16] | None = None
        filled = 0
        sources = {f.id: f.source for f in index.frames}
        fill_id = transforms.reference
        if params.fill_source == "ground_frame":
            ground_input = get_optional_input(inputs, "ground_frames", GroundFramesInput)
            if ground_input is not None and ground_input.frames:
                fill_id = ground_input.frames[0]
        for y0 in range(0, height, _STRIP_ROWS):
            ctx.check_cancelled()
            y1 = min(height, y0 + _STRIP_ROWS)
            m = mask_rows(mask_eff, width, height, y0, y1)[..., None]
            sky_strip = np.asarray(sky[y0:y1], dtype=np.float32)
            if min_cov > 0:
                cov = np.asarray(coverage[y0:y1], dtype=np.float32)[..., None]
                need = (cov < min_cov) & (m > 0.0)
                if need.any():
                    if reference is None:  # 只有确实需要补齐时才解码基准帧
                        reference = load_linear_u16(
                            Path(sources[fill_id]),
                            white_balance=proxies.settings.white_balance,
                            hot_pixels=proxies.hot_pixel_map(),
                            calibration=proxies.calibration_frames(),
                        )
                    ref_strip = reference[y0:y1].astype(np.float32) / np.float32(65535.0)
                    weight = np.where(need, 1.0 - cov / min_cov, 0.0).astype(np.float32)
                    sky_strip = sky_strip * (1.0 - weight) + ref_strip * weight
                    filled += int(need.sum())
            ground_strip = np.asarray(ground[y0:y1], dtype=np.float32)
            out[y0:y1] = sky_strip * m + ground_strip * (1.0 - m)
            ctx.progress(y1, height, "合成")
        out.flush()

        image = np.asarray(out)
        ctx.preview("result", auto_stretch(downscale(image, _PREVIEW_LONG_EDGE)))
        ctx.preview("corners", corner_inspector(image))
        horizon = _horizon_inspector(image, mask, height)
        if horizon is not None:
            ctx.preview("horizon", horizon)
        fill_fraction = filled / max(1, width * height)
        ctx.metric("fill_fraction", fill_fraction)
        ctx.log.info("合成完成", filled_fraction=round(fill_fraction, 5))
        return {"image": result}
