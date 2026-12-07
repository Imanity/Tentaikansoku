"""export v0：把结果图写成 16-bit TIFF / JPEG（algorithms.md §11）。

文件写入产物目录，通过 API 下载（``/projects/{pid}/exports``）。EXIF 与 ICC 写入在后续版本加入。
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar, Literal

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from tentaikansoku.core.display import auto_stretch_float
from tentaikansoku.core.io.encode import write_jpeg
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer, register_artifact
from tentaikansoku.pipeline.meteors import MeteorLayer
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input

TiffMode = Literal["linear", "stretched"]


ExportFormat = Literal["tiff16", "jpeg", "png16", "layer_tiff16", "metadata"]


class ExportedFile(BaseModel):
    name: str
    format: ExportFormat
    size: int


@register_artifact
class ExportFiles(Artifact):
    kind: ClassVar[str] = "export_files"
    files: list[ExportedFile]


class ExportParams(BaseModel):
    tiff16: bool = Field(
        True,
        title="16-bit TIFF",
        description="无损 16-bit TIFF，适合在 Photoshop / Lightroom / PixInsight 中继续后期。",
        json_schema_extra={"x-ui": {"basic": True}},
    )
    tiff_mode: TiffMode = Field(
        "linear",
        title="TIFF 数据",
        description="linear：线性数据（后期软件中自行拉伸，保留最多信息）；stretched：自动拉伸后的结果。",
    )
    jpeg: bool = Field(
        True,
        title="JPEG",
        description="自动拉伸后的 8-bit JPEG，便于预览与分享。",
        json_schema_extra={"x-ui": {"basic": True}},
    )
    jpeg_quality: int = Field(
        92, ge=50, le=100, title="JPEG 质量", description="JPEG 压缩质量（50–100）。"
    )
    png16: bool = Field(
        False,
        title="16-bit PNG",
        description="无损 16-bit PNG（数据同 TIFF 的选择：线性或拉伸），部分软件更易打开。",
    )
    meteor_layer: bool = Field(
        False,
        title="流星图层",
        description="另存只含流星的 16-bit TIFF（RGBA，线性值，背景透明）。在 Photoshop 中以"
        "「线性减淡（添加）」叠加在不含流星的结果上，可单独调整流星亮度。",
    )


class ExportOperator(Operator[ExportParams]):
    id: ClassVar[str] = "export"
    version: ClassVar[int] = 3  # 流星独立图层使用逐颗亮度，与最终结果一致
    title: ClassVar[str] = "导出"
    description: ClassVar[str] = (
        "把结果写成 16-bit TIFF（线性或拉伸）、JPEG、16-bit PNG；可另存单独的流星图层。"
    )
    params_model = ExportParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer, "meteors": MeteorLayer}
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"files": ExportFiles}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: ExportParams
    ) -> Mapping[str, Artifact]:
        layer = get_input(inputs, "image", ImageLayer)
        meteors = get_input(inputs, "meteors", MeteorLayer)
        if not (params.tiff16 or params.jpeg or params.png16):
            raise ValueError("至少选择一种导出格式")
        image = np.asarray(np.load(layer.path(layer.file), mmap_mode="r"), dtype=np.float32)
        files: list[ExportedFile] = []
        stretched = (
            auto_stretch_float(image) if params.jpeg or params.tiff_mode == "stretched" else image
        )
        if params.tiff16:
            source = image if params.tiff_mode == "linear" else stretched
            data16 = (np.clip(source, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
            bgr = cv2.cvtColor(data16, cv2.COLOR_RGB2BGR) if data16.ndim == 3 else data16
            ok, buf = cv2.imencode(".tif", bgr)
            if not ok:
                raise RuntimeError("TIFF 编码失败")
            name = f"result_{params.tiff_mode}_16bit.tif"
            buf.tofile(ctx.workdir / name)
            files.append(ExportedFile(name=name, format="tiff16", size=int(buf.size)))
            ctx.log.info("已写出 TIFF", file=name)
        if params.png16:
            source = image if params.tiff_mode == "linear" else stretched
            data16 = (np.clip(source, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
            bgr = np.asarray(
                cv2.cvtColor(data16, cv2.COLOR_RGB2BGR) if data16.ndim == 3 else data16,
                dtype=np.uint16,
            )
            name = f"result_{params.tiff_mode}_16bit.png"
            files.append(_write(ctx.workdir / name, bgr, "png16"))
            ctx.log.info("已写出 PNG", file=name)
        if params.meteor_layer and meteors.patches:
            name = "meteors_linear_16bit.tif"
            files.append(
                _write(ctx.workdir / name, _meteor_rgba(meteors, image.shape), "layer_tiff16")
            )
            ctx.log.info("已写出流星图层", file=name, meteors=len(meteors.patches))
        if params.jpeg:
            data8 = (np.clip(stretched, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            write_jpeg(ctx.workdir / "result.jpg", data8, quality=params.jpeg_quality)
            size = (ctx.workdir / "result.jpg").stat().st_size
            files.append(ExportedFile(name="result.jpg", format="jpeg", size=size))
            ctx.log.info("已写出 JPEG", file="result.jpg")
        return {"files": ExportFiles(files=files)}


def _write(path: Path, data: npt.NDArray[np.uint16], fmt: ExportFormat) -> ExportedFile:
    ok, buf = cv2.imencode(path.suffix, data)
    if not ok:
        raise RuntimeError(f"编码失败：{path.name}")
    buf.tofile(path)
    return ExportedFile(name=path.name, format=fmt, size=int(buf.size))


def _meteor_rgba(meteors: MeteorLayer, shape: tuple[int, ...]) -> npt.NDArray[np.uint16]:
    """整幅流星图层：BGRA uint16，背景透明，颜色为线性值 × 贴回亮度。"""
    h, w = shape[:2]
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for p in meteors.patches:
        rgb[p.y : p.y + p.height, p.x : p.x + p.width] += np.float32(p.gain) * np.load(
            meteors.path(p.file)
        )
    rgb *= np.float32(meteors.gain)
    alpha = (rgb.max(axis=2) > 0).astype(np.float32)
    rgba = np.concatenate([rgb[..., ::-1], alpha[..., None]], axis=2)
    out: npt.NDArray[np.uint16] = (np.clip(rgba, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    return out
