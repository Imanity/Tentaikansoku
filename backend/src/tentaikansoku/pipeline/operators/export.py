"""export v0：把结果图写成 16-bit TIFF / JPEG（algorithms.md §11）。

文件写入产物目录，通过 API 下载（``/projects/{pid}/exports``）。EXIF 与 ICC 写入在后续版本加入。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from tentaikansoku.core.display import auto_stretch_float
from tentaikansoku.core.io.encode import write_jpeg
from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer, register_artifact
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input

TiffMode = Literal["linear", "stretched"]


class ExportedFile(BaseModel):
    name: str
    format: Literal["tiff16", "jpeg"]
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


class ExportOperator(Operator[ExportParams]):
    id: ClassVar[str] = "export"
    version: ClassVar[int] = 1
    title: ClassVar[str] = "导出"
    description: ClassVar[str] = "把结果写成 16-bit TIFF（线性或拉伸）与 JPEG。"
    params_model = ExportParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {"image": ImageLayer}
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"files": ExportFiles}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: ExportParams
    ) -> Mapping[str, Artifact]:
        layer = get_input(inputs, "image", ImageLayer)
        if not (params.tiff16 or params.jpeg):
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
        if params.jpeg:
            data8 = (np.clip(stretched, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            write_jpeg(ctx.workdir / "result.jpg", data8, quality=params.jpeg_quality)
            size = (ctx.workdir / "result.jpg").stat().st_size
            files.append(ExportedFile(name="result.jpg", format="jpeg", size=size))
            ctx.log.info("已写出 JPEG", file="result.jpg")
        return {"files": ExportFiles(files=files)}
