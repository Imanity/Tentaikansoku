"""ingest：扫描源文件，读取 EXIF 与内嵌缩略图，计算帧 ID（algorithms.md §0.3）。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, Field

from tentaikansoku.core.errors import DecodeError, UnsupportedFormatError
from tentaikansoku.core.io import probe_source
from tentaikansoku.core.io.encode import write_jpeg
from tentaikansoku.core.io.fingerprint import file_fingerprint
from tentaikansoku.pipeline import workers
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import (
    FrameIndex,
    FrameInfo,
    FrameMetadata,
    SkippedSource,
    SourceList,
)
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input


class IngestParams(BaseModel):
    thumbnail_size: int = Field(
        400,
        ge=128,
        le=1024,
        title="缩略图尺寸",
        description="帧列表缩略图的长边像素数。RAW 取内嵌预览图缩放得到，不解码像素。",
    )


def _ingest_one(path: str, *, out_dir: str, thumbnail_size: int) -> FrameInfo | SkippedSource:
    """计算进程中执行：探测一个源文件，写出缩略图。``index`` 由主进程排序后填写。"""
    source = Path(path)
    try:
        frame_id = file_fingerprint(source)
        probe = probe_source(source, thumbnail_size=thumbnail_size)
    except (UnsupportedFormatError, DecodeError) as exc:
        workers.log("warning", "跳过无法导入的文件", file=source.name, reason=str(exc))
        return SkippedSource(path=path, reason=str(exc))
    thumbnail = None
    if probe.thumbnail is not None:
        thumbnail = f"thumbs/{frame_id}.jpg"
        write_jpeg(Path(out_dir) / thumbnail, probe.thumbnail, quality=85)
    else:
        workers.log("info", "没有内嵌预览图", file=source.name)
    return FrameInfo(
        id=frame_id,
        index=-1,
        source=path,
        kind=probe.kind,
        width=probe.width,
        height=probe.height,
        metadata=FrameMetadata.from_core(probe.metadata),
        thumbnail=thumbnail,
    )


def _capture_order(frame: FrameInfo) -> tuple[str, str]:
    meta = frame.metadata
    return (meta.captured_utc or meta.captured_local or "", Path(frame.source).name.lower())


class IngestOperator(Operator[IngestParams]):
    id: ClassVar[str] = "ingest"
    version: ClassVar[int] = 1
    title: ClassVar[str] = "导入"
    description: ClassVar[str] = (
        "扫描源文件：读取拍摄信息（EXIF）、取内嵌缩略图、计算帧 ID，并按拍摄时间排序。"
        "无法识别的文件会被跳过并记录原因；同一文件的重复副本只保留一份。"
    )
    params_model = IngestParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {"sources": SourceList}
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {"frames": FrameIndex}

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: IngestParams
    ) -> Mapping[str, Artifact]:
        sources = get_input(inputs, "sources", SourceList)
        if not sources.files:
            raise ValueError("尚未添加源文件")
        ctx.log.info("开始导入", files=len(sources.files))
        results = ctx.map(
            _ingest_one,
            [f.path for f in sources.files],
            label="读取文件信息",
            out_dir=str(ctx.workdir),
            thumbnail_size=params.thumbnail_size,
        )

        skipped = [r for r in results if isinstance(r, SkippedSource)]
        frames: list[FrameInfo] = []
        seen: dict[str, str] = {}
        for result in results:
            if not isinstance(result, FrameInfo):
                continue
            if result.id in seen:
                reason = f"与 {Path(seen[result.id]).name} 内容相同"
                ctx.log.warning("跳过重复文件", file=Path(result.source).name, reason=reason)
                skipped.append(SkippedSource(path=result.source, reason=reason))
                continue
            seen[result.id] = result.source
            frames.append(result)
        if not frames:
            raise ValueError(f"没有可导入的帧（{len(skipped)} 个文件被跳过）")

        frames.sort(key=_capture_order)
        ordered = [f.model_copy(update={"index": i}) for i, f in enumerate(frames)]
        ctx.metric("frame_count", len(ordered))
        ctx.metric("skipped_count", len(skipped))
        ctx.log.info("导入完成", frames=len(ordered), skipped=len(skipped))
        return {"frames": FrameIndex(frames=ordered, skipped=skipped)}
