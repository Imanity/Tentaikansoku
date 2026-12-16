"""结果：堆栈结果图（全分辨率 DZI 瓦片，懒生成）与导出文件。"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

import cv2
import numpy as np

from tentaikansoku.core.display import stretch_params
from tentaikansoku.core.tiles import dzi_xml, pyramid_tiles
from tentaikansoku.pipeline.artifacts import ImageLayer
from tentaikansoku.pipeline.graph import Graph, PipelineTemplate, StepSpec
from tentaikansoku.pipeline.halpha import HalphaEnhancement
from tentaikansoku.pipeline.meteors import MeteorLayer
from tentaikansoku.pipeline.operators.export import ExportFiles
from tentaikansoku.pipeline.operators.star_reduce import StarReduceParams
from tentaikansoku.pipeline.registry import build_default_registry
from tentaikansoku.pipeline.result_preview import (
    PreviewHalphaInput,
    PreviewImageInput,
    PreviewMaskInput,
    PreviewMeteorsInput,
    PreviewRegion,
    ResultDraftInput,
)
from tentaikansoku.pipeline.segmentation import SkyMask
from tentaikansoku.services.artifact_reader import ArtifactReader
from tentaikansoku.services.errors import ConflictError, InvalidRequestError, NotFoundError
from tentaikansoku.services.job_manager import JobManager
from tentaikansoku.services.meteor_service import CANDIDATE_ID
from tentaikansoku.services.models import (
    ExportFileInfo,
    ResultImage,
    ResultLayerName,
    ResultMeteor,
    ResultPreviewInfo,
    ResultPreviewJob,
    ResultsInfo,
    preview_url,
)
from tentaikansoku.services.project_service import OpenProject
from tentaikansoku.storage.project_file import MeteorEdit

TILE_SIZE = 256
_STRIP_ROWS = 512
_PREVIEW_SAMPLE = 2048
_JPEG_QUALITY = 88
_MARKER = "image.dzi"  # 最后写入，作为瓦片生成完成的标志
_TILES_VERSION = 2  # 瓦片的显示方式（拉伸等）改变时递增，旧瓦片自然失效


class ResultService:
    def __init__(self, reader: ArtifactReader, jobs: JobManager) -> None:
        self._reader = reader
        self._jobs = jobs
        self._locks: dict[tuple[str, str, str], threading.Lock] = {}
        self._guard = threading.Lock()

    def results(self, project: OpenProject) -> ResultsInfo:
        snap = self._reader.snapshot(project)
        info = ResultsInfo()
        layer_name: ResultLayerName
        for layer_name, operator_id in (
            ("compose", "meteor_paste"),
            ("sky", "stack_sky"),
            ("ground", "stack_ground"),
            ("halpha", "halpha_layer"),
        ):
            image = snap.resolve(operator_id, "image")
            if layer_name == "compose" and image.artifact is None:  # 没有流星贴回步骤的模板
                image = snap.resolve("compose", "image")
            if isinstance(image.artifact, ImageLayer) and image.key is not None:
                info.layers.append(
                    ResultImage(
                        layer=layer_name,
                        key=image.key,
                        width=image.artifact.width,
                        height=image.artifact.height,
                        # 版本号进入 URL：瓦片的显示方式变化后，浏览器不会继续用长期缓存的旧瓦片
                        dzi_url=f"/api/projects/{project.id}/images/{image.key}/image.dzi"
                        f"?v={_TILES_VERSION}",
                        fresh=image.fresh,
                    )
                )
        info.image = info.layers[0] if info.layers else None
        extracted = snap.resolve("meteor_extract", "layer")
        if isinstance(extracted.artifact, MeteorLayer):
            info.meteors_fresh = extracted.fresh
            info.meteors = [
                ResultMeteor(**p.model_dump(include={"candidate", "x", "y", "width", "height"}))
                for p in extracted.artifact.patches
            ]
        exports = snap.resolve("export", "files")
        if exports.artifact is None:
            exports = snap.resolve("halpha_export", "files")
        if isinstance(exports.artifact, ExportFiles) and exports.key is not None:
            info.exports = [
                ExportFileInfo(
                    name=f.name,
                    format=f.format,
                    size=f.size,
                    url=f"/api/projects/{project.id}/exports/{exports.key}/{f.name}",
                )
                for f in exports.artifact.files
            ]
            info.exports_fresh = exports.fresh
        return info

    def start_preview(
        self,
        project: OpenProject,
        *,
        edits: dict[str, MeteorEdit] | None,
        gain: float | None,
        strength: float | None,
        candidate: str | None,
        expected_key: str | None,
    ) -> ResultPreviewJob:
        """冻结当前缓存引用，提交独立代理图；不修改正式参数、审核或精修记录。"""
        snap = self._reader.snapshot(project)
        edits = dict(project.file.meteor_refinement) if edits is None else edits
        base = snap.resolve("gradient_remove", "image")
        mask = snap.resolve("panorama_view", "mask")  # 结果图（视角）坐标
        if mask.artifact is None:
            mask = snap.resolve("segment", "mask")
        meteors = snap.resolve("meteor_extract", "layer")
        saved = snap.resolve("meteor_paste", "image")
        if (
            not all(r.fresh and r.key is not None for r in (base, mask, meteors, saved))
            or not isinstance(base.artifact, ImageLayer)
            or not isinstance(saved.artifact, ImageLayer)
            or not isinstance(mask.artifact, SkyMask)
            or not isinstance(meteors.artifact, MeteorLayer)
            or (expected_key is not None and expected_key != saved.key)
        ):
            raise ConflictError(
                "预览依赖的结果已过期，请先更新正式结果",
                message_key="errors.result_preview_unavailable",
            )
        bad = next((key for key in edits if not CANDIDATE_ID.fullmatch(key)), None)
        if bad is not None:
            raise InvalidRequestError(
                "流星 ID 不合法", message_key="errors.invalid_meteor_id", params={"id": bad}
            )
        if candidate is not None and not any(
            p.candidate == candidate for p in meteors.artifact.patches
        ):
            raise NotFoundError("流星不在已提取集合中", message_key="errors.meteor_not_found")
        star_node = next(n for n in snap.graph.nodes.values() if n.operator.id == "star_reduce")
        paste_node = next(n for n in snap.graph.nodes.values() if n.operator.id == "meteor_paste")
        stars = StarReduceParams.model_validate(star_node.params.model_dump())
        if strength is not None:
            stars = stars.model_copy(update={"strength": strength})
        source_root = project.layout.artifacts_dir
        template = PipelineTemplate(
            id="result_preview",
            title="局部草稿预览",
            steps=[
                StepSpec(
                    id="result_stats",
                    operator="result_stats",
                    inputs={"image": "project.image", "mask": "project.mask"},
                ),
                StepSpec(
                    id="result_preview",
                    operator="result_preview",
                    inputs={
                        "image": "project.image",
                        "mask": "project.mask",
                        "before": "project.before",
                        "meteors": "project.meteors",
                        "draft": "project.draft",
                        "stats": "result_stats.stats",
                    },
                ),
            ],
        )
        graph = Graph.build(
            template,
            {
                "result_stats": stars.model_dump(include={"max_star_size", "threshold", "domain"}),
                "result_preview": {
                    "stars": stars.model_dump(),
                    "gain": getattr(paste_node.params, "gain", 1.0) if gain is None else gain,
                },
            },
            build_default_registry(),
            project_inputs={
                "image": PreviewImageInput(cache_key=base.key or "", image=base.artifact).bind(
                    source_root
                ),
                "mask": PreviewMaskInput(cache_key=mask.key or "", mask=mask.artifact).bind(
                    source_root
                ),
                "before": PreviewImageInput(cache_key=saved.key or "", image=saved.artifact).bind(
                    source_root
                ),
                "meteors": PreviewMeteorsInput(
                    cache_key=meteors.key or "", layer=meteors.artifact
                ).bind(source_root),
                "draft": ResultDraftInput(edits=edits, candidate=candidate),
            },
        )
        if project.file.halpha.active:
            ha = snap.resolve("halpha_layer", "enhancement")
            if not ha.fresh or ha.key is None or not isinstance(ha.artifact, HalphaEnhancement):
                raise ConflictError(
                    "Hα 图层已过期，请先重新合成", message_key="errors.result_preview_stale"
                )
            graph.project_inputs["halpha"] = PreviewHalphaInput(
                cache_key=ha.key, layer=ha.artifact, strength=project.file.halpha.strength
            ).bind(source_root)
            template.steps[-1].inputs["halpha"] = "project.halpha"
            graph = Graph.build(
                template,
                {n.id: n.params.model_dump() for n in graph.nodes.values()},
                build_default_registry(),
                graph.project_inputs,
            )
        key = graph.cache_keys("proxy")["result_preview"]
        job = self._jobs.submit_graph(project.id, graph, target="result_preview", scale="proxy")
        return ResultPreviewJob(job=job.info(), cache_key=key)

    def preview_info(self, project: OpenProject, key: str) -> ResultPreviewInfo:
        if not project.cache.has(key):
            raise NotFoundError("局部预览不存在", message_key="errors.not_found")
        region = self._reader.load(project, key).get("region")
        if not isinstance(region, PreviewRegion):
            raise NotFoundError("不是局部预览产物", message_key="errors.not_found")
        return ResultPreviewInfo(
            **region.model_dump(),
            before_url=preview_url(project.id, key, "before"),
            result_url=preview_url(project.id, key, "result"),
        )

    # ---------------------------------------------------------------- DZI
    def dzi(self, project: OpenProject, key: str, output: str) -> str:
        folder = self._ensure_tiles(project, key, output)
        return (folder / _MARKER).read_text(encoding="utf-8")

    def tile_file(
        self, project: OpenProject, key: str, output: str, level: int, col: int, row: int
    ) -> Path:
        folder = self._ensure_tiles(project, key, output)
        path = folder / f"{output}_files" / str(level) / f"{col}_{row}.jpg"
        if not path.is_file():
            raise NotFoundError(f"瓦片不存在：{level}/{col}_{row}", message_key="errors.not_found")
        return path

    def _ensure_tiles(self, project: OpenProject, key: str, output: str) -> Path:
        folder = project.layout.tiles_dir / f"{key}_{output}_v{_TILES_VERSION}"
        if (folder / _MARKER).is_file():
            return folder
        lock_id = (project.id, key, output)
        with self._guard:
            lock = self._locks.setdefault(lock_id, threading.Lock())
        with lock:  # 同一张图只生成一次；其余请求等待
            if not (folder / _MARKER).is_file():
                self._build_tiles(project, key, output, folder)
        return folder

    def _build_tiles(self, project: OpenProject, key: str, output: str, folder: Path) -> None:
        if not project.cache.has(key):
            raise NotFoundError(f"产物不存在：{key}", message_key="errors.not_found")
        layer = self._reader.load(project, key).get(output)
        if not isinstance(layer, ImageLayer) or layer.channels not in (1, 3):
            raise NotFoundError(f"不是可显示的图像：{output}", message_key="errors.not_found")
        data = np.load(layer.path(layer.file), mmap_mode="r")
        h, w = data.shape[:2]
        # 拉伸参数取自缩小图，再按条带应用到全图，避免一次性生成多份全尺寸临时数组
        step = max(1, max(h, w) // _PREVIEW_SAMPLE)
        params = stretch_params(
            np.asarray(data[::step, ::step], dtype=np.float32), ignore_zero=True
        )
        display = np.empty(data.shape, dtype=np.uint8)
        for y0 in range(0, h, _STRIP_ROWS):
            strip = np.asarray(data[y0 : y0 + _STRIP_ROWS], dtype=np.float32)
            display[y0 : y0 + _STRIP_ROWS] = (params.apply(strip) * 255.0 + 0.5).astype(np.uint8)
        if display.ndim == 3:
            display = np.ascontiguousarray(display[..., ::-1])  # RGB → BGR 供 OpenCV 编码

        tmp = folder.with_name(folder.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        for level, col, row, tile in pyramid_tiles(display, tile_size=TILE_SIZE):
            target = tmp / f"{output}_files" / str(level)
            target.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
            if ok:
                buf.tofile(target / f"{col}_{row}.jpg")
        (tmp / _MARKER).write_text(dzi_xml(w, h, tile_size=TILE_SIZE), encoding="utf-8")
        shutil.rmtree(folder, ignore_errors=True)
        tmp.rename(folder)

    # ---------------------------------------------------------------- 导出文件
    def export_file(self, project: OpenProject, key: str, name: str) -> Path:
        if project.cache.has(key):
            files = self._reader.load(project, key).get("files")
            if isinstance(files, ExportFiles) and name in {f.name for f in files.files}:
                return files.path(name)
        raise NotFoundError(f"导出文件不存在：{name}", message_key="errors.not_found")
