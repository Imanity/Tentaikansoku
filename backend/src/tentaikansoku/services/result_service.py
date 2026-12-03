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
from tentaikansoku.pipeline.meteors import MeteorLayer
from tentaikansoku.pipeline.operators.export import ExportFiles
from tentaikansoku.services.artifact_reader import ArtifactReader
from tentaikansoku.services.errors import NotFoundError
from tentaikansoku.services.models import (
    ExportFileInfo,
    ResultImage,
    ResultLayerName,
    ResultMeteor,
    ResultsInfo,
)
from tentaikansoku.services.project_service import OpenProject

TILE_SIZE = 256
_STRIP_ROWS = 512
_PREVIEW_SAMPLE = 2048
_JPEG_QUALITY = 88
_MARKER = "image.dzi"  # 最后写入，作为瓦片生成完成的标志
_TILES_VERSION = 2  # 瓦片的显示方式（拉伸等）改变时递增，旧瓦片自然失效


class ResultService:
    def __init__(self, reader: ArtifactReader) -> None:
        self._reader = reader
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
