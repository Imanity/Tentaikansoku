"""本地文件浏览（只读）。浏览器拿不到真实路径，文件选择由后端完成（ADR-0002）。"""

from __future__ import annotations

import os
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from tentaikansoku.core.io import source_kind
from tentaikansoku.services.errors import InvalidRequestError, NotFoundError
from tentaikansoku.storage.layout import PROJECT_SUFFIX


class FsRoot(BaseModel):
    name: str
    path: str


class FsEntry(BaseModel):
    name: str
    path: str
    is_dir: bool
    is_project: bool
    size: int | None = None
    modified: datetime | None = None


class FsListing(BaseModel):
    path: str
    parent: str | None
    entries: list[FsEntry]
    photo_count: int = Field(0, description="本目录中可导入的照片数（不受 dirs_only 影响）")
    raw_count: int = Field(0, description="其中 RAW 的数量")


def list_roots() -> list[FsRoot]:
    """常用起点：用户主目录 + 各盘符（Windows）或根目录。"""
    roots = [FsRoot(name="主目录", path=str(Path.home()))]
    if sys.platform == "win32":
        roots.extend(FsRoot(name=d.rstrip("\\"), path=d) for d in os.listdrives())
    else:
        roots.append(FsRoot(name="/", path="/"))
    return roots


def _is_hidden(entry: os.DirEntry[str], st: os.stat_result) -> bool:
    if entry.name.startswith("."):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_HIDDEN", 0))


def list_dir(
    path: str,
    *,
    dirs_only: bool = False,
    extensions: set[str] | None = None,
    show_hidden: bool = False,
) -> FsListing:
    """列出目录内容：目录在前，按名称排序。``extensions`` 为小写、带点的扩展名集合。"""
    folder = Path(path).expanduser()
    if not folder.is_absolute():
        raise InvalidRequestError(f"需要绝对路径：{path}", message_key="errors.path_not_absolute")
    if not folder.is_dir():
        raise NotFoundError(
            f"目录不存在：{folder}", message_key="errors.directory_not_found", params={"path": path}
        )
    entries: list[FsEntry] = []
    photos = raws = 0
    try:
        scanner = os.scandir(folder)
    except PermissionError as exc:
        raise InvalidRequestError(
            f"无权访问：{folder}", message_key="errors.permission_denied", params={"path": path}
        ) from exc
    with scanner:
        for entry in scanner:
            try:
                st = entry.stat()
                is_dir = entry.is_dir()
            except OSError:
                continue
            if not show_hidden and _is_hidden(entry, st):
                continue
            if not is_dir:
                kind = source_kind(Path(entry.name))
                photos += kind is not None
                raws += kind == "raw"
                if dirs_only:
                    continue
                if extensions is not None and Path(entry.name).suffix.lower() not in extensions:
                    continue
            entries.append(
                FsEntry(
                    name=entry.name,
                    path=entry.path,
                    is_dir=is_dir,
                    is_project=is_dir and entry.name.lower().endswith(PROJECT_SUFFIX),
                    size=None if is_dir else st.st_size,
                    modified=datetime.fromtimestamp(st.st_mtime, tz=UTC),
                )
            )
    entries.sort(key=lambda e: (not e.is_dir, e.name.casefold()))
    parent = folder.parent
    return FsListing(
        path=str(folder),
        parent=None if parent == folder else str(parent),
        entries=entries,
        photo_count=photos,
        raw_count=raws,
    )
