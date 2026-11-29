from __future__ import annotations

from fastapi import APIRouter, Query

from tentaikansoku.api.errors import ERROR_RESPONSES
from tentaikansoku.services import fs_service
from tentaikansoku.services.fs_service import FsListing, FsRoot

router = APIRouter(prefix="/fs", tags=["fs"], responses=ERROR_RESPONSES)


@router.get("/roots", operation_id="listFsRoots")
def roots() -> list[FsRoot]:
    return fs_service.list_roots()


@router.get("/list", operation_id="listDir")
def list_dir(
    path: str,
    dirs_only: bool = False,
    show_hidden: bool = False,
    extensions: str | None = Query(None, description="逗号分隔的扩展名，如 .cr3,.nef"),
) -> FsListing:
    exts = None
    if extensions:
        exts = {
            e if e.startswith(".") else f".{e}"
            for e in (x.strip().lower() for x in extensions.split(","))
            if e
        }
    return fs_service.list_dir(path, dirs_only=dirs_only, extensions=exts, show_hidden=show_hidden)
