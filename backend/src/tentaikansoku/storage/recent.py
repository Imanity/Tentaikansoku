"""最近项目列表（存于用户数据目录 recent.json）。"""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

MAX_RECENT = 20


class RecentEntry(BaseModel):
    path: str
    name: str
    opened_at: datetime


_ENTRIES = TypeAdapter(list[RecentEntry])


class RecentProjects:
    def __init__(self, data_dir: Path) -> None:
        self._file = data_dir / "recent.json"
        self._lock = threading.Lock()

    def entries(self) -> list[RecentEntry]:
        with self._lock:
            return self._read()

    def add(self, path: Path, name: str) -> None:
        key = os.path.normcase(str(path))
        with self._lock:
            entries = [e for e in self._read() if os.path.normcase(e.path) != key]
            entries.insert(0, RecentEntry(path=str(path), name=name, opened_at=datetime.now(UTC)))
            self._write(entries[:MAX_RECENT])

    def remove(self, path: Path) -> None:
        key = os.path.normcase(str(path))
        with self._lock:
            self._write([e for e in self._read() if os.path.normcase(e.path) != key])

    def _read(self) -> list[RecentEntry]:
        if not self._file.is_file():
            return []
        try:
            return _ENTRIES.validate_json(self._file.read_bytes())
        except (OSError, ValueError):
            return []  # 损坏的列表不应阻止启动

    def _write(self, entries: list[RecentEntry]) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._file.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(_ENTRIES.dump_python(entries, mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(self._file)
