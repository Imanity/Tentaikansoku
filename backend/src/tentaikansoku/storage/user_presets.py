"""用户自定义预设（CFG-04），存于用户数据目录 user_presets.json。

预设是一组跨步骤的参数覆盖，绑定到一个管线模板。项目选用用户预设时，参数会复制一份进
project.json（见 ``ProjectFile.preset_params``），删除预设或换一台电脑打开项目都不受影响。
"""

from __future__ import annotations

import json
import secrets
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, TypeAdapter

USER_PRESET_PREFIX = "user_"
MAX_USER_PRESETS = 200


class UserPresetEntry(BaseModel):
    id: str
    template: str
    title: str
    description: str = ""
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    created_at: datetime


_ENTRIES = TypeAdapter(list[UserPresetEntry])


def new_preset_id() -> str:
    return f"{USER_PRESET_PREFIX}{secrets.token_hex(6)}"


def is_user_preset(preset_id: str) -> bool:
    return preset_id.startswith(USER_PRESET_PREFIX)


class UserPresets:
    def __init__(self, data_dir: Path) -> None:
        self._file = data_dir / "user_presets.json"
        self._lock = threading.Lock()

    def entries(self) -> list[UserPresetEntry]:
        with self._lock:
            return self._read()

    def get(self, preset_id: str) -> UserPresetEntry | None:
        return next((e for e in self.entries() if e.id == preset_id), None)

    def add(
        self, template: str, title: str, description: str, params: dict[str, dict[str, Any]]
    ) -> UserPresetEntry:
        entry = UserPresetEntry(
            id=new_preset_id(),
            template=template,
            title=title,
            description=description,
            params=params,
            created_at=datetime.now(UTC),
        )
        with self._lock:
            entries = self._read()
            if len(entries) >= MAX_USER_PRESETS:
                raise ValueError(f"自定义预设最多 {MAX_USER_PRESETS} 个")
            self._write([*entries, entry])
        return entry

    def remove(self, preset_id: str) -> bool:
        with self._lock:
            entries = self._read()
            kept = [e for e in entries if e.id != preset_id]
            if len(kept) == len(entries):
                return False
            self._write(kept)
            return True

    def _read(self) -> list[UserPresetEntry]:
        if not self._file.is_file():
            return []
        try:
            return _ENTRIES.validate_json(self._file.read_bytes())
        except (OSError, ValueError):
            return []  # 损坏的文件不应阻止启动

    def _write(self, entries: list[UserPresetEntry]) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._file.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(_ENTRIES.dump_python(entries, mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(self._file)
