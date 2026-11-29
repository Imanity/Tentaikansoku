"""project.json：人可读、可 diff 的项目定义。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

FORMAT_VERSION = 1


class ProjectFileError(ValueError):
    """project.json 无法读取或版本不兼容。"""


class SourceEntry(BaseModel):
    """一个源文件。``size`` / ``mtime_ns`` 在添加时记录，参与缓存键，用于发现文件变化。"""

    path: str
    size: int
    mtime_ns: int


class FrameSelection(BaseModel):
    """结构化用户输入（AGENTS.md §11）：剔除的帧与指定的基准帧（帧 ID）。"""

    excluded: list[str] = Field(default_factory=list)
    reference: str | None = None


class ProjectFile(BaseModel):
    format_version: int = FORMAT_VERSION
    id: str
    name: str
    created_at: datetime
    template: str
    params: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="步骤 ID → 与默认值不同的参数（覆盖项）"
    )
    sources: list[SourceEntry] = Field(
        default_factory=list, description="源文件（只读引用，按文件名排序）"
    )
    selection: FrameSelection = Field(
        default_factory=lambda: FrameSelection(), description="用户对帧的人工选择"
    )

    def save(self, path: Path) -> None:
        """原子写入：先写临时文件再替换。"""
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> ProjectFile:
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ProjectFileError(f"无法读取项目文件：{path}") from exc
        project = cls.model_validate_json(raw)
        if project.format_version > FORMAT_VERSION:
            raise ProjectFileError(
                f"项目格式版本 {project.format_version} 高于本程序支持的 "
                f"{FORMAT_VERSION}，请升级程序"
            )
        # 未来在此按 format_version 逐级迁移
        return project
