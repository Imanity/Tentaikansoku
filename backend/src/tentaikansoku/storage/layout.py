"""项目目录布局（docs/architecture/overview.md §4.1）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_SUFFIX = ".tkproj"
PROJECT_FILE = "project.json"


@dataclass(frozen=True)
class ProjectLayout:
    root: Path

    @property
    def project_file(self) -> Path:
        return self.root / PROJECT_FILE

    @property
    def db_file(self) -> Path:
        return self.root / "project.db"

    @property
    def inputs_dir(self) -> Path:
        """用户输入的大体积部分（权威数据，不是缓存）。"""
        return self.root / "inputs"

    @property
    def cache_dir(self) -> Path:
        """可整体删除，只影响速度。"""
        return self.root / "cache"

    @property
    def artifacts_dir(self) -> Path:
        return self.cache_dir / "artifacts"

    @property
    def previews_dir(self) -> Path:
        return self.cache_dir / "previews"

    @property
    def tiles_dir(self) -> Path:
        return self.cache_dir / "tiles"

    @property
    def exports_dir(self) -> Path:
        return self.root / "exports"

    def create_dirs(self) -> None:
        for d in (self.inputs_dir, self.artifacts_dir, self.previews_dir, self.exports_dir):
            d.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def is_project_dir(path: Path) -> bool:
        return (path / PROJECT_FILE).is_file()
