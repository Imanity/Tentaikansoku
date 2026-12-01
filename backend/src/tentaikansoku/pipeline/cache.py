"""内容寻址产物缓存（ADR-0003）。

缓存键 = hash(算子 id, 算子 version, 规范化参数, 输入产物引用, 分辨率级别)。
产物目录结构::

    <root>/<key>/manifest.json   # 提交完成的标志，最后写入
    <root>/<key>/...             # 数据文件
    <root>/.tmp/<key>-<随机>/     # 运行中的工作目录，成功后整体改名为 <root>/<key>
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tentaikansoku.pipeline.artifacts import Artifact, artifact_type
from tentaikansoku.pipeline.operator import Scale

MANIFEST = "manifest.json"
MANIFEST_VERSION = 1
KEY_LENGTH = 32


def canonical_json(value: Any) -> str:
    """稳定的 JSON 序列化：键排序、无多余空白。"""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_cache_key(
    *,
    op_id: str,
    op_version: int,
    params: Mapping[str, Any],
    inputs: Mapping[str, str],
    scale: Scale,
) -> str:
    """计算缓存键。``inputs`` 为 输入名 → 上游产物引用（``<上游键>/<输出名>``）。"""
    payload = {"op": op_id, "v": op_version, "params": params, "inputs": inputs, "scale": scale}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:KEY_LENGTH]


def content_hash(value: Any) -> str:
    """任意可 JSON 序列化值的内容哈希（与缓存键同长度）。"""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()[:KEY_LENGTH]


def output_ref(key: str, output: str) -> str:
    """上游输出产物的引用字符串，参与下游缓存键计算。"""
    return f"{key}/{output}"


def directory_size(path: Path) -> int:
    """目录下所有文件的字节数（不存在时为 0）。"""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return total


class ArtifactCache:
    """项目内的产物缓存目录。"""

    def __init__(self, root: Path) -> None:
        self.root = root

    def dir_of(self, key: str) -> Path:
        return self.root / key

    def has(self, key: str) -> bool:
        return (self.dir_of(key) / MANIFEST).is_file()

    def new_workdir(self, key: str) -> Path:
        workdir = self.root / ".tmp" / f"{key}-{uuid.uuid4().hex[:8]}"
        workdir.mkdir(parents=True)
        return workdir

    def discard(self, workdir: Path) -> None:
        shutil.rmtree(workdir, ignore_errors=True)

    def purge_workdirs(self) -> int:
        """删除残留的工作目录（程序异常退出时未提交的产物），返回释放的字节数。

        只能在没有任务运行时调用。正式产物目录是提交时整体改名而来的，不受影响。
        """
        tmp = self.root / ".tmp"
        if not tmp.is_dir():
            return 0
        freed = directory_size(tmp)
        shutil.rmtree(tmp, ignore_errors=True)
        return freed

    def commit(self, key: str, workdir: Path, outputs: Mapping[str, Artifact]) -> None:
        """写入 manifest 并把工作目录原子地改名为正式产物目录（已存在则替换）。"""
        manifest = {
            "version": MANIFEST_VERSION,
            "outputs": {
                name: {"kind": art.kind, "data": art.model_dump(mode="json")}
                for name, art in outputs.items()
            },
        }
        (workdir / MANIFEST).write_text(canonical_json(manifest), encoding="utf-8")
        target = self.dir_of(key)
        if target.exists():
            shutil.rmtree(target)
        workdir.rename(target)

    def load(self, key: str) -> dict[str, Artifact]:
        """读取产物并绑定目录。"""
        root = self.dir_of(key)
        manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
        result: dict[str, Artifact] = {}
        for name, entry in manifest["outputs"].items():
            cls = artifact_type(entry["kind"])
            result[name] = cls.model_validate(entry["data"]).bind(root)
        return result
