"""产物（Artifact）：算子的有类型输出。

产物 = 小体积元数据（模型字段，序列化进缓存目录的 ``manifest.json``）
+ 同目录下的数据文件。字段中引用的文件一律使用**相对产物目录**的路径，
通过 :meth:`Artifact.path` 解析。
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Self

from pydantic import BaseModel, PrivateAttr

_ARTIFACT_TYPES: dict[str, type[Artifact]] = {}


class Artifact(BaseModel):
    """所有产物的基类。子类必须设置唯一的 ``kind`` 并用 :func:`register_artifact` 注册。"""

    kind: ClassVar[str] = "artifact"
    _root: Path | None = PrivateAttr(default=None)

    def bind(self, root: Path) -> Self:
        """绑定产物目录，之后才能用 :meth:`path` 解析文件。"""
        self._root = root
        return self

    def path(self, rel: str) -> Path:
        """把相对路径解析为产物目录下的绝对路径。"""
        if self._root is None:
            raise RuntimeError(f"产物 {self.kind} 尚未绑定目录")
        return self._root / rel


def register_artifact[A: type[Artifact]](cls: A) -> A:
    """类装饰器：按 ``kind`` 注册产物类型，供缓存反序列化使用。"""
    existing = _ARTIFACT_TYPES.get(cls.kind)
    if existing is not None and existing is not cls:
        raise ValueError(f"产物类型 kind 重复：{cls.kind}")
    _ARTIFACT_TYPES[cls.kind] = cls
    return cls


def artifact_type(kind: str) -> type[Artifact]:
    """按 ``kind`` 查找已注册的产物类型。"""
    try:
        return _ARTIFACT_TYPES[kind]
    except KeyError:
        raise KeyError(f"未注册的产物类型：{kind}") from None


@register_artifact
class ImageLayer(Artifact):
    """单张线性图像（``.npy``，float32，(H, W) 或 (H, W, C)）。"""

    kind: ClassVar[str] = "image_layer"
    file: str
    width: int
    height: int
    channels: int
