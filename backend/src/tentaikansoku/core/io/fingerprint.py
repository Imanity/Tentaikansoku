"""源文件指纹（帧 ID）。

帧 ID 与路径无关：文件移动、改名后仍能对应到同一帧。为避免每次导入都把几十 MB 的 RAW
完整读一遍，采用**采样内容哈希**：BLAKE2b(文件大小 ‖ 开头 1 MiB ‖ 结尾 1 MiB ‖ 中间均匀 4 段
各 64 KiB)，取前 16 位十六进制。相机文件头含拍摄时间、序列号等，且传感器数据逐张不同，
采样已足以区分；同一文件的副本得到同一 ID（会被当作重复帧跳过）。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from tentaikansoku.core.errors import DecodeError

ID_LENGTH = 16
_EDGE = 1 << 20
_SAMPLE = 64 << 10
_MIDDLE_SAMPLES = 4


def file_fingerprint(path: Path) -> str:
    """计算帧 ID（16 位小写十六进制）。

    Raises:
        DecodeError: 文件无法读取。
    """
    h = hashlib.blake2b(digest_size=ID_LENGTH // 2)
    try:
        size = path.stat().st_size
        h.update(size.to_bytes(8, "little"))
        with path.open("rb") as fh:
            if size <= 2 * _EDGE + _MIDDLE_SAMPLES * _SAMPLE:
                h.update(fh.read())
            else:
                h.update(fh.read(_EDGE))
                span = size - 2 * _EDGE - _SAMPLE
                for i in range(1, _MIDDLE_SAMPLES + 1):
                    fh.seek(_EDGE + span * i // (_MIDDLE_SAMPLES + 1))
                    h.update(fh.read(_SAMPLE))
                fh.seek(size - _EDGE)
                h.update(fh.read(_EDGE))
    except OSError as exc:
        raise DecodeError(f"无法读取文件：{path.name}：{exc}") from exc
    return h.hexdigest()
