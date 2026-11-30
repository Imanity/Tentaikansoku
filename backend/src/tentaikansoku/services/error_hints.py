"""步骤失败时给用户的建议（VIS-07：出了什么问题 + 可能原因 + 建议操作）。

执行器把异常记录为 ``"<异常类名>: <消息>"``，这里按类名（及少数消息特征）给出建议，
与具体算子无关，因此无需为建议另建持久化字段。
"""

from __future__ import annotations

_BY_TYPE: dict[str, str] = {
    "DecodeError": "有源文件无法解码（损坏、截断或读取失败）。在日志中找到出错的文件，"
    "剔除该帧或换一个文件夹后重试。",
    "UnsupportedFormatError": "有文件的格式或机型不受支持。新机型的 RAW 可以先用厂商软件导出为 "
    "DNG / TIFF 再导入。",
    "InvalidInputError": "输入数据不符合处理要求（如照片尺寸不一致、帧数不足）。检查文件夹里是否"
    "混入了其他相机或其他尺寸的照片。",
    "MemoryError": "内存不足。在设置中调低内存上限或并行度（TKS_MEMORY_LIMIT_GB / "
    "TKS_MAX_WORKERS），或减少帧数后重试。",
    "_ArrayMemoryError": "内存不足。在设置中调低内存上限或并行度（TKS_MEMORY_LIMIT_GB / "
    "TKS_MAX_WORKERS），或减少帧数后重试。",
    "FileNotFoundError": "找不到文件：源文件可能被移动、改名或删除。请重新选择照片文件夹。",
    "PermissionError": "没有读写权限：确认项目目录可写、源文件没有被其他程序占用。",
    "BrokenProcessPool": "计算进程意外退出（常见原因是内存不足）。调低内存上限或并行度后重试。",
}
_DISK_FULL = "磁盘空间不足：堆栈需要较多临时空间，请清理项目所在的磁盘后重试。"


def error_hint(error: str | None) -> str | None:
    """由 ``"<异常类名>: <消息>"`` 形式的错误给出建议；没有对应建议时返回 None。"""
    if not error:
        return None
    name, _, message = error.partition(":")
    if "No space left" in message or "Errno 28" in message or "磁盘空间不足" in message:
        return _DISK_FULL
    return _BY_TYPE.get(name.strip())
