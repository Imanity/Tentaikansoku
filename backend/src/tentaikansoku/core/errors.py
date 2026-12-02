"""领域异常。pipeline 层会把它们转换为步骤失败事件。"""


class TentaikansokuError(Exception):
    """所有领域异常的基类。"""


class InvalidInputError(TentaikansokuError):
    """输入数据不符合算法要求（形状、类型、取值范围等）。"""


class UnsupportedFormatError(TentaikansokuError):
    """文件格式不受支持（扩展名未知，或解码库不认识该机型）。"""


class DecodeError(TentaikansokuError):
    """文件无法解码（损坏、截断或读取失败）。"""


class AccelerationUnavailableError(TentaikansokuError):
    """可选计算设备不可用，调用方可回退到 CPU。"""
