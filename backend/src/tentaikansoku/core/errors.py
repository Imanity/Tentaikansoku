"""领域异常。pipeline 层会把它们转换为步骤失败事件。"""


class TentaikansokuError(Exception):
    """所有领域异常的基类。"""


class InvalidInputError(TentaikansokuError):
    """输入数据不符合算法要求（形状、类型、取值范围等）。"""
