"""服务层异常。API 层负责映射为 HTTP 状态码；``message_key`` 由前端翻译。"""

from __future__ import annotations

from typing import Any, ClassVar


class ServiceError(Exception):
    code: ClassVar[str] = "service_error"

    def __init__(
        self,
        message: str,
        *,
        message_key: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.message_key = message_key or f"errors.{self.code}"
        self.params = params or {}


class NotFoundError(ServiceError):
    code: ClassVar[str] = "not_found"


class ConflictError(ServiceError):
    code: ClassVar[str] = "conflict"


class InvalidRequestError(ServiceError):
    code: ClassVar[str] = "invalid_request"
