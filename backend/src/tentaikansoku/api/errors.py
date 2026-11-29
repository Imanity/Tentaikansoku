"""统一错误响应：``{"error": {code, message_key, params, detail}}``。"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from tentaikansoku.services.errors import (
    ConflictError,
    InvalidRequestError,
    NotFoundError,
    ServiceError,
)

_STATUS: dict[type[ServiceError], int] = {
    NotFoundError: 404,
    ConflictError: 409,
    InvalidRequestError: 400,
}


class ErrorBody(BaseModel):
    code: str
    message_key: str
    params: dict[str, Any]
    detail: str


class ErrorResponse(BaseModel):
    error: ErrorBody


def _status_of(exc: ServiceError) -> int:
    for cls in type(exc).__mro__:
        if cls in _STATUS:
            return _STATUS[cls]
    return 400


async def _service_error_handler(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ServiceError)
    body = ErrorResponse(
        error=ErrorBody(
            code=exc.code, message_key=exc.message_key, params=exc.params, detail=exc.message
        )
    )
    return JSONResponse(status_code=_status_of(exc), content=jsonable_encoder(body))


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ServiceError, _service_error_handler)


ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "请求不合法"},
    404: {"model": ErrorResponse, "description": "资源不存在"},
    409: {"model": ErrorResponse, "description": "状态冲突"},
}
