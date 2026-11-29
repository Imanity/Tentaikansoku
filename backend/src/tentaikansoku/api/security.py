"""本地服务防护（docs/architecture/overview.md §10）。

威胁：用户浏览器中的其他网页调用 localhost API（CSRF、DNS rebinding）。措施：

1. Host 头白名单（挡 DNS rebinding）；
2. Origin 头白名单（挡跨站请求）；
3. ``/api/*`` 需会话令牌：请求头 ``X-TKS-Token`` 或查询参数 ``token``
   （``<img>`` 与 WebSocket 无法自定义请求头，故允许查询参数）。
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Iterable
from urllib.parse import parse_qs

from starlette.types import ASGIApp, Receive, Scope, Send

TOKEN_HEADER = "x-tks-token"
TOKEN_QUERY = "token"


class LocalOnlyMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        token: str,
        allowed_hosts: Iterable[str],
        allowed_origins: Iterable[str],
        exempt_paths: Iterable[str] = (),
    ) -> None:
        self.app = app
        self._token = token
        self._hosts = frozenset(h.lower() for h in allowed_hosts)
        self._origins = frozenset(o.lower() for o in allowed_origins)
        self._exempt = frozenset(exempt_paths)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        reason = self._check(scope, headers)
        if reason is None:
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 4403, "reason": reason})
        else:
            body = json.dumps(
                {
                    "error": {
                        "code": "forbidden",
                        "message_key": f"errors.{reason}",
                        "params": {},
                        "detail": reason,
                    }
                }
            ).encode()
            await send(
                {
                    "type": "http.response.start",
                    "status": 403,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": body})

    def _check(self, scope: Scope, headers: dict[str, str]) -> str | None:
        if headers.get("host", "").lower() not in self._hosts:
            return "host_not_allowed"
        origin = headers.get("origin")
        if origin is not None and origin.lower() not in self._origins:
            return "origin_not_allowed"
        path: str = scope["path"]
        if not path.startswith("/api/") or path in self._exempt:
            return None
        provided = headers.get(TOKEN_HEADER)
        if provided is None:
            query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
            values = query.get(TOKEN_QUERY)
            provided = values[0] if values else None
        if provided is None or not secrets.compare_digest(provided, self._token):
            return "invalid_token"
        return None
