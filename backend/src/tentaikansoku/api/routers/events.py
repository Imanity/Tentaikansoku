"""事件：REST 查询历史 + WebSocket 实时推送（带 ``since`` 断线补发）。"""

from __future__ import annotations

import asyncio
import contextlib

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

from tentaikansoku.api.errors import ERROR_RESPONSES
from tentaikansoku.api.state import State, get_state
from tentaikansoku.services.errors import NotFoundError
from tentaikansoku.services.events import Event, LogEvent

router = APIRouter(prefix="/projects", tags=["events"], responses=ERROR_RESPONSES)


@router.get("/{project_id}/events", operation_id="listEvents")
def list_events(
    project_id: str,
    state: State,
    since: int = Query(0, ge=0, description="只返回序号大于此值的事件"),
    limit: int = Query(1000, ge=1, le=10000),
    job_id: str | None = None,
) -> list[Event]:
    state.projects.get(project_id)
    return state.bus.history(project_id, since=since, limit=limit, job_id=job_id)


@router.get(
    "/{project_id}/logs/export",
    operation_id="exportLogs",
    response_class=Response,
    responses={200: {"content": {"application/x-ndjson": {}}}},
)
def export_logs(project_id: str, state: State, job_id: str | None = None) -> Response:
    """导出日志为 JSON Lines（便于报 bug 与 AI 诊断）。"""
    state.projects.get(project_id)
    lines = [
        ev.model_dump_json()
        for ev in state.bus.history(project_id, job_id=job_id)
        if isinstance(ev, LogEvent)
    ]
    suffix = f"-{job_id[:8]}" if job_id else ""
    return Response(
        content="\n".join(lines) + ("\n" if lines else ""),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="logs{suffix}.jsonl"'},
    )


@router.websocket("/{project_id}/ws")
async def events_ws(websocket: WebSocket, project_id: str, since: int = 0) -> None:
    state = get_state(websocket)
    try:
        state.projects.get(project_id)
    except NotFoundError:
        await websocket.close(code=4404)
        return
    await websocket.accept()

    with state.bus.subscribe(project_id) as sub:
        # 先订阅再补发：补发期间产生的新事件已在队列中，按 seq 去重即可
        last = since
        try:
            for event in await asyncio.to_thread(state.bus.history, project_id, since=since):
                await websocket.send_text(event.model_dump_json())
                last = event.seq
            receiver = asyncio.create_task(_wait_disconnect(websocket))
            try:
                while True:
                    getter = asyncio.create_task(sub.queue.get())
                    done, _ = await asyncio.wait(
                        {getter, receiver}, return_when=asyncio.FIRST_COMPLETED
                    )
                    if receiver in done:
                        getter.cancel()
                        return
                    event = getter.result()
                    if event.seq <= last:
                        continue
                    await websocket.send_text(event.model_dump_json())
                    last = event.seq
            finally:
                receiver.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await receiver
        except WebSocketDisconnect:
            return


async def _wait_disconnect(websocket: WebSocket) -> None:
    """消费客户端消息直到断开（当前协议中客户端不发送业务消息）。"""
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            return
