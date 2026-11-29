"""线程安全的项目事件总线（ADR-0004）。

``publish`` 可在任意线程调用：事件先写入项目 SQLite（获得单调 ``seq``），
再推送给该项目的全部订阅者。同一项目的「写入 + 推送」在锁内完成，
保证订阅者收到的事件按 ``seq`` 有序，断线补发逻辑因此可以简单地按序号去重。
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from datetime import UTC, datetime
from types import TracebackType

from pydantic import BaseModel

from tentaikansoku.services.events import EVENT_ADAPTER, PAYLOAD_TYPES, Actor, Event
from tentaikansoku.storage.db import ProjectDB


class Subscription:
    """单个订阅者：事件被投递到绑定事件循环中的 ``asyncio.Queue``。"""

    def __init__(self, bus: EventBus, project_id: str, loop: asyncio.AbstractEventLoop) -> None:
        self.project_id = project_id
        self.queue: asyncio.Queue[Event] = asyncio.Queue()
        self._bus = bus
        self._loop = loop

    def push(self, event: Event) -> None:
        # 事件循环已关闭时忽略：订阅者即将被清理
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self.queue.put_nowait, event)

    def close(self) -> None:
        self._bus.unsubscribe(self)

    def __enter__(self) -> Subscription:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class EventBus:
    def __init__(self) -> None:
        self._dbs: dict[str, ProjectDB] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._subs: dict[str, set[Subscription]] = {}
        self._meta = threading.Lock()

    def attach(self, project_id: str, db: ProjectDB) -> None:
        with self._meta:
            self._dbs[project_id] = db
            self._locks.setdefault(project_id, threading.Lock())
            self._subs.setdefault(project_id, set())

    def detach(self, project_id: str) -> None:
        with self._meta:
            self._dbs.pop(project_id, None)

    def _lock_of(self, project_id: str) -> threading.Lock:
        with self._meta:
            if project_id not in self._locks:
                raise KeyError(f"项目未连接到事件总线：{project_id}")
            return self._locks[project_id]

    def publish(
        self,
        project_id: str,
        payload: BaseModel,
        *,
        job_id: str | None = None,
        step: str | None = None,
        actor: Actor = "auto",
    ) -> Event:
        type_ = PAYLOAD_TYPES[type(payload)]
        data = payload.model_dump(mode="json")
        with self._lock_of(project_id):
            db = self._dbs[project_id]
            ts = datetime.now(UTC)
            seq = db.insert_event(
                ts=ts.isoformat(), job_id=job_id, type_=type_, step=step, actor=actor, payload=data
            )
            event = EVENT_ADAPTER.validate_python(
                {
                    "seq": seq,
                    "ts": ts,
                    "project_id": project_id,
                    "job_id": job_id,
                    "step": step,
                    "actor": actor,
                    "type": type_,
                    "payload": data,
                }
            )
            for sub in tuple(self._subs[project_id]):
                sub.push(event)
        return event

    def subscribe(self, project_id: str) -> Subscription:
        """在事件循环线程中调用。"""
        sub = Subscription(self, project_id, asyncio.get_running_loop())
        with self._lock_of(project_id):
            self._subs[project_id].add(sub)
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        with self._lock_of(sub.project_id):
            self._subs[sub.project_id].discard(sub)

    def history(
        self,
        project_id: str,
        *,
        since: int = 0,
        limit: int | None = None,
        job_id: str | None = None,
    ) -> list[Event]:
        db = self._dbs[project_id]
        return [
            EVENT_ADAPTER.validate_python(
                {
                    "seq": row.seq,
                    "ts": row.ts,
                    "project_id": project_id,
                    "job_id": row.job_id,
                    "step": row.step,
                    "actor": row.actor,
                    "type": row.type,
                    "payload": row.payload,
                }
            )
            for row in db.events_since(since, limit=limit, job_id=job_id)
        ]
