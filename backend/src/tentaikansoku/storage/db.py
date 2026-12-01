"""项目 SQLite：事件日志、步骤状态、任务记录。

使用标准库 sqlite3（WAL 模式，单连接 + 锁，跨线程安全）。
表结构通过 ``PRAGMA user_version`` 做轻量迁移。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

_MIGRATIONS: dict[int, str] = {
    1: """
        CREATE TABLE events (
            seq      INTEGER PRIMARY KEY AUTOINCREMENT,
            ts       TEXT NOT NULL,
            job_id   TEXT,
            type     TEXT NOT NULL,
            step     TEXT,
            actor    TEXT NOT NULL,
            payload  TEXT NOT NULL
        );
        CREATE INDEX idx_events_job ON events(job_id);

        CREATE TABLE step_state (
            step_id     TEXT PRIMARY KEY,
            last_key    TEXT NOT NULL,
            status      TEXT NOT NULL,
            error       TEXT,
            duration_s  REAL,
            updated_at  TEXT NOT NULL
        );

        CREATE TABLE jobs (
            id           TEXT PRIMARY KEY,
            target       TEXT NOT NULL,
            scale        TEXT NOT NULL,
            force        INTEGER NOT NULL,
            status       TEXT NOT NULL,
            plan         TEXT NOT NULL,
            created_at   TEXT NOT NULL,
            finished_at  TEXT,
            error        TEXT
        );
    """,
}


@dataclass(frozen=True)
class EventRow:
    seq: int
    ts: str
    job_id: str | None
    type: str
    step: str | None
    actor: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class StepStateRow:
    step_id: str
    last_key: str
    status: str
    error: str | None
    duration_s: float | None
    updated_at: str


class ProjectDB:
    def __init__(self, path: Path) -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._migrate()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _migrate(self) -> None:
        current = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        for version in range(current + 1, SCHEMA_VERSION + 1):
            self._conn.executescript(f"BEGIN; {_MIGRATIONS[version]} COMMIT;")
            self._conn.execute(f"PRAGMA user_version = {version}")

    def _query[T](self, fn: Callable[[sqlite3.Connection], T]) -> T:
        with self._lock:
            return fn(self._conn)

    # ---------------------------------------------------------------- events
    def insert_event(
        self,
        *,
        ts: str,
        job_id: str | None,
        type_: str,
        step: str | None,
        actor: str,
        payload: dict[str, Any],
    ) -> int:
        def op(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                "INSERT INTO events (ts, job_id, type, step, actor, payload) VALUES (?,?,?,?,?,?)",
                (ts, job_id, type_, step, actor, json.dumps(payload, ensure_ascii=False)),
            )
            assert cur.lastrowid is not None
            return cur.lastrowid

        return self._query(op)

    def events_since(
        self, since: int, *, limit: int | None = None, job_id: str | None = None
    ) -> list[EventRow]:
        sql = "SELECT seq, ts, job_id, type, step, actor, payload FROM events WHERE seq > ?"
        args: list[Any] = [since]
        if job_id is not None:
            sql += " AND job_id = ?"
            args.append(job_id)
        sql += " ORDER BY seq"
        if limit is not None:
            sql += " LIMIT ?"
            args.append(limit)
        rows = self._query(lambda c: c.execute(sql, args).fetchall())
        return [
            EventRow(
                seq=r[0],
                ts=r[1],
                job_id=r[2],
                type=r[3],
                step=r[4],
                actor=r[5],
                payload=json.loads(r[6]),
            )
            for r in rows
        ]

    def last_seq(self) -> int:
        row = self._query(lambda c: c.execute("SELECT MAX(seq) FROM events").fetchone())
        return int(row[0] or 0)

    # ---------------------------------------------------------------- step_state
    def upsert_step_state(self, row: StepStateRow) -> None:
        self._query(
            lambda c: c.execute(
                """
                INSERT INTO step_state (step_id, last_key, status, error, duration_s, updated_at)
                VALUES (?,?,?,?,?,?)
                ON CONFLICT(step_id) DO UPDATE SET
                    last_key=excluded.last_key, status=excluded.status, error=excluded.error,
                    duration_s=excluded.duration_s, updated_at=excluded.updated_at
                """,
                (row.step_id, row.last_key, row.status, row.error, row.duration_s, row.updated_at),
            )
        )

    def step_states(self) -> dict[str, StepStateRow]:
        rows = self._query(
            lambda c: c.execute(
                "SELECT step_id, last_key, status, error, duration_s, updated_at FROM step_state"
            ).fetchall()
        )
        return {r[0]: StepStateRow(*r) for r in rows}

    # ---------------------------------------------------------------- jobs
    def insert_job(
        self,
        *,
        job_id: str,
        target: str | None,
        scale: str,
        force: bool,
        status: str,
        plan: list[str],
        created_at: str,
    ) -> None:
        self._query(
            lambda c: c.execute(
                "INSERT INTO jobs (id, target, scale, force, status, plan, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                # target 为 None（运行全部步骤）时记为 "*"
                (job_id, target or "*", scale, int(force), status, json.dumps(plan), created_at),
            )
        )

    def unfinished_jobs(self) -> list[tuple[str, str]]:
        """状态仍为排队 / 运行中的任务 ``(id, created_at)``：程序异常退出时留下的。"""
        return self._query(
            lambda c: [
                (str(r[0]), str(r[1]))
                for r in c.execute(
                    "SELECT id, created_at FROM jobs WHERE status IN ('queued', 'running')"
                ).fetchall()
            ]
        )

    def update_job(
        self, job_id: str, *, status: str, finished_at: str | None, error: str | None
    ) -> None:
        self._query(
            lambda c: c.execute(
                "UPDATE jobs SET status=?, finished_at=?, error=? WHERE id=?",
                (status, finished_at, error, job_id),
            )
        )
