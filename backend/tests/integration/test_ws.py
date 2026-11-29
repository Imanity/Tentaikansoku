from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from tests.conftest import TEST_TOKEN

from .api_helpers import create_project, make_fast, run_and_wait


def _read_until_finished(ws) -> list[dict]:  # type: ignore[no-untyped-def]
    events = []
    while True:
        event = json.loads(ws.receive_text())
        events.append(event)
        if event["type"] == "job.finished":
            return events


def test_ws_backfills_history_then_streams_live(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace)["id"]
    make_fast(client, pid)
    run_and_wait(client, pid)
    total = len(client.get(f"/api/projects/{pid}/events").json())

    with client.websocket_connect(f"/api/projects/{pid}/ws?since=0&token={TEST_TOKEN}") as ws:
        backfill = _read_until_finished(ws)
        assert len(backfill) == total

        client.put(f"/api/projects/{pid}/steps/stack/params", json={"delay_ms": 0, "method": "max"})
        client.post(f"/api/projects/{pid}/jobs", json={})
        live = _read_until_finished(ws)
        assert live[0]["type"] == "job.started"
        assert live[0]["seq"] == backfill[-1]["seq"] + 1
        seqs = [e["seq"] for e in backfill + live]
        assert seqs == sorted(set(seqs))  # 不丢不重


def test_ws_since_skips_old_events(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace)["id"]
    make_fast(client, pid)
    run_and_wait(client, pid)
    last = client.get(f"/api/projects/{pid}").json()["last_seq"]

    with client.websocket_connect(f"/api/projects/{pid}/ws?since={last}&token={TEST_TOKEN}") as ws:
        client.post(f"/api/projects/{pid}/jobs", json={})
        events = _read_until_finished(ws)
        assert events[0]["seq"] == last + 1


def test_ws_rejects_bad_token(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace)["id"]
    raw = TestClient(client.app)  # 不带默认的令牌请求头
    with (
        pytest.raises(WebSocketDisconnect) as exc_info,
        raw.websocket_connect(f"/api/projects/{pid}/ws?token=wrong"),
    ):
        pass
    assert exc_info.value.code == 4403
