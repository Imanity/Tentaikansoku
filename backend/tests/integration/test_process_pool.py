"""真实进程池（spawn）路径：验证工作函数可 pickle、工作进程日志能回到事件流。"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tentaikansoku.api.app import create_app
from tentaikansoku.config import Settings
from tests.conftest import TEST_TOKEN

from .api_helpers import create_project, make_fast, run_and_wait


@pytest.mark.slow
def test_demo_runs_in_process_pool(tmp_path: Path, workspace: Path) -> None:
    settings = Settings(token=TEST_TOKEN, data_dir=tmp_path / "data", max_workers=2)
    app = create_app(settings, allowed_hosts={"testserver"}, use_processes=True)
    with TestClient(app, headers={"X-TKS-Token": TEST_TOKEN}) as client:
        pid = create_project(client, workspace)["id"]
        make_fast(client, pid)
        job = run_and_wait(client, pid)
        assert job["status"] == "done", job

        events = client.get(f"/api/projects/{pid}/events").json()
        worker_logs = [
            e for e in events if e["type"] == "log" and e["payload"]["msg"] == "已生成合成帧"
        ]
        assert len(worker_logs) == 4
        assert all(e["step"] == "generate" for e in worker_logs)
