"""PRJ-06 缓存管理与 PRJ-05 异常退出后恢复。"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from tentaikansoku.api.app import create_app
from tentaikansoku.config import Settings
from tentaikansoku.storage.db import ProjectDB

from ..conftest import TEST_TOKEN
from .api_helpers import create_project, make_fast, run_and_wait


def _statuses(client: TestClient, pid: str, job_id: str) -> dict[str, str]:
    events = client.get(f"/api/projects/{pid}/events", params={"job_id": job_id}).json()
    return {
        e["step"]: e["payload"]["status"]
        for e in events
        if e["type"] == "step.status" and e["payload"]["status"] in ("done", "cached")
    }


def _usage(client: TestClient, pid: str) -> dict[str, Any]:
    data: dict[str, Any] = client.get(f"/api/projects/{pid}/cache").json()
    return data


def test_cache_usage_and_cleaning(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace)["id"]
    make_fast(client, pid)
    assert run_and_wait(client, pid)["status"] == "done"
    first = _usage(client, pid)
    assert first["in_use_bytes"] > 0
    assert first["unused_bytes"] == 0

    # 改参数重跑：旧的堆栈结果不再使用
    params = client.get(f"/api/projects/{pid}/steps/stack/params").json()["values"]
    client.put(f"/api/projects/{pid}/steps/stack/params", json={**params, "method": "median"})
    assert run_and_wait(client, pid)["status"] == "done"
    second = _usage(client, pid)
    assert second["unused_artifacts"] == 1
    assert second["unused_bytes"] > 0

    cleaned = client.post(f"/api/projects/{pid}/cache/clean", json={"scope": "unused"}).json()
    assert (cleaned["unused_bytes"], cleaned["unused_artifacts"]) == (0, 0)
    assert cleaned["in_use_bytes"] == second["in_use_bytes"]
    job = run_and_wait(client, pid)  # 在用的产物都还在：全部命中缓存
    assert set(_statuses(client, pid, job["id"]).values()) == {"cached"}

    emptied = client.post(f"/api/projects/{pid}/cache/clean", json={"scope": "all"}).json()
    assert emptied["total_bytes"] == 0
    job = run_and_wait(client, pid)
    assert set(_statuses(client, pid, job["id"]).values()) == {"done"}
    bad = client.post(f"/api/projects/{pid}/cache/clean", json={"scope": "everything"})
    assert bad.status_code == 422


def test_reopening_after_a_crash_ends_the_dangling_job(settings: Settings, workspace: Path) -> None:
    def app_client() -> TestClient:
        app = create_app(settings, allowed_hosts={"testserver"}, use_processes=False)
        return TestClient(app, headers={"X-TKS-Token": TEST_TOKEN})

    with app_client() as client:
        project = create_project(client, workspace)
        pid, root = project["id"], Path(project["path"])
        make_fast(client, pid)
        assert run_and_wait(client, pid)["status"] == "done"

    # 模拟运行中途异常退出：任务记录停在「运行中」，事件流里只有 job.started，留下未提交的工作目录
    db = ProjectDB(root / "project.db")
    db.insert_job(
        job_id="crashed-job",
        target=None,
        scale="full",
        force=False,
        status="running",
        plan=["generate", "stack"],
        created_at=datetime.now(UTC).isoformat(),
    )
    db.close()
    leftover = root / "cache" / "artifacts" / ".tmp" / "abc-1234"
    leftover.mkdir(parents=True)
    (leftover / "partial.npy").write_bytes(b"0" * 1000)

    with app_client() as client:
        opened = client.post("/api/projects/open", json={"path": str(root)}).json()
        assert opened["id"] == pid
        assert opened.get("active_job") is None
        assert not leftover.exists()
        events = client.get(f"/api/projects/{pid}/events", params={"job_id": "crashed-job"}).json()
        finished = [e for e in events if e["type"] == "job.finished"]
        assert len(finished) == 1
        assert finished[0]["payload"]["status"] == "failed"
        assert "异常退出" in finished[0]["payload"]["error"]
        # 已完成的步骤不重算
        job = run_and_wait(client, pid)
        assert set(_statuses(client, pid, job["id"]).values()) == {"cached"}
        # 再次打开不重复处理
        client.post("/api/projects/open", json={"path": str(root)})
        again = client.get(f"/api/projects/{pid}/events", params={"job_id": "crashed-job"}).json()
        assert len([e for e in again if e["type"] == "job.finished"]) == 1
