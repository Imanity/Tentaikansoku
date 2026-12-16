from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from tests.conftest import TEST_TOKEN

from .api_helpers import create_project, make_fast, run_and_wait, wait_job

# ---------------------------------------------------------------- 安全


def test_health_needs_no_token(client: TestClient) -> None:
    resp = client.get("/api/system/health", headers={"X-TKS-Token": ""})
    assert resp.status_code == 200


def test_missing_or_wrong_token_is_rejected(client: TestClient) -> None:
    assert client.get("/api/system/info", headers={"X-TKS-Token": "wrong"}).status_code == 403
    no_header = TestClient(client.app)
    resp = no_header.get("/api/system/info")
    assert resp.status_code == 403
    assert resp.json()["error"]["message_key"] == "errors.invalid_token"


def test_token_in_query_is_accepted(client: TestClient) -> None:
    no_header = TestClient(client.app)
    assert no_header.get(f"/api/system/info?token={TEST_TOKEN}").status_code == 200


def test_foreign_host_and_origin_are_rejected(client: TestClient) -> None:
    resp = client.get("/api/system/info", headers={"Host": "evil.example:8765"})
    assert resp.status_code == 403
    assert resp.json()["error"]["message_key"] == "errors.host_not_allowed"
    resp = client.get("/api/system/info", headers={"Origin": "http://evil.example"})
    assert resp.status_code == 403
    assert resp.json()["error"]["message_key"] == "errors.origin_not_allowed"


# ---------------------------------------------------------------- 元信息 / 文件浏览


def test_operators_expose_json_schema(client: TestClient) -> None:
    ops = {op["id"]: op for op in client.get("/api/operators").json()}
    schema = ops["demo_generate"]["params_schema"]
    assert schema["properties"]["frames"]["x-ui"]["basic"] is True
    assert schema["properties"]["frames"]["title"] == "帧数"
    assert ops["demo_stack"]["inputs"] == {"frames": "synthetic_frames"}


def test_fs_list(client: TestClient, workspace: Path) -> None:
    (workspace / "a.CR3").write_bytes(b"")
    (workspace / "b.txt").write_bytes(b"")
    (workspace / "sub").mkdir()
    listing = client.get(
        "/api/fs/list", params={"path": str(workspace), "extensions": "cr3"}
    ).json()
    names = [e["name"] for e in listing["entries"]]
    assert names == ["sub", "a.CR3"]
    (workspace / "a.jpg").write_bytes(b"")
    dirs = client.get("/api/fs/list", params={"path": str(workspace), "dirs_only": True}).json()
    assert [e["name"] for e in dirs["entries"]] == ["sub"]
    assert (dirs["photo_count"], dirs["raw_count"]) == (2, 1)
    assert client.get("/api/fs/list", params={"path": str(workspace / "nope")}).status_code == 404


# ---------------------------------------------------------------- 项目


def test_create_open_and_recent(client: TestClient, workspace: Path) -> None:
    project = create_project(client, workspace, template=None)
    assert project["template"]["id"] == "fixed"
    steps = [
        "ingest",
        "calibrate",
        "decode",
        "analyze",
        "scenario",
        "segment",
        "align",
        "meteors",
        "atlas",
        "view",
        "stack",
        "ground",
        "compose",
        "gradient",
        "stars",
        "extract",
        "paste",
        "export",
    ]
    assert [s["id"] for s in project["steps"]] == steps
    assert {s["status"] for s in project["steps"]} == {"idle"}
    assert Path(project["path"]).name == "测试项目.tkproj"

    reopened = client.post("/api/projects/open", json={"path": project["path"]}).json()
    assert reopened["id"] == project["id"]
    recent = client.get("/api/projects/recent").json()
    assert recent[0]["path"] == project["path"]
    assert recent[0]["exists"] is True


def test_create_rejects_bad_name_and_duplicates(client: TestClient, workspace: Path) -> None:
    bad = client.post("/api/projects", json={"parent_dir": str(workspace), "name": "a/b"})
    assert bad.status_code == 400
    assert bad.json()["error"]["message_key"] == "errors.invalid_project_name"
    create_project(client, workspace, "dup")
    dup = client.post("/api/projects", json={"parent_dir": str(workspace), "name": "dup"})
    assert dup.status_code == 409


def test_step_params_roundtrip(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace)["id"]
    resp = client.put(f"/api/projects/{pid}/steps/stack/params", json={"method": "median"})
    body = resp.json()
    assert body["values"]["method"] == "median"
    assert body["overrides"] == {"method": "median"}

    bad = client.put(f"/api/projects/{pid}/steps/stack/params", json={"method": "nope"})
    assert bad.status_code == 400
    assert bad.json()["error"]["message_key"] == "errors.invalid_params"

    reset = client.put(f"/api/projects/{pid}/steps/stack/params", json={}).json()
    assert reset["overrides"] == {}


# ---------------------------------------------------------------- 任务


def test_run_job_end_to_end(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace)["id"]
    make_fast(client, pid)
    job = run_and_wait(client, pid)
    assert job["status"] == "done"
    assert job["plan"] == ["generate", "stack"]

    summary = client.get(f"/api/projects/{pid}").json()
    assert [s["status"] for s in summary["steps"]] == ["done", "done"]
    assert summary["active_job"] is None
    stack = summary["steps"][1]
    assert [p["name"] for p in stack["previews"]] == ["result"]

    png = client.get(stack["previews"][0]["url"])
    assert png.status_code == 200
    assert png.headers["content-type"] == "image/png"

    events = client.get(f"/api/projects/{pid}/events").json()
    types = [e["type"] for e in events]
    assert types[0] == "job.started"
    assert types[-1] == "job.finished"
    assert {"step.status", "step.progress", "log", "metric", "preview.ready"} <= set(types)
    assert [e["seq"] for e in events] == sorted(e["seq"] for e in events)


def test_second_run_is_cached_and_param_change_marks_stale(
    client: TestClient, workspace: Path
) -> None:
    pid = create_project(client, workspace)["id"]
    make_fast(client, pid)
    run_and_wait(client, pid)

    last = client.get(f"/api/projects/{pid}").json()["last_seq"]
    run_and_wait(client, pid)
    statuses = [
        (e["step"], e["payload"]["status"])
        for e in client.get(f"/api/projects/{pid}/events", params={"since": last}).json()
        if e["type"] == "step.status"
    ]
    assert ("generate", "cached") in statuses
    assert ("stack", "cached") in statuses

    client.put(f"/api/projects/{pid}/steps/stack/params", json={"delay_ms": 0, "method": "max"})
    summary = client.get(f"/api/projects/{pid}").json()
    assert [s["status"] for s in summary["steps"]] == ["done", "stale"]


def test_cancel_job(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace)["id"]
    client.put(
        f"/api/projects/{pid}/steps/generate/params",
        json={"frames": 64, "width": 256, "height": 256, "stars": 20, "delay_ms": 200},
    )
    job = client.post(f"/api/projects/{pid}/jobs", json={}).json()
    conflict = client.post(f"/api/projects/{pid}/jobs", json={})
    assert conflict.status_code == 409

    client.delete(f"/api/projects/{pid}/jobs/{job['id']}")
    finished = wait_job(client, pid, job["id"], timeout=10)
    assert finished["status"] == "cancelled"
    summary = client.get(f"/api/projects/{pid}").json()
    assert summary["steps"][0]["status"] == "cancelled"


def test_logs_export(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace)["id"]
    make_fast(client, pid)
    job = run_and_wait(client, pid)
    resp = client.get(f"/api/projects/{pid}/logs/export", params={"job_id": job["id"]})
    assert resp.status_code == 200
    lines = resp.text.strip().splitlines()
    assert lines
    assert all('"type":"log"' in line for line in lines)


def test_unknown_project_is_404(client: TestClient) -> None:
    resp = client.get("/api/projects/nope")
    assert resp.status_code == 404
    assert resp.json()["error"]["message_key"] == "errors.project_not_open"
