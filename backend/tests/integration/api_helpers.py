from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from tests.conftest import FAST_GENERATE, FAST_STACK


def create_project(
    client: TestClient,
    workspace: Path,
    name: str = "测试项目",
    template: str | None = "demo",
    *,
    review_policy: str | None = "never",
) -> dict[str, Any]:
    """新建项目。默认用演示模板（快、无需样例数据）；``template=None`` 表示用服务端默认模板。"""
    body = {"parent_dir": str(workspace), "name": name}
    if template is not None:
        body["template"] = template
    resp = client.post("/api/projects", json=body)
    assert resp.status_code == 201, resp.text
    project: dict[str, Any] = resp.json()
    # 算法集成测试显式选全自动；审核用例传 None 验证产品默认策略。
    if review_policy is not None and template != "demo":
        client.put(f"/api/projects/{project['id']}/review-policy", json={"policy": review_policy})
    return project


def make_fast(client: TestClient, project_id: str) -> None:
    for step, values in (("generate", FAST_GENERATE), ("stack", FAST_STACK)):
        resp = client.put(f"/api/projects/{project_id}/steps/{step}/params", json=values)
        assert resp.status_code == 200, resp.text


def wait_job(
    client: TestClient, project_id: str, job_id: str, timeout: float = 30
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job: dict[str, Any] = client.get(f"/api/projects/{project_id}/jobs/{job_id}").json()
        if job["finished_at"] is not None:
            return job
        time.sleep(0.02)
    raise AssertionError(f"任务 {job_id} 超时未结束")


def run_and_wait(
    client: TestClient, project_id: str, *, timeout: float = 30, **body: Any
) -> dict[str, Any]:
    """提交任务并等待结束。``timeout`` 是等待的秒数，其余关键字参数作为请求体。"""
    resp = client.post(f"/api/projects/{project_id}/jobs", json=body)
    assert resp.status_code == 202, resp.text
    return wait_job(client, project_id, resp.json()["id"], timeout=timeout)
