"""M3：一键处理的审核检查点——按暂停策略停在需要审核的步骤，批准后从缓存继续。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from tentaikansoku.testing.files import SyntheticExif, write_synthetic_jpeg
from tentaikansoku.testing.synthetic import RenderOptions, SkySpec, sky_frame

from .api_helpers import create_project, run_and_wait

SPEC = SkySpec(
    480,
    320,
    focal_35mm=14.0,
    interval_s=30.0,
    n_stars=1200,
    seed=5,
    trees=2,
    render=RenderOptions(psf_sigma=1.3, gradient=0.0, read_noise=0.004),
)


def _project(client: TestClient, workspace: Path, frames: int) -> str:
    folder = workspace / f"photos{frames}"
    folder.mkdir()
    for i in range(frames):
        seconds = i * 180
        exif = SyntheticExif(
            datetime_original=f"2026:08:12 21:{seconds // 60:02d}:{seconds % 60:02d}",
            focal_35mm=14,
        )
        write_synthetic_jpeg(folder / f"SKY_{i}.jpg", sky_frame(i * 6, SPEC)[0], exif=exif)
    pid: str = create_project(
        client, workspace, name=f"审核{frames}", template=None, review_policy=None
    )["id"]
    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(folder)]})
    return pid


def _steps(client: TestClient, pid: str) -> dict[str, dict[str, Any]]:
    return {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}


def _finished(client: TestClient, pid: str) -> dict[str, Any]:
    events = client.get(f"/api/projects/{pid}/events").json()
    payload: dict[str, Any] = [e for e in events if e["type"] == "job.finished"][-1]["payload"]
    return payload


def test_smart_policy_pauses_only_when_review_requested(
    client: TestClient, workspace: Path
) -> None:
    # 只有 2 帧：无法利用星点移动，天地分离请求审核
    pid = _project(client, workspace, frames=2)
    client.put(f"/api/projects/{pid}/review-policy", json={"policy": "smart"})
    job = run_and_wait(client, pid, timeout=180)
    assert job["status"] == "paused"
    assert _finished(client, pid)["review_step"] == "segment"
    steps = _steps(client, pid)
    assert steps["segment"]["status"] == "needs_review"
    assert "帧数太少" in steps["segment"]["review_reason"]
    assert steps["align"]["status"] == "idle"  # 暂停时下游没有运行

    approved = client.post(f"/api/projects/{pid}/steps/segment/approve")
    assert approved.status_code == 200
    segment = {s["id"]: s for s in approved.json()["steps"]}["segment"]
    assert (segment["status"], segment["review_reason"]) == ("done", None)

    assert run_and_wait(client, pid, timeout=180)["status"] == "done"
    assert all(s["status"] == "done" for s in _steps(client, pid).values())


def test_review_policies(client: TestClient, workspace: Path) -> None:
    pid = _project(client, workspace, frames=3)
    url = f"/api/projects/{pid}/review-policy"

    # 「总是」：每个可审核步骤都停一次（天地分离、星点对齐、流星识别）
    assert client.put(url, json={"policy": "always"}).json()["review_policy"] == "always"
    for step in ("scenario", "segment", "align", "meteors"):
        assert run_and_wait(client, pid, timeout=180)["status"] == "paused"
        assert _finished(client, pid)["review_step"] == step
        client.post(f"/api/projects/{pid}/steps/{step}/approve")
    assert run_and_wait(client, pid, timeout=180)["status"] == "done"

    # 「从不」：不显示待审核
    client.put(url, json={"policy": "never"})
    assert all(s["status"] == "done" for s in _steps(client, pid).values())

    bad = client.post(f"/api/projects/{pid}/steps/stack/approve")
    assert bad.json()["error"]["message_key"] == "errors.step_not_reviewable"
    assert client.put(url, json={"policy": "sometimes"}).status_code == 422
    events = client.get(f"/api/projects/{pid}/events").json()
    kinds = [e["payload"]["summary"] for e in events if e["type"] == "user.input"]
    assert {"step": "align", "approved": True} in kinds


def test_approve_requires_current_result(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace, template=None)["id"]
    resp = client.post(f"/api/projects/{pid}/steps/segment/approve")
    assert resp.status_code == 409
    assert resp.json()["error"]["message_key"] == "errors.nothing_to_review"


def test_default_workflow_waits_for_start_and_reviews_preparation(
    client: TestClient, workspace: Path
) -> None:
    pid = _project(client, workspace, frames=3)
    assert client.get(f"/api/projects/{pid}").json()["review_policy"] == "always"
    assert not any(
        e["type"] == "job.started" for e in client.get(f"/api/projects/{pid}/events").json()
    )
    assert run_and_wait(client, pid, timeout=180)["status"] == "paused"
    assert _finished(client, pid)["review_step"] == "scenario"
    assert _steps(client, pid)["segment"]["status"] == "idle"
