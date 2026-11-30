"""M3：蒙版笔刷（项目输入 project.mask_strokes）——读写、校验、事件，以及修正低云的端到端效果。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient

from tentaikansoku.testing.files import SyntheticExif, write_synthetic_jpeg
from tentaikansoku.testing.synthetic import RenderOptions, SkySpec, low_cloud_mask, sky_frame

from .api_helpers import create_project, run_and_wait

# 左侧压着一片低云：静止、遮住星点，自动分割会把它判为地景
SPEC = SkySpec(
    640,
    420,
    focal_35mm=14.0,
    k1=-0.02,
    interval_s=30.0,
    n_stars=1800,
    seed=4,
    trees=3,
    render=RenderOptions(psf_sigma=1.3, gradient=0.0, read_noise=0.004),
    cloud_span=(0.05, 0.45),
)


def _write_sequence(folder: Path, n: int = 7) -> None:
    folder.mkdir()
    for i in range(n):
        frame, _ = sky_frame(i * 6, SPEC)
        seconds = 12 + i * 180
        stamp = f"2026:08:12 20:{seconds // 60:02d}:{seconds % 60:02d}"
        write_synthetic_jpeg(
            folder / f"SKY_{i:03d}.jpg",
            frame,
            exif=SyntheticExif(datetime_original=stamp, focal_35mm=14),
        )


def _cloud_stroke() -> dict[str, Any]:
    cloud = low_cloud_mask(SPEC)
    h, w = cloud.shape
    points = []
    for x in range(round(w * 0.08), round(w * 0.42), 6):
        rows = np.flatnonzero(cloud[:, x])
        points.append([(x + 0.5) / w, (float(rows.mean()) + 0.5) / h])
    return {"label": "sky", "radius": 5 / w, "points": points}


def _cloud_as_sky(client: TestClient, pid: str, root: Path) -> float:
    """当前蒙版中低云被判为天空的比例。"""
    steps = {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    key = steps["segment"]["cache_key"]
    mask = np.load(root / "cache" / "artifacts" / key / "mask.npy").astype(np.float32) / 255
    cloud = cv2.resize(
        low_cloud_mask(SPEC).astype(np.uint8), mask.shape[::-1], interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    return float(np.mean(mask[cloud] >= 0.5))


def test_mask_strokes_fix_low_cloud(client: TestClient, workspace: Path) -> None:
    photos = workspace / "photos"
    _write_sequence(photos)
    project = create_project(client, workspace, template=None)
    pid, root = project["id"], Path(project["path"])
    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(photos)]})
    assert client.get(f"/api/projects/{pid}/inputs/mask-strokes").json() == {"strokes": []}

    assert run_and_wait(client, pid, target="segment", timeout=120)["status"] == "done"
    assert _cloud_as_sky(client, pid, root) < 0.2  # 复现问题

    stroke = _cloud_stroke()
    saved = client.put(f"/api/projects/{pid}/inputs/mask-strokes", json={"strokes": [stroke]})
    assert saved.status_code == 200
    assert saved.json()["strokes"][0]["label"] == "sky"
    on_disk = json.loads((root / "project.json").read_text(encoding="utf-8"))
    assert len(on_disk["mask_strokes"]) == 1

    status = {s["id"]: s["status"] for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    assert status["decode"] == "done"
    assert status["segment"] == "stale"  # 笔刷只让天地分离及其下游过期

    assert run_and_wait(client, pid, target="segment", timeout=120)["status"] == "done"
    assert _cloud_as_sky(client, pid, root) > 0.9

    events = client.get(f"/api/projects/{pid}/events").json()
    inputs = [e for e in events if e["type"] == "user.input"]
    assert inputs[-1]["payload"] == {
        "kind": "mask_strokes",
        "summary": {"strokes": 1, "points": len(stroke["points"]), "sky": 1, "ground": 0},
    }
    assert inputs[-1]["actor"] == "user"
    metrics = {
        e["payload"]["name"]: e["payload"]["value"]
        for e in events
        if e["type"] == "metric" and e["step"] == "segment"
    }  # 后一次运行的指标覆盖前一次
    assert metrics["stroke_count"] == 1
    assert metrics["stroke_edited_fraction"] > 0.01


def test_mask_strokes_validation(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace, template=None)["id"]
    url = f"/api/projects/{pid}/inputs/mask-strokes"

    def put(*strokes: dict[str, Any]) -> Any:
        return client.put(url, json={"strokes": list(strokes)})

    ok = {"label": "ground", "radius": 0.01, "points": [[0.5, 0.9]]}
    assert put(ok).status_code == 200
    assert put({**ok, "points": [[1.6, 0.5]]}).status_code == 422  # 超出画面太多
    assert put({**ok, "label": "tree"}).status_code == 422
    assert put({**ok, "radius": 0}).status_code == 422
    assert put({**ok, "points": []}).status_code == 422
    many = {**ok, "points": [[0.5, 0.5]] * 5000}
    too_many = put(*([many] * 21))
    assert too_many.status_code == 400
    assert too_many.json()["error"]["message_key"] == "errors.too_many_stroke_points"
    assert put().json() == {"strokes": []}  # 空列表即清除
