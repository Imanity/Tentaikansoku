"""M3：预设——按焦距自动推荐、用户选择后覆盖全部步骤参数、参数「已修改」相对预设判断。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from tentaikansoku.testing.files import SyntheticExif, write_synthetic_jpeg
from tentaikansoku.testing.synthetic import RenderOptions, SequenceSpec, sequence_frame

from .api_helpers import create_project


def _photos(folder: Path, focal_35mm: int) -> list[str]:
    folder.mkdir(parents=True)
    spec = SequenceSpec(width=160, height=120, n_stars=40, seed=3, render=RenderOptions())
    paths = []
    for i in range(2):
        path = folder / f"IMG_{i}.jpg"
        exif = SyntheticExif(datetime_original=f"2026:08:12 20:0{i}:00", focal_35mm=focal_35mm)
        write_synthetic_jpeg(path, sequence_frame(i, spec)[0], exif=exif)
        paths.append(str(path))
    return paths


def _summary(client: TestClient, pid: str) -> dict[str, Any]:
    data: dict[str, Any] = client.get(f"/api/projects/{pid}").json()
    return data


def _align_params(client: TestClient, pid: str) -> dict[str, Any]:
    data: dict[str, Any] = client.get(f"/api/projects/{pid}/steps/align/params").json()
    return data


def test_presets_are_listed(client: TestClient) -> None:
    presets = {p["id"]: p for p in client.get("/api/presets").json()}
    assert {"fixed_wide", "fixed_standard"} <= set(presets)
    assert presets["fixed_standard"]["params"]["align"]["fit_distortion"] is False
    assert presets["fixed_wide"]["max_focal_35mm"] == 28.0


def test_preset_follows_focal_length_until_user_chooses(
    client: TestClient, workspace: Path
) -> None:
    pid = create_project(client, workspace, template=None)["id"]
    summary = _summary(client, pid)
    assert (summary["preset"], summary["preset_auto"]) == ("fixed_wide", True)
    wide_key = {s["id"]: s["cache_key"] for s in summary["steps"]}["align"]

    # 50mm 照片 → 自动换成「标准」，参数取预设值，且不算用户修改
    client.put(f"/api/projects/{pid}/sources", json={"paths": [*_photos(workspace / "tele", 50)]})
    summary = _summary(client, pid)
    assert summary["preset"] == "fixed_standard"
    assert summary["preset_focal_35mm"] == 50
    params = _align_params(client, pid)
    assert params["values"]["fit_distortion"] is False
    assert params["overrides"] == {}

    # 用户改一个参数：相对预设记为覆盖项
    values = {**params["values"], "fit_distortion": True}
    changed = client.put(f"/api/projects/{pid}/steps/align/params", json=values).json()
    assert changed["overrides"] == {"fit_distortion": True}

    # 用户选择预设：覆盖全部步骤参数，此后不再自动推荐
    chosen = client.put(f"/api/projects/{pid}/preset", json={"preset": "fixed_wide"}).json()
    assert (chosen["preset"], chosen["preset_auto"]) == ("fixed_wide", False)
    assert _align_params(client, pid)["overrides"] == {}
    client.put(f"/api/projects/{pid}/sources", json={"paths": _photos(workspace / "tele2", 50)})
    assert _summary(client, pid)["preset"] == "fixed_wide"

    events = client.get(f"/api/projects/{pid}/events").json()
    presets = [e for e in events if e["type"] == "user.input" and e["payload"]["kind"] == "preset"]
    assert [(e["actor"], e["payload"]["summary"]["preset"]) for e in presets] == [
        ("auto", "fixed_standard"),
        ("user", "fixed_wide"),
    ]
    standard_key = client.put(
        f"/api/projects/{pid}/preset", json={"preset": "fixed_standard"}
    ).json()["steps"]
    assert {s["id"]: s["cache_key"] for s in standard_key}["align"] != wide_key


def test_unknown_preset_is_rejected(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace, template=None)["id"]
    resp = client.put(f"/api/projects/{pid}/preset", json={"preset": "panorama_magic"})
    assert resp.status_code == 400
    assert resp.json()["error"]["message_key"] == "errors.unknown_preset"


def test_legacy_project_gets_preset_on_open(client: TestClient, workspace: Path) -> None:
    photo = Path(_photos(workspace / "old", 50)[0])
    root = workspace / "旧项目.tkproj"
    root.mkdir()
    st = photo.stat()
    (root / "project.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "id": "0123456789abcdef0123456789abcdef",
                "name": "旧项目",
                "created_at": "2026-08-01T00:00:00Z",
                "template": "fixed",
                "sources": [{"path": str(photo), "size": st.st_size, "mtime_ns": st.st_mtime_ns}],
            }
        ),
        encoding="utf-8",
    )
    summary = client.post("/api/projects/open", json={"path": str(root)}).json()
    assert (summary["preset"], summary["preset_auto"]) == ("fixed_standard", True)
