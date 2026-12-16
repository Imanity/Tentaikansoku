"""M1：源文件 → 导入 / 解码 / 质量分析 → 帧列表与人工选择（合成 JPEG，串行模式）。"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import cv2
from fastapi.testclient import TestClient

from tentaikansoku.testing.files import SyntheticExif, write_synthetic_jpeg
from tentaikansoku.testing.synthetic import RenderOptions, SequenceSpec, sequence_frame

from .api_helpers import create_project, run_and_wait

SPEC = SequenceSpec(
    width=480, height=320, n_stars=400, seed=11, render=RenderOptions(psf_sigma=1.6)
)
BLURRED = 3


def _write_sequence(folder: Path, n: int = 6) -> list[Path]:
    """写出 n 帧合成序列；第 BLURRED 帧做高斯模糊（模拟失焦 / 抖动）。"""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        frame, _ = sequence_frame(i, SPEC)
        if i == BLURRED:
            frame = cv2.GaussianBlur(frame, (0, 0), 3.0)
        exif = SyntheticExif(datetime_original=f"2026:08:12 19:{44 + i:02d}:12")
        # 文件名顺序与拍摄顺序相反，验证按拍摄时间排序
        path = folder / f"IMG_{100 - i:04d}.jpg"
        write_synthetic_jpeg(path, frame, exif=exif)
        paths.append(path)
    return paths


def _frames(client: TestClient, pid: str) -> dict[str, Any]:
    resp = client.get(f"/api/projects/{pid}/frames")
    assert resp.status_code == 200, resp.text
    data: dict[str, Any] = resp.json()
    return data


def test_import_analyze_and_select(client: TestClient, workspace: Path) -> None:
    photos = workspace / "photos"
    paths = _write_sequence(photos)
    shutil.copy(paths[0], photos / "zz_copy.jpg")  # 重复文件（按文件名排在原件之后）
    (photos / "broken.jpg").write_bytes(b"not a jpeg")  # 损坏文件
    (photos / "notes.txt").write_text("ignored", encoding="utf-8")  # 不支持的类型直接忽略

    pid = create_project(client, workspace, template=None)["id"]
    empty = _frames(client, pid)
    assert empty["frames"] == []
    assert empty["ingested"] is False

    sources = client.put(f"/api/projects/{pid}/sources", json={"paths": [str(photos)]}).json()
    assert len(sources["files"]) == 8  # 6 帧 + 副本 + 损坏文件

    job = run_and_wait(client, pid)
    assert job["status"] == "done", job
    assert job["target"] is None

    data = _frames(client, pid)
    assert data["ingested"]
    assert data["decoded"]
    assert data["analyzed"]
    frames = data["frames"]
    assert len(frames) == 6
    assert [f["name"] for f in frames] == [p.name for p in paths]  # 按拍摄时间
    assert sorted(Path(s["path"]).name for s in data["skipped"]) == ["broken.jpg", "zz_copy.jpg"]

    first = frames[0]
    assert (first["width"], first["height"]) == (480, 320)
    assert first["metadata"]["exposure_s"] == 15.0
    for url in (first["thumbnail_url"], first["view_url"]):
        resp = client.get(url)
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/jpeg"
    resp = client.get(f"{first['stars_url']}&limit=10")
    assert resp.status_code == 200, resp.text
    stars = resp.json()
    assert 0 < len(stars["x"]) <= 10

    blurred = frames[BLURRED]
    assert blurred["quality"]["flags"], blurred["quality"]
    assert all(not f["quality"]["flags"] for i, f in enumerate(frames) if i != BLURRED)
    assert blurred["quality"]["score"] < min(
        f["quality"]["score"] for i, f in enumerate(frames) if i != BLURRED
    )
    assert data["recommended_reference"] not in (None, blurred["id"])

    # 人工选择：剔除模糊帧、指定基准帧
    ref = frames[2]["id"]
    resp = client.put(
        f"/api/projects/{pid}/selection", json={"excluded": [blurred["id"]], "reference": ref}
    )
    assert resp.status_code == 200, resp.text
    data = _frames(client, pid)
    assert data["selection"] == {"excluded": [blurred["id"]], "reference": ref}
    assert [f["excluded"] for f in data["frames"]].count(True) == 1

    bad = client.put(f"/api/projects/{pid}/selection", json={"excluded": [ref], "reference": ref})
    assert bad.status_code == 400
    assert bad.json()["error"]["message_key"] == "errors.reference_excluded"

    # M2：对齐、堆栈与导出
    aligned = {f["alignment"]["status"] for f in data["frames"] if f["alignment"]}
    assert aligned <= {"reference", "ok", "excluded"}
    assert data["aligned_reference"] in {f["id"] for f in frames}

    # 默认输出全量天空全景：比相机画幅大，尺寸由全景视角决定
    results = client.get(f"/api/projects/{pid}/results").json()
    image = results["image"]
    panorama = client.get(f"/api/projects/{pid}/inputs/panorama").json()
    assert panorama["ready"]
    assert (image["width"], image["height"]) == (panorama["width"], panorama["height"])
    assert image["width"] >= 480
    assert image["height"] >= 320
    xml = client.get(image["dzi_url"])
    assert xml.status_code == 200
    assert f'Width="{image["width"]}"' in xml.text
    tile_url = image["dzi_url"].replace("image.dzi", "image_files/0/0_0.jpg")
    assert client.get(tile_url).headers["content-type"] == "image/jpeg"
    top_tile = image["dzi_url"].replace("image.dzi", "image_files/9/0_0.jpg")
    assert client.get(top_tile).status_code == 200
    names = sorted(f["name"] for f in results["exports"])
    assert names == ["result.jpg", "result_linear_16bit.tif"]
    for f in results["exports"]:
        resp = client.get(f["url"])
        assert resp.status_code == 200
        assert len(resp.content) == f["size"]

    events = client.get(f"/api/projects/{pid}/events").json()
    inputs = [e for e in events if e["type"] == "user.input"]
    assert [e["payload"]["kind"] for e in inputs] == ["review", "sources", "selection"]
    assert all(e["actor"] == "user" for e in inputs)


def test_changing_sources_marks_steps_stale(client: TestClient, workspace: Path) -> None:
    photos = workspace / "photos"
    paths = _write_sequence(photos, n=3)
    pid = create_project(client, workspace, template=None)["id"]
    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(p) for p in paths[:2]]})
    assert run_and_wait(client, pid)["status"] == "done"

    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(p) for p in paths]})
    summary = client.get(f"/api/projects/{pid}").json()
    assert {s["status"] for s in summary["steps"]} == {"stale"}
    stale = _frames(client, pid)  # 仍展示上次的结果，并标记为过期
    assert stale["ingested"] is False
    assert len(stale["frames"]) == 2


def test_sources_prefer_raw_and_validation(client: TestClient, workspace: Path) -> None:
    folder = workspace / "pairs"
    folder.mkdir()
    for name in ("DSC0001.ARW", "DSC0001.JPG", "DSC0002.JPG"):
        (folder / name).write_bytes(b"x")
    pid = create_project(client, workspace, template=None)["id"]

    names = lambda body: [f["name"] for f in body["files"]]  # noqa: E731
    both = client.put(
        f"/api/projects/{pid}/sources", json={"paths": [str(folder)], "prefer_raw": False}
    ).json()
    assert names(both) == ["DSC0001.ARW", "DSC0001.JPG", "DSC0002.JPG"]
    raw_first = client.put(f"/api/projects/{pid}/sources", json={"paths": [str(folder)]}).json()
    assert names(raw_first) == ["DSC0001.ARW", "DSC0002.JPG"]
    assert names(client.get(f"/api/projects/{pid}/sources").json()) == names(raw_first)

    missing = client.put(f"/api/projects/{pid}/sources", json={"paths": [str(workspace / "nope")]})
    assert missing.status_code == 400
    assert missing.json()["error"]["message_key"] == "errors.path_not_found"
    (workspace / "a.txt").write_text("x", encoding="utf-8")
    unsupported = client.put(
        f"/api/projects/{pid}/sources", json={"paths": [str(workspace / "a.txt")]}
    )
    assert unsupported.json()["error"]["message_key"] == "errors.unsupported_file"


def test_running_without_sources_fails_cleanly(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace, template=None)["id"]
    job = run_and_wait(client, pid)
    assert job["status"] == "failed"
    assert "尚未添加源文件" in job["error"]
    # VIS-07：失败的步骤与原因留在概要里，界面据此定位
    steps = {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    assert steps["ingest"]["status"] == "failed"
    assert "尚未添加源文件" in steps["ingest"]["error"]
    events = client.get(f"/api/projects/{pid}/events").json()
    finished = [e for e in events if e["type"] == "job.finished"][-1]["payload"]
    assert finished["failed_step"] == "ingest"


def test_frame_files_validate_ids(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace, template=None)["id"]
    bad_id = client.get(f"/api/projects/{pid}/frames/xyz/thumbnail", params={"key": "0" * 32})
    assert bad_id.status_code == 422
    missing = client.get(
        f"/api/projects/{pid}/frames/{'a' * 16}/thumbnail", params={"key": "0" * 32}
    )
    assert missing.status_code == 404
