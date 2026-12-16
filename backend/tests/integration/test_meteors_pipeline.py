"""M4：流星识别 → 天空堆栈剔除瞬态目标 → 合成后贴回流星；审核只重算贴回与导出。"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tentaikansoku.core.align.transform import RotationTransform
from tentaikansoku.pipeline.meteors import MeteorCandidates, MeteorFeatures
from tentaikansoku.testing.files import SyntheticExif, write_synthetic_jpeg
from tentaikansoku.testing.synthetic import (
    RenderOptions,
    SkySpec,
    Transient,
    TransientSpec,
    plan_transients,
    sky_frame,
    sky_truth,
    transient_layer,
)

from .api_helpers import create_project, run_and_wait, view_points, wait_job

# 与真实代理图（长边约 2000 像素）接近的尺度：JPEG 半尺寸解码后代理图为 640 × 420
SPEC = SkySpec(
    1280,
    840,
    focal_35mm=14.0,
    k1=-0.02,
    interval_s=30.0,
    n_stars=3000,
    seed=4,
    trees=3,
    render=RenderOptions(psf_sigma=1.3, gradient=0.0, read_noise=0.004),
)
N, STEP = 9, 6
TRANSIENTS = plan_transients(
    SPEC, N, TransientSpec(meteors=3, planes=0, satellites=1, seed=2, meteor_peak=(0.12, 0.25))
)


def _write_sequence(folder: Path) -> None:
    folder.mkdir()
    for i in range(N):
        frame = sky_frame(i * STEP, SPEC)[0] + transient_layer(SPEC, i * STEP, _at(i))
        seconds = 12 + i * STEP * 30
        exif = SyntheticExif(
            datetime_original=f"2026:08:12 20:{seconds // 60:02d}:{seconds % 60:02d}",
            focal_35mm=14,
        )
        write_synthetic_jpeg(folder / f"SKY_{i:03d}.jpg", frame, exif=exif)


def _at(i: int) -> list[Transient]:
    """瞬态目标按照片序号排布（sky_frame 的帧号是 i × STEP）。"""
    return [
        Transient(t.kind, tuple(f * STEP for f in t.frames), t.segments, t.peak)
        for t in TRANSIENTS
        if i in t.frames
    ]


def _to_reference(seg: tuple[float, float, float, float], frame: int, ref: int) -> np.ndarray:
    r = sky_truth(SPEC, frame * STEP, reference=ref * STEP).rotation
    x, y = RotationTransform(SPEC.camera, r).to_reference(np.array(seg[0::2]), np.array(seg[1::2]))
    return np.array([x[0], y[0], x[1], y[1]])


def _near(c: dict[str, Any], seg: np.ndarray) -> bool:
    cx, cy = (c["x0"] + c["x1"]) / 2, (c["y0"] + c["y1"]) / 2
    x0, y0, x1, y1 = seg
    length = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    perp = abs(-(cx - x0) * uy + (cy - y0) * ux)
    along = (cx - x0) * ux + (cy - y0) * uy
    return perp < 12 and -20 < along < length + 20


def _line_mean(image: np.ndarray, points: np.ndarray) -> float:
    xs = np.round(points[0]).astype(int)
    ys = np.round(points[1]).astype(int)
    return float(np.asarray(image[ys, xs], dtype=np.float32).mean())


def _image(root: Path, key: str) -> np.ndarray:
    return np.load(root / "cache" / "artifacts" / key / "result.npy", mmap_mode="r")


def test_meteors_are_rejected_from_stack_and_pasted(
    client: TestClient, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert sum(t.kind == "meteor" for t in TRANSIENTS) == 3
    photos = workspace / "photos"
    _write_sequence(photos)
    project = create_project(client, workspace, template=None)
    pid, root = project["id"], Path(project["path"])
    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(photos)]})
    client.put(f"/api/projects/{pid}/review-policy", json={"policy": "never"})
    assert run_and_wait(client, pid, timeout=240)["status"] == "done"

    frames = client.get(f"/api/projects/{pid}/frames").json()
    ref = next(f["index"] for f in frames["frames"] if f["id"] == frames["aligned_reference"])
    listing = client.get(f"/api/projects/{pid}/meteors").json()
    assert listing["fresh"]
    assert listing["frames_checked"] == N
    candidates = listing["candidates"]
    steps = client.get(f"/api/projects/{pid}").json()["steps"]
    meteor_step = next(step for step in steps if step["id"] == "meteors")
    folder = root / "cache" / "artifacts" / meteor_step["cache_key"]
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    artifact = MeteorCandidates.model_validate(manifest["outputs"]["candidates"]["data"])
    assert artifact.features_file is not None
    features = MeteorFeatures.model_validate_json(
        (folder / artifact.features_file).read_text(encoding="utf-8")
    )
    assert len(features.streaks) == len(candidates)
    assert features.proxy_width == 640
    assert features.association_tolerance > 0
    progress = [
        e["payload"]
        for e in client.get(f"/api/projects/{pid}/events").json()
        if e["type"] == "step.progress" and e["step"] == "meteors"
    ]
    assert {"检测线状目标", "关联跨帧轨迹", "分类流星候选", "生成审核图", "保存识别结果"} <= {
        p["message"] for p in progress
    }
    fractions = [p["fraction"] for p in progress]
    assert fractions == sorted(fractions)
    assert all(f < 1 for f in fractions[:-1])
    assert fractions[-1] == 1

    decodes = 0
    original_decode = cv2.imdecode

    def count_decode(*args: Any, **kwargs: Any) -> Any:
        nonlocal decodes
        decodes += 1
        return original_decode(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cv2, "imdecode", count_decode)
        assert (
            run_and_wait(client, pid, target="meteors", force=True, timeout=240)["status"] == "done"
        )
    assert decodes == len({c["frame_id"] for c in candidates}) + 1  # 每帧一次 + 总览

    meteor_segments = []
    for t in TRANSIENTS:
        for frame, seg in zip(t.frames, t.segments, strict=True):
            ref_seg = _to_reference(seg, frame, ref)
            hits = [c for c in candidates if c["frame_index"] == frame and _near(c, ref_seg)]
            if t.kind == "meteor":
                assert hits, f"流星漏检：第 {frame} 帧"
                assert hits[0]["kind"] == "meteor"
                assert hits[0]["accepted"]
                meteor_segments.append((ref_seg, hits[0]))
            else:
                assert all(c["kind"] != "meteor" for c in hits)
                assert not any(c["accepted"] for c in hits)
    crop = client.get(meteor_segments[0][1]["crop_url"])
    assert crop.headers["content-type"] == "image/jpeg"

    # 全部候选（流星与卫星）都从天空堆栈中剔除
    rejected_segments = [
        e["payload"]["value"]
        for e in client.get(f"/api/projects/{pid}/events").json()
        if e["type"] == "metric"
        and e["step"] == "stack"
        and e["payload"]["name"] == "rejected_segments"
    ]
    assert rejected_segments
    assert rejected_segments[-1] >= len(meteor_segments) + 1
    steps = {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    # 流星按星空对齐贴到全景：基准帧坐标的位置逐点换算到输出视角
    meteor_segments = [
        (view_points(root, steps["view"]["cache_key"], seg), hit) for seg, hit in meteor_segments
    ]
    sky = _image(root, steps["stack"]["cache_key"])
    final = _image(root, steps["paste"]["cache_key"])
    composed = _image(root, steps["compose"]["cache_key"])
    before_paste = _image(root, steps["stars"]["cache_key"])
    # 贴回后的结果在流星处明显更亮；合成图的天空就是天空堆栈
    for seg, _ in meteor_segments:
        lifted = _line_mean(final, seg) - _line_mean(before_paste, seg)
        assert lifted > 0.05
        assert abs(_line_mean(sky, seg) - _line_mean(composed, seg)) < 0.02

    # 局部草稿预览不保存设置或覆盖正式结果；只运行临时代理图，统计缓存可共用。
    project_bytes = (root / "project.json").read_bytes()
    preview_url = f"/api/projects/{pid}/result-previews"
    draft = {
        "candidate": meteor_segments[0][1]["id"],
        "gain": 0.6,
        "strength": 0.7,
        "edits": {meteor_segments[0][1]["id"]: {"enabled": False}},
        "expected_key": steps["paste"]["cache_key"],
    }
    first = client.post(preview_url, json=draft)
    assert first.status_code == 202, first.text
    created = first.json()
    assert created["job"]["scale"] == "proxy"
    assert wait_job(client, pid, created["job"]["id"], timeout=120)["status"] == "done"
    detail = client.get(f"{preview_url}/{created['cache_key']}").json()
    assert detail["width"] <= 768
    assert detail["height"] <= 512
    assert client.get(detail["result_url"]).headers["content-type"] == "image/png"
    assert client.get(detail["before_url"]).status_code == 200
    second = client.post(preview_url, json={**draft, "gain": 0.8}).json()
    assert wait_job(client, pid, second["job"]["id"], timeout=120)["status"] == "done"
    assert second["cache_key"] != created["cache_key"]
    preview_events = client.get(f"/api/projects/{pid}/events").json()
    assert any(
        e["job_id"] == second["job"]["id"]
        and e.get("step") == "result_stats"
        and e["payload"].get("status") == "cached"
        for e in preview_events
    )
    assert (root / "project.json").read_bytes() == project_bytes
    same = {s["id"]: s["cache_key"] for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    assert same == {k: v["cache_key"] for k, v in steps.items()}
    assert client.get(f"/api/projects/{pid}/results").json()["exports_fresh"]
    # 切回较早的缓存预览也更新最近使用记录，清理未使用缓存不能删掉刚显示的预览。
    replay = client.post(preview_url, json=draft).json()
    assert wait_job(client, pid, replay["job"]["id"], timeout=120)["status"] == "done"
    assert replay["cache_key"] == created["cache_key"]
    assert (
        client.post(f"/api/projects/{pid}/cache/clean", json={"scope": "unused"}).status_code == 200
    )
    assert client.get(f"{preview_url}/{created['cache_key']}").status_code == 200
    assert client.post(preview_url, json={**draft, "expected_key": "0" * 32}).status_code == 409

    # 慢预览保留单项目互斥，且可通过原取消 API 退出，不改正式步骤状态。
    started = threading.Event()
    # OpContext 仅公开 check_cancelled；使用独立放行事件避免依赖具体实现。
    release = threading.Event()

    def blocked(_self: Any, ctx: Any, *_args: Any) -> None:
        started.set()
        while not release.wait(0.01):
            ctx.check_cancelled()

    with monkeypatch.context() as patch:
        patch.setattr(
            "tentaikansoku.pipeline.operators.result_preview.ResultPreviewOperator.run", blocked
        )
        pending = client.post(preview_url, json={**draft, "gain": 0.9}).json()
        assert started.wait(3)
        try:
            assert client.post(preview_url, json=draft).status_code == 409
            client.delete(f"/api/projects/{pid}/jobs/{pending['job']['id']}")
            assert wait_job(client, pid, pending["job"]["id"], timeout=10)["status"] == "cancelled"
        finally:
            release.set()
    assert (root / "project.json").read_bytes() == project_bytes

    # 结果页精修只重算最终合成；若错误地重新提取，禁止解码的桩会立即使任务失败。
    original_final = final.copy()
    rejected_seg, rejected = meteor_segments[0]
    refinement_url = f"/api/projects/{pid}/inputs/meteor-refinement"
    results_info = client.get(f"/api/projects/{pid}/results").json()
    assert results_info["meteors_fresh"]
    assert rejected["id"] in {m["candidate"] for m in results_info["meteors"]}
    extract_key = steps["extract"]["cache_key"]
    with monkeypatch.context() as patch:

        def no_decode(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("结果精修不得解码源片")

        patch.setattr("tentaikansoku.pipeline.operators.meteor_extract.load_linear", no_decode)
        assert (
            client.put(
                refinement_url, json={"edits": {rejected["id"]: {"enabled": False}}}
            ).status_code
            == 200
        )
        stale = {s["id"]: s["status"] for s in client.get(f"/api/projects/{pid}").json()["steps"]}
        assert [s for s, status in stale.items() if status != "done"] == ["paste", "export"]
        assert not client.get(f"/api/projects/{pid}/results").json()["exports_fresh"]
        assert run_and_wait(client, pid, timeout=240)["status"] == "done"
        refined_steps = {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}
        assert refined_steps["extract"]["cache_key"] == extract_key
        hidden = _image(root, refined_steps["paste"]["cache_key"])
        assert abs(_line_mean(hidden, rejected_seg) - _line_mean(before_paste, rejected_seg)) < 0.01
        assert client.put(refinement_url, json={"edits": {}}).status_code == 200
        assert run_and_wait(client, pid, timeout=240)["status"] == "done"
        restored = {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}
        assert np.array_equal(_image(root, restored["paste"]["cache_key"]), original_final)

    # 识别审核另行改变提取集合，不影响天空堆栈。
    rejected_seg, rejected = meteor_segments[0]
    client.put(
        f"/api/projects/{pid}/inputs/meteor-review",
        json={"decisions": {rejected["id"]: "reject"}},
    )
    stale = {s["id"]: s["status"] for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    assert [s for s, status in stale.items() if status != "done"] == ["extract", "paste", "export"]
    export = client.get(f"/api/projects/{pid}/steps/export/params").json()["values"]
    client.put(f"/api/projects/{pid}/steps/export/params", json={**export, "meteor_layer": True})
    assert run_and_wait(client, pid, timeout=240)["status"] == "done"
    steps = {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    final = _image(root, steps["paste"]["cache_key"])
    assert abs(_line_mean(final, rejected_seg) - _line_mean(before_paste, rejected_seg)) < 0.01
    listing = client.get(f"/api/projects/{pid}/meteors").json()
    entry = next(c for c in listing["candidates"] if c["id"] == rejected["id"])
    assert (entry["decision"], entry["accepted"]) == ("reject", False)
    names = {f["name"] for f in client.get(f"/api/projects/{pid}/results").json()["exports"]}
    assert "meteors_linear_16bit.tif" in names


def test_meteor_review_validation(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace, template=None)["id"]
    url = f"/api/projects/{pid}/inputs/meteor-review"
    assert client.put(url, json={"decisions": {"0123456789ab": "accept"}}).status_code == 200
    assert client.get(url).json() == {"decisions": {"0123456789ab": "accept"}}
    bad = client.put(url, json={"decisions": {"../x": "accept"}})
    assert bad.json()["error"]["message_key"] == "errors.invalid_meteor_id"
    assert client.put(url, json={"decisions": {"0123456789ab": "maybe"}}).status_code == 422
    assert client.get(f"/api/projects/{pid}/meteors").json()["candidates"] == []
    events = client.get(f"/api/projects/{pid}/events").json()
    assert any(
        e["type"] == "user.input" and e["payload"]["kind"] == "meteor_review" for e in events
    )


def test_meteor_refinement_validation_and_persistence(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace, template=None)["id"]
    url = f"/api/projects/{pid}/inputs/meteor-refinement"
    assert client.get(url).json() == {"edits": {}}
    edit = {"0123456789ab": {"enabled": False, "gain": 0.5}}
    assert client.put(url, json={"edits": edit}).json() == {"edits": edit}
    assert client.get(url).json() == {"edits": edit}
    assert client.put(url, json={"edits": {"../x": {}}}).status_code == 400
    for gain in (-1, 3.1, "NaN"):
        assert client.put(url, json={"edits": {"0123456789ab": {"gain": gain}}}).status_code == 422
    assert client.get(url).json() == {"edits": edit}
    events = client.get(f"/api/projects/{pid}/events").json()
    assert any(
        e["actor"] == "user" and e["payload"].get("kind") == "meteor_refinement" for e in events
    )


def test_result_preview_needs_fresh_completed_result(client: TestClient, workspace: Path) -> None:
    pid = create_project(client, workspace, template=None)["id"]
    url = f"/api/projects/{pid}/result-previews"
    assert client.post(url, json={}).status_code == 409
    assert client.post(url, json={"gain": 3.1}).status_code == 422
    assert client.post(url, json={"strength": -0.1}).status_code == 422
    assert client.post(url, json={"candidate": "../x"}).status_code == 422
