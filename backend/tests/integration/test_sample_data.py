"""真实样张检查（ADR-0005 兼容矩阵）。设置 ``TKS_SAMPLE_DATA`` 指向样例根目录时运行。

每次只取少量文件（默认每个文件夹 2 张 RAW），避免大目录拖慢测试。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tentaikansoku.core.calibration import CalibrationFrames
from tentaikansoku.core.hotpixels import HotPixelMap
from tentaikansoku.core.io import (
    RAW_EXTENSIONS,
    load_linear,
    load_luminance,
    probe_source,
    read_cfa,
    read_cfa_black,
)
from tentaikansoku.core.io.raw import decode_raw
from tentaikansoku.core.quality import frame_metrics
from tentaikansoku.core.stars.detect import detect_stars

from .api_helpers import create_project, run_and_wait

pytestmark = pytest.mark.sample_data

_PER_FOLDER = 2
_MAX_FOLDERS = 8


def _sample_raws() -> list[Path]:
    root = os.environ.get("TKS_SAMPLE_DATA")
    if not root or not Path(root).is_dir():
        return []
    folders = [Path(root), *sorted(p for p in Path(root).iterdir() if p.is_dir())]
    picked: list[Path] = []
    for folder in folders[:_MAX_FOLDERS]:
        raws = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in RAW_EXTENSIONS
        )
        picked.extend(raws[:_PER_FOLDER])
    return picked


SAMPLES = _sample_raws()


@pytest.mark.skipif(not SAMPLES, reason="未设置 TKS_SAMPLE_DATA 或其中没有 RAW 样张")
@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name)
def test_raw_sample_decodes_consistently(path: Path) -> None:
    probe = probe_source(path, thumbnail_size=400)
    assert probe.kind == "raw"
    assert probe.metadata.make
    assert probe.metadata.model
    assert probe.metadata.exposure_s
    assert probe.metadata.iso

    if probe.thumbnail is not None:  # 内嵌预览与解码结果方向一致
        th, tw = probe.thumbnail.shape[:2]
        assert (tw >= th) == (probe.width >= probe.height)

    half = load_linear(path, half_size=True)
    assert half.dtype == np.float32
    assert half.shape[2] == 3
    assert abs(half.shape[1] - probe.width / 2) <= 1
    assert abs(half.shape[0] - probe.height / 2) <= 1
    # 裁掉无效区后不应有大片全黑的边（ILCE-7M5 未裁切时右 / 下边是无效像素）
    for edge in (half[:, -4:], half[-4:, :], half[:, :4], half[:4, :]):
        assert float(np.median(edge)) > 0.0

    lum = load_luminance(path, binning=2)
    assert lum.shape == half.shape[:2] or abs(lum.shape[0] - half.shape[0]) <= 1
    metrics = frame_metrics(detect_stars(lum), pixel_scale=2)
    assert metrics.star_count > 50


@pytest.mark.skipif(not SAMPLES, reason="未设置 TKS_SAMPLE_DATA 或其中没有 RAW 样张")
def test_hot_pixel_repair_reaches_decoded_image() -> None:
    path = SAMPLES[0]
    cfa = read_cfa(path)
    assert cfa is not None
    assert cfa.dtype == np.uint16
    probe = probe_source(path, thumbnail_size=64)
    assert sorted(cfa.shape) == sorted((probe.height, probe.width))  # 传感器方向的有效区

    plain = load_linear(path, half_size=True)
    y, x = cfa.shape[0] // 2, cfa.shape[1] // 2
    spots = np.array([[y + dy, x + dx] for dy in range(0, 40, 4) for dx in range(0, 40, 4)])
    fixed = load_linear(
        path, half_size=True, hot_pixels=HotPixelMap(spots.astype(np.int32), cfa.shape)
    )
    assert not np.array_equal(plain, fixed)
    other = HotPixelMap(spots.astype(np.int32), (cfa.shape[0] + 2, cfa.shape[1]))
    assert np.array_equal(plain, load_linear(path, half_size=True, hot_pixels=other))


@pytest.mark.skipif(not SAMPLES, reason="未设置 TKS_SAMPLE_DATA 或其中没有 RAW 样张")
def test_raw_calibration_is_applied_before_demosaicing(tmp_path: Path) -> None:
    """暗场 = 黑电平、平场 = 0.5：校准后的结果应约为不校准时的两倍。"""
    path = SAMPLES[0]
    found = read_cfa_black(path)
    assert found is not None
    cfa, black = found
    h, w = cfa.shape
    dark = np.tile(black, (h // 2 + 1, w // 2 + 1))[:h, :w].astype(np.float32)
    np.save(tmp_path / "dark.npy", dark)
    np.save(tmp_path / "flat.npy", np.full((h, w), 0.5, np.float32))
    frames = CalibrationFrames(
        (h, w), dark=str(tmp_path / "dark.npy"), flat=str(tmp_path / "flat.npy")
    )
    base = decode_raw(path, half_size=True).astype(np.float64)
    calibrated = decode_raw(path, half_size=True, calibration=frames).astype(np.float64)
    usable = (base > 200) & (base < 20000)  # 避开黑与饱和
    ratio = float(np.median(calibrated[usable] / base[usable]))
    assert abs(ratio - 2.0) < 0.1
    mismatched = CalibrationFrames((h + 2, w), dark=str(tmp_path / "dark.npy"))
    np.testing.assert_array_equal(decode_raw(path, half_size=True, calibration=mismatched), base)
    # 镜头暗角增益在去马赛克之后相乘（与传感器尺寸无关）
    np.save(tmp_path / "gain.npy", np.full((8, 12), 1.5, np.float32))
    gained = decode_raw(
        path,
        half_size=True,
        calibration=CalibrationFrames((0, 0), vignetting=str(tmp_path / "gain.npy")),
    ).astype(np.float64)
    assert abs(float(np.median(gained[usable] / base[usable])) - 1.5) < 0.05


@pytest.mark.skipif(len(SAMPLES) < 2, reason="需要至少两张 RAW 样张")
def test_calibrate_step_builds_masters_from_raw(client: TestClient, workspace: Path) -> None:
    """用一张样张当作「暗场」走一遍校准步骤：生成主暗场、预览与热像素，解码步骤使用它。"""
    light, dark = SAMPLES[0], SAMPLES[1]
    pid = create_project(client, workspace, template=None)["id"]
    client.put(f"/api/projects/{pid}/sources", json={"paths": [str(light)]})
    info = client.put(
        f"/api/projects/{pid}/inputs/calibration", json={"darks": [str(dark)], "flats": []}
    ).json()
    assert [f["name"] for f in info["darks"]] == [dark.name]
    assert run_and_wait(client, pid, target="decode", timeout=600)["status"] == "done"
    steps = {s["id"]: s for s in client.get(f"/api/projects/{pid}").json()["steps"]}
    assert steps["calibrate"]["status"] == "done"
    previews = {p["name"] for p in steps["calibrate"]["previews"]}
    assert "dark" in previews
    events = client.get(f"/api/projects/{pid}/events").json()
    metrics = {
        e["payload"]["name"]: e["payload"]["value"]
        for e in events
        if e["type"] == "metric" and e["step"] == "calibrate"
    }
    assert metrics["dark_frames"] == 1
    logs = [e["payload"]["msg"] for e in events if e["type"] == "log" and e["step"] == "decode"]
    assert "使用校准" in logs
    cal_logs = [
        e["payload"]["msg"] for e in events if e["type"] == "log" and e["step"] == "calibrate"
    ]
    if "匹配到镜头" in cal_logs:  # 样张的镜头在 lensfun 数据库中
        assert "lens_k1" in metrics
        if any(m.startswith("相机已在 RAW 中做了暗角补偿") for m in cal_logs):
            assert "vignetting" not in previews  # auto：机身已补偿（如 Sony 周边光量补偿）
        else:
            assert "vignetting" in previews
            assert metrics["vignetting_corner_gain"] > 1.0
