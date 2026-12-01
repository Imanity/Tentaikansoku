"""IMP-03：FITS 序列导入、解码、质量分析，按 DATE-OBS 排序。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from tentaikansoku.core.io.fits import write_fits
from tentaikansoku.testing.synthetic import RenderOptions, SequenceSpec, sequence_frame

from .api_helpers import create_project, run_and_wait


def test_fits_sequence_is_imported_and_analyzed(client: TestClient, workspace: Path) -> None:
    folder = workspace / "fits"
    folder.mkdir()
    spec = SequenceSpec(width=320, height=240, n_stars=120, seed=5, render=RenderOptions())
    # 文件名顺序与拍摄时间相反：导入后应按 DATE-OBS 排序
    for i in range(3):
        frame, _ = sequence_frame(i, spec)
        write_fits(
            folder / f"L_{2 - i:02d}.fits",
            frame,
            bitpix=16,
            cards={"DATE-OBS": f"2026-08-12T11:0{i}:00", "EXPTIME": 30.0, "FOCALLEN": 135.0},
        )
    pid = create_project(client, workspace, template=None)["id"]
    sources = client.put(f"/api/projects/{pid}/sources", json={"paths": [str(folder)]}).json()
    assert len(sources["files"]) == 3
    assert run_and_wait(client, pid, target="analyze")["status"] == "done"
    frames = client.get(f"/api/projects/{pid}/frames").json()["frames"]
    assert [f["name"] for f in frames] == ["L_02.fits", "L_01.fits", "L_00.fits"]
    assert {f["kind"] for f in frames} == {"fits"}
    assert frames[0]["metadata"]["exposure_s"] == 30.0
    # 质量分析在 FITS 上照常进行（合成星场较暗，检出的星不多）
    assert all(f["quality"]["star_count"] > 0 and f["quality"]["fwhm"] for f in frames)
    thumb = client.get(frames[0]["thumbnail_url"])
    assert thumb.headers["content-type"] == "image/jpeg"
