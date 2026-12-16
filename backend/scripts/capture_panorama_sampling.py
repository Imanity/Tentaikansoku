"""复用指定验收项目的几何，生成共享背景采样 / 边缘报告与正式PNG16。

在backend下运行；项目须已完成分析、蒙版和天空全景。只在项目缓存写产物，
报告不记录项目路径。--projects只接受明确指定的项目，不扫描源片目录。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from capture_acceptance import _to_jpeg, _wait


def _atlas(root: Path, key: str) -> tuple[Path, dict[str, Any]]:
    directory = root / "cache" / "artifacts" / key
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    return directory, manifest["outputs"]["atlas"]["data"]


def capture(
    client: httpx.Client, root: Path, out: Path, baseline_key: str | None = None
) -> dict[str, Any]:
    """核对同项目几何、原生覆盖、实际输出范围与诊断序列化。"""
    opened = client.post("/api/projects/open", json={"path": str(root)})
    opened.raise_for_status()
    pid = opened.json()["id"]
    before = _atlas(root, baseline_key) if baseline_key else None
    for manifest in (
        () if before else sorted((root / "cache" / "artifacts").glob("*/manifest.json"))
    ):
        data = json.loads(manifest.read_text(encoding="utf-8")).get("outputs", {})
        atlas = data.get("atlas", {}).get("data", {})
        photo = atlas.get("photometry") or {}
        regional = (photo.get("shared_validation") or {}).get("regional") or {}
        if regional and not regional.get("sampling"):
            before = manifest.parent, atlas
            break
    response = client.post(
        f"/api/projects/{pid}/panorama/build",
        json={"photometric": "shared", "fusion": "select", "max_frames": 1},
    )
    response.raise_for_status()
    assert _wait(client, pid, response.json()["job"]["id"], 1800)["status"] == "done"
    info = client.get(f"/api/projects/{pid}/panorama").json()
    directory, atlas = _atlas(root, info["atlas_key"])
    photo = atlas["photometry"]
    regional = photo["shared_validation"]["regional"]
    out.mkdir(parents=True, exist_ok=True)
    for name, url in (
        ("atlas", info["preview_url"]),
        ("validation", info["photometry_regional_preview_url"]),
    ):
        _to_jpeg(client.get(url).content, out / f"{name}.jpg")
    sky = np.load(directory / atlas["file"], mmap_mode="r")
    coverage = np.load(directory / atlas["coverage_file"], mmap_mode="r")
    valid = coverage > 0
    values = (sky[valid] + photo["pedestal"]) * photo["output_scale"]
    report: dict[str, Any] = {
        "atlas_key": info["atlas_key"],
        "width": info["width"],
        "height": info["height"],
        "included": len(info["frames"]),
        "model": photo["model"],
        "reason": photo["shared_reason"],
        "pedestal": photo["pedestal"],
        "output_scale": photo["output_scale"],
        "effective_negative_fraction": float(np.mean(np.any(values < 0, axis=1))),
        "effective_over_one_fraction": float(np.mean(np.any(values > 1, axis=1))),
        "regional": regional,
        "native_hashes": {
            name: hashlib.sha256((directory / atlas[name]).read_bytes()).hexdigest()
            for name in ("source_file", "coverage_file")
        },
        "exports": [],
    }
    if before is not None:
        report["same_cached_geometry"] = atlas["geometry"] == before[1]["geometry"]
        report["source_coverage_unchanged"] = all(
            (before[0] / before[1][name]).read_bytes() == (directory / atlas[name]).read_bytes()
            for name in ("source_file", "coverage_file")
        )
        original = np.load(before[0] / before[1]["file"], mmap_mode="r")
        report["native_rgb_unchanged"] = np.array_equal(original, sky)
    for name, ground in (("sky", None), ("ground", info["frames"][2]["id"])):
        response = client.post(
            f"/api/projects/{pid}/panorama/views",
            json={
                "atlas_key": info["atlas_key"],
                "view": {"width": 1600, "height": 900, "ground_frame": ground},
                "export": True,
                "format": "png16",
            },
        )
        response.raise_for_status()
        submitted = response.json()
        assert _wait(client, pid, submitted["job"]["id"], 1800)["status"] == "done"
        rendered = client.get(
            f"/api/projects/{pid}/panorama/outputs/{submitted['preview_key']}"
        ).json()
        _to_jpeg(client.get(rendered["preview_url"]).content, out / f"{name}.jpg")
        preview = root / "cache" / "artifacts" / submitted["preview_key"]
        image = np.load(preview / "view.npy", mmap_mode="r")
        alpha = np.load(preview / "alpha.npy", mmap_mode="r")
        selected = alpha > 0
        assert np.isfinite(image).all()
        assert np.all(image[~selected] == 0)
        assert image.min() >= 0
        assert image.max() <= 1
        exported = client.get(
            f"/api/projects/{pid}/panorama/outputs/{submitted['cache_key']}"
        ).json()["exports"]
        png = next(f for f in exported if f["format"] == "png16")
        decoded = cv2.imdecode(
            np.frombuffer(client.get(png["url"]).content, np.uint8), cv2.IMREAD_UNCHANGED
        )
        assert decoded.dtype == np.uint16
        assert decoded.shape == (900, 1600, 4)
        assert np.all(decoded[decoded[:, :, 3] == 0, :3] == 0)
        metadata = next(f for f in exported if f["format"] == "metadata")
        sources = client.get(metadata["url"]).json()
        assert sources["photometry"]["shared_validation"]["regional"] == regional
        report["exports"].append(
            {
                "name": name,
                "width": 1600,
                "height": 900,
                "dtype": "uint16",
                "channels": 4,
                "transparent": int(np.count_nonzero(decoded[:, :, 3] == 0)),
                "sampling_metadata_matches": True,
                "valid": True,
            }
        )
    (out / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--projects", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline-keys", nargs="*", help="与项目一一对应的旧天空缓存键")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--token", default=os.environ.get("TKS_TOKEN", ""))
    args = parser.parse_args()
    if args.baseline_keys is not None and len(args.baseline_keys) != len(args.projects):
        parser.error("--baseline-keys必须与--projects数量一致")
    with httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}",
        headers={"X-TKS-Token": args.token},
        timeout=300,
    ) as client:
        for index, root in enumerate(args.projects):
            report = capture(
                client,
                root,
                args.out / f"group-{index + 1}",
                args.baseline_keys[index] if args.baseline_keys else None,
            )
            region = report["regional"]
            print(
                json.dumps(
                    {
                        "group": index + 1,
                        "model": report["model"],
                        "regions": [region[k] for k in ("supported", "unsupported", "worsened")],
                        "edges": [
                            region[k]
                            for k in (
                                "boundary_supported",
                                "boundary_unsupported",
                                "boundary_worsened",
                            )
                        ],
                        "negative": report["effective_negative_fraction"],
                    }
                )
            )


if __name__ == "__main__":
    main()
