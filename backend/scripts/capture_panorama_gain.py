"""在已打开的独立验收项目运行通量诊断，验证天空不变并保存去路径报告。

例：TKS_TOKEN与服务一致，--cache-dir可选，用于原生缓存文件SHA-256核对。
uv run python scripts/capture_panorama_gain.py --project <id> --out <目录>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path

import cv2
import httpx
import numpy as np

from tentaikansoku.core.panorama_gain import GainObservations, fit_star_response


def _digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8767")
    parser.add_argument("--project", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--repeatability", action="store_true", help="另存研究性孔径稳定性消融，不应用图像"
    )
    args = parser.parse_args()
    base = f"/api/projects/{args.project}"
    with httpx.Client(
        base_url=args.url, headers={"X-TKS-Token": os.environ["TKS_TOKEN"]}, timeout=60
    ) as client:
        response = client.get(f"{base}/panorama")
        response.raise_for_status()
        before = response.json()
        steps_before = client.get(base).json()["steps"]
        hashes_before = {}
        if args.cache_dir and before["atlas_key"]:
            directory = args.cache_dir / before["atlas_key"]
            hashes_before = {
                name: _digest(directory / name)
                for name in ("sky.npy", "coverage.npy", "source.npy")
            }
        submitted = client.post(f"{base}/panorama/gain-diagnostics")
        submitted.raise_for_status()
        submission = submitted.json()
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            response = client.get(f"{base}/jobs/{submission['job']['id']}")
            response.raise_for_status()
            job = response.json()
            if job["finished_at"]:
                break
            time.sleep(1)
        else:
            raise TimeoutError("诊断超时")
        if job["status"] != "done":
            raise RuntimeError("诊断任务失败，请检查任务日志")
        output = client.get(f"{base}/panorama/outputs/{submission['cache_key']}").json()
        report = output["gain_diagnostic"]
        after = client.get(f"{base}/panorama").json()
        unchanged = (
            before["atlas_key"] == after["atlas_key"] and before["settings"] == after["settings"]
        )
        unchanged &= steps_before == client.get(base).json()["steps"]
        hashes_after = {}
        if hashes_before:
            hashes_after = {
                name: _digest(args.cache_dir / before["atlas_key"] / name) for name in hashes_before
            }
            unchanged &= hashes_before == hashes_after
        if not unchanged or report["applied"]:
            raise AssertionError("诊断改变了输入设置或天空缓存")
        args.out.mkdir(parents=True, exist_ok=True)
        if after.get("gain_preview_url"):
            response = client.get(after["gain_preview_url"])
            response.raise_for_status()
            preview = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
            if preview is None:
                raise ValueError("测光预览无效")
            ok, jpeg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                raise ValueError("测光预览编码失败")
            (args.out / "01-measured-stars.jpg").write_bytes(jpeg.tobytes())
        (args.out / "gain-diagnostic.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        summary = {
            "job": {k: job[k] for k in ("status", "created_at", "finished_at")},
            "unchanged": unchanged,
            "native_sha256_before": hashes_before,
            "native_sha256_after": hashes_after,
        }
        (args.out / "gain-invariance.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        if args.repeatability:
            measurement = next(f for f in output["exports"] if f["name"] == "measurements.npz")
            response = client.get(measurement["url"])
            response.raise_for_status()
            with np.load(BytesIO(response.content)) as table:
                data = GainObservations(
                    **{
                        k: table[k]
                        for k in ("frame", "star", "radius_squared", "flux", "snr", "growth")
                    },
                    growth_error=table.get("growth_error", None),
                )
            tracks = [np.flatnonzero(data.star == star) for star in np.unique(data.star)]
            shared = [ids for ids in tracks if len(ids) >= 3]
            spans = np.array([np.ptp(np.log(data.growth[ids])) for ids in shared])
            ablation = fit_star_response(
                replace(data, growth=np.full(len(data.star), 0.98), growth_error=None),
                len(report["frame_ids"]),
                anchor=report["frame_ids"].index(report["anchor"]),
            )
            repeatability = {
                "warning": (
                    "Research ablation only: bypassing the cross-frame aperture-growth filter. "
                    "Never applied to images."
                ),
                "tracks": len(tracks),
                "shared_three_frames": len(shared),
                "rejected_variable_growth": int(np.sum(spans > 0.03)),
                "growth_log_span_quantiles": np.quantile(spans, [0.1, 0.5, 0.9]).tolist()
                if len(spans)
                else [],
                "ablation": asdict(ablation),
                "fixed_span_fit_same_measurements": asdict(
                    fit_star_response(
                        replace(data, growth_error=None),
                        len(report["frame_ids"]),
                        anchor=report["frame_ids"].index(report["anchor"]),
                    )
                ),
                "noise_aware_fit_same_measurements": asdict(
                    fit_star_response(
                        data,
                        len(report["frame_ids"]),
                        anchor=report["frame_ids"].index(report["anchor"]),
                    )
                ),
            }
            (args.out / "measurement-repeatability.json").write_text(
                json.dumps(repeatability, indent=2) + "\n", encoding="utf-8"
            )
        print(
            json.dumps(
                {
                    "reason": report["fit"]["reason"],
                    "measured": sum(report["measured"]),
                    "unchanged": unchanged,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
