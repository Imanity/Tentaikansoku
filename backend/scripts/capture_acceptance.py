"""里程碑验收：在运行中的服务上跑一遍管线，把各步骤的预览图（关键步骤截图）与指标存入验收目录。

用法（在 backend/ 下，先启动 ``uv run tks serve`` 并设置同一个 ``TKS_TOKEN``）::

    uv run python scripts/capture_acceptance.py --out ../docs/acceptance/M3 \
        --sources <文件或文件夹> [<更多>...] [--name m3-acceptance]

输出：

- ``NN_<步骤>_<预览名>.jpg``：各步骤的预览（长边 ≤ 1600 的 JPEG），按管线顺序编号；
- ``summary.json``：步骤状态与耗时、步骤级指标、帧数。只记录源文件名，不记录本机路径。

项目建在系统临时目录下，不写入仓库。界面截图（帧视图、质量曲线、结果视图等）另行在浏览器中截取，
见 docs/acceptance/README.md。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from panorama_background_capture import capture_background_comparison

_MAX_EDGE = 1600
_JPEG_QUALITY = 88


def _to_jpeg(png: bytes, target: Path) -> None:
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"无法解码预览图：{target.name}")
    h, w = image.shape[:2]
    scale = min(1.0, _MAX_EDGE / max(h, w))
    if scale < 1.0:
        image = cv2.resize(
            image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
    if not ok:
        raise RuntimeError(f"JPEG 编码失败：{target.name}")
    target.write_bytes(buf.tobytes())


def _wait(client: httpx.Client, pid: str, job_id: str, timeout: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job: dict[str, Any] = client.get(f"/api/projects/{pid}/jobs/{job_id}").json()
        if job["finished_at"]:
            return job
        time.sleep(1.0)
    raise TimeoutError("任务超时未结束")


def _events(client: httpx.Client, pid: str) -> list[dict[str, Any]]:
    """分页读取项目的全部事件。"""
    events: list[dict[str, Any]] = []
    since = 0
    while True:
        resp = client.get(f"/api/projects/{pid}/events", params={"since": since, "limit": 1000})
        resp.raise_for_status()
        batch: list[dict[str, Any]] = resp.json()
        if not batch:
            return events
        events.extend(batch)
        since = batch[-1]["seq"]


def _capture_panorama(
    client: httpx.Client,
    pid: str,
    out: Path,
    timeout: float,
    mode: str = "offset",
    fusion: str = "select",
) -> None:
    """采集天空全景及时间轴两端的正式后端代理产物。"""
    response = client.post(
        f"/api/projects/{pid}/panorama/build",
        json={"photometric": mode, "fusion": fusion, "max_frames": 1},
    )
    response.raise_for_status()
    build = response.json()
    job_ids = {build["job"]["id"]}
    job = _wait(client, pid, build["job"]["id"], timeout)
    if job["status"] != "done":
        raise RuntimeError(f"全景生成失败：{job.get('error')}")
    info = client.get(f"/api/projects/{pid}/panorama").json()
    _to_jpeg(client.get(info["preview_url"]).content, out / "17_panorama_atlas.jpg")
    if info.get("photometry_regional_preview_url"):
        _to_jpeg(
            client.get(info["photometry_regional_preview_url"]).content,
            out / "17_panorama_validation.jpg",
        )
    for name, seconds in (
        ("18_panorama_start", info["time_min"]),
        ("19_panorama_end", info["time_max"]),
    ):
        response = client.post(
            f"/api/projects/{pid}/panorama/views",
            json={
                "atlas_key": info["atlas_key"],
                "view": {"width": 1600, "height": 900, "fov_degrees": 100, "time_seconds": seconds},
            },
        )
        response.raise_for_status()
        submitted = response.json()
        job_ids.add(submitted["job"]["id"])
        job = _wait(client, pid, submitted["job"]["id"], timeout)
        if job["status"] != "done":
            raise RuntimeError(f"全景取景失败：{job.get('error')}")
        rendered = client.get(
            f"/api/projects/{pid}/panorama/outputs/{submitted['cache_key']}"
        ).json()
        _to_jpeg(client.get(rendered["preview_url"]).content, out / f"{name}.jpg")
    measurements = [
        {"step": event["step"], "type": event["type"], "payload": event["payload"]}
        for event in _events(client, pid)
        if (event.get("step") or "").startswith("pano_")
        and event.get("job_id") in job_ids
        and (
            event["type"] == "metric"
            or (event["type"] == "step.status" and event["payload"]["status"] == "done")
        )
    ]
    report = {
        "width": info["width"],
        "height": info["height"],
        "time_min": info["time_min"],
        "time_max": info["time_max"],
        "regional_supported": info.get("photometry_regional_supported", 0),
        "regional_unsupported": info.get("photometry_regional_unsupported", 0),
        "regional_worsened": info.get("photometry_regional_worsened", 0),
        "boundary_supported": info.get("photometry_boundary_supported", 0),
        "boundary_unsupported": info.get("photometry_boundary_unsupported", 0),
        "boundary_worsened": info.get("photometry_boundary_worsened", 0),
        "boundary_candidate_limited": info.get("photometry_boundary_candidate_limited", 0),
        "boundary_sampling_limited": info.get("photometry_boundary_sampling_limited", 0),
        "measurements": measurements,
    }
    (out / "panorama-summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, required=True, help="验收目录，如 ../docs/acceptance/M3"
    )
    parser.add_argument("--sources", nargs="+", required=True, help="源文件或文件夹（不递归）")
    parser.add_argument("--name", default="acceptance", help="项目名")
    parser.add_argument("--port", type=int, default=int(os.environ.get("TKS_PORT", "8765")))
    parser.add_argument("--token", default=os.environ.get("TKS_TOKEN", ""))
    parser.add_argument("--timeout", type=float, default=1800.0, help="等待任务的秒数")
    parser.add_argument(
        "--panorama", action="store_true", help="另采集固定机位天空全景与时间轴两端"
    )
    parser.add_argument(
        "--panorama-compare",
        action="store_true",
        help="采集全景及原始 / 匹配背景的共同拉伸对照（包含 --panorama）",
    )
    parser.add_argument(
        "--panorama-mode",
        choices=["none", "offset", "quadratic", "shared"],
        default="offset",
        help="天空背景模式；二维 / 共享模式对照时另生成常量基线",
    )
    parser.add_argument(
        "--panorama-fusion",
        choices=["select", "feather", "graph_cut"],
        default="select",
        help="天空选源 / 融合；graph_cut对照几何择优，均保持每处1张设置",
    )
    args = parser.parse_args()
    if not args.token:
        parser.error("需要会话令牌：--token 或环境变量 TKS_TOKEN")

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}",
        headers={"X-TKS-Token": args.token},
        timeout=300,
    )
    parent = tempfile.mkdtemp(prefix="tks-acceptance-")
    project = client.post(
        "/api/projects", json={"parent_dir": parent, "name": f"{args.name}-{int(time.time())}"}
    ).json()
    pid = project["id"]
    # 验收脚本无人值守；明确关闭人工暂停，报告不据此认定已有人审真值。
    client.put(f"/api/projects/{pid}/review-policy", json={"policy": "never"}).raise_for_status()
    sources = client.put(f"/api/projects/{pid}/sources", json={"paths": args.sources}).json()
    print(f"项目 {pid}：{len(sources['files'])} 个源文件")

    started = time.perf_counter()
    job = client.post(f"/api/projects/{pid}/jobs", json={}).json()
    job = _wait(client, pid, job["id"], args.timeout)
    elapsed = time.perf_counter() - started
    print(f"任务 {job['status']}，用时 {elapsed:.1f} s")

    summary = client.get(f"/api/projects/{pid}").json()
    metrics: dict[str, dict[str, float]] = {}
    for event in _events(client, pid):
        payload = event["payload"]
        if event["type"] == "metric" and not payload.get("frame_id"):
            metrics.setdefault(event["step"], {})[payload["name"]] = round(payload["value"], 5)

    captured = []
    for number, step in enumerate(summary["steps"], start=1):
        for preview in step["previews"]:
            name = f"{number:02d}_{step['id']}_{preview['name']}.jpg"
            _to_jpeg(client.get(preview["url"]).content, out / name)
            captured.append(name)
            print(f"  已保存 {name}")

    report = {
        "template": summary["template"]["id"],
        "status": job["status"],
        "error": job.get("error"),
        "elapsed_s": round(elapsed, 1),
        "sources": [f["name"] for f in sources["files"]],
        "steps": [
            {
                "id": s["id"],
                "status": s["status"],
                "duration_s": None if s["duration_s"] is None else round(s["duration_s"], 2),
            }
            for s in summary["steps"]
        ],
        "metrics": metrics,
        "previews": captured,
        "project_id": pid,
    }
    (out / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    if (args.panorama or args.panorama_compare) and job["status"] == "done":
        _capture_panorama(client, pid, out, args.timeout, args.panorama_mode, args.panorama_fusion)
        if args.panorama_compare:
            capture_background_comparison(
                client,
                pid,
                out,
                Path(project["path"]),
                _wait,
                args.timeout,
                reference_fusion="select" if args.panorama_fusion == "graph_cut" else None,
            )
            if (
                args.panorama_mode in ("quadratic", "shared")
                and args.panorama_fusion != "graph_cut"
            ):
                capture_background_comparison(
                    client,
                    pid,
                    out,
                    Path(project["path"]),
                    _wait,
                    args.timeout,
                    reference_mode="offset",
                )
    print(f"界面截图请在浏览器中打开项目 {pid}（见 docs/acceptance/README.md）")
    return 0 if job["status"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
