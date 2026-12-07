"""从已完成项目的只读缓存运行 Hα 原型（不注册到正式模板）。

安装可选依赖：uv pip install -r scripts/halpha-requirements.txt
用法见 docs/acceptance/halpha-2026-12-05.md。所有长处理通过 JobManager。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.graph import Graph, PipelineTemplate, StepSpec
from tentaikansoku.pipeline.meteors import MeteorLayer, MeteorRefinementInput
from tentaikansoku.pipeline.operators.halpha_prototype import (
    HalphaFuseOperator,
    HalphaProjectOperator,
    HalphaSolveOperator,
    HalphaSource,
)
from tentaikansoku.pipeline.registry import build_default_registry
from tentaikansoku.services.event_bus import EventBus
from tentaikansoku.services.job_manager import JobManager
from tentaikansoku.services.project_service import ProjectService
from tentaikansoku.storage.recent import RecentProjects
from tentaikansoku.storage.user_presets import UserPresets


def digest(path: Path) -> str:
    """流式 SHA256；不改写输入。"""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            result.update(block)
    return result.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-project", type=Path, required=True)
    parser.add_argument("--survey-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--clear-above",
        type=float,
        required=True,
        help="已人工检查的晴空上部比例，0–1；下缘有 3%% 渐隐",
    )
    parser.add_argument("--strength", type=float, default=0.35)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # 原项目数据库只读打开；不增加其任务、不改变处理参数或结果。
    with sqlite3.connect(
        f"{args.source_project.resolve().as_uri()}/project.db?mode=ro", uri=True
    ) as db:
        states = dict(db.execute("select step_id,last_key from step_state"))

    def cached(step: str, output: str) -> tuple[Path, dict]:
        root = args.source_project / "cache/artifacts" / states[step]
        return root, json.loads((root / "manifest.json").read_text())["outputs"][output]["data"]

    _, align = cached("align", "transforms")
    root, analysis = cached("analyze", "analysis")
    stars = root / next(x["stars"] for x in analysis["frames"] if x["id"] == align["reference"])
    root, image = cached("stars", "image")
    image_path = root / image["file"]
    root, mask = cached("segment", "mask")
    mask_path = root / mask["file"]
    fingerprints = {
        f"Halpha_{name}.fits": digest(args.survey_dir / f"Halpha_{name}.fits")
        for name in ["map", "error", "mask"]
    }
    import importlib.util

    spec = importlib.util.find_spec("tetra3")
    if spec is None or spec.origin is None:
        raise RuntimeError("先安装 scripts/halpha-requirements.txt")
    fingerprints["star_database_sha256"] = digest(
        Path(spec.origin).parent / "data/default_database.npz"
    )
    fingerprints.update(
        {f"cache_{s}": states[s] for s in ["align", "analyze", "segment", "stars", "paste"]}
    )
    source = HalphaSource(
        image_file=str(image_path.resolve()),
        mask_file=str(mask_path.resolve()),
        stars_file=str(stars.resolve()),
        camera=align["camera"],
        survey_dir=str(args.survey_dir.resolve()),
        fingerprints=fingerprints,
        clear_above=args.clear_above,
        provenance={
            "source": "Finkbeiner composite H-alpha v1.1 (WHAM/VTSS/SHASSA)",
            "url": "https://lambda.gsfc.nasa.gov/product/foreground/fg_halpha_info.html",
            "resolution": "6 arcmin FWHM; CAR 2.5 arcmin pixels",
            "license": (
                "Research prototype only. SHASSA scientific/educational use with acknowledgment; "
                "commercial permission not established."
            ),
            "license_url": "https://amundsen.swarthmore.edu/ack.html",
            "solver": (
                "ESA tetra3 f9fa2eb9a32a5efc529e2d86f0b59f35b1e9028d "
                "Apache-2.0; bundled default_database"
            ),
        },
    )
    (args.output_dir / "input.json").write_text(source.model_dump_json(indent=2), encoding="utf-8")
    registry = build_default_registry()
    for op in [HalphaSolveOperator, HalphaProjectOperator, HalphaFuseOperator]:
        registry.register(op)
    bus = EventBus()
    data = args.output_dir / "data"
    data.mkdir(exist_ok=True)
    projects = ProjectService(registry, bus, RecentProjects(data), UserPresets(data))
    project_path = args.output_dir / "Halpha prototype.tkproj"
    project = (
        projects.open(project_path)
        if project_path.exists()
        else projects.create(args.output_dir, "Halpha prototype", "fixed")
    )
    steps = [
        StepSpec(
            id="ha_solve", operator=HalphaSolveOperator.id, inputs={"source": "project.halpha"}
        ),
        StepSpec(
            id="ha_project",
            operator=HalphaProjectOperator.id,
            inputs={"source": "project.halpha", "solution": "ha_solve.solution"},
        ),
        StepSpec(
            id="ha_fuse",
            operator=HalphaFuseOperator.id,
            inputs={"source": "project.halpha", "projection": "ha_project.projection"},
        ),
    ]
    inputs: dict[str, Artifact] = {"halpha": source}
    overrides = {"ha_fuse": {"strength": args.strength}}
    if args.full:
        root, layer = cached("paste", "layer")
        inputs["meteors"] = MeteorLayer.model_validate(layer).bind(root)
        inputs["refinement"] = MeteorRefinementInput()
        steps.extend(
            [
                StepSpec(
                    id="ha_paste",
                    operator="meteor_paste",
                    inputs={
                        "image": "ha_fuse.image",
                        "meteors": "project.meteors",
                        "refinement": "project.refinement",
                    },
                ),
                StepSpec(
                    id="ha_export",
                    operator="export",
                    inputs={"image": "ha_paste.image", "meteors": "ha_paste.layer"},
                ),
            ]
        )
        overrides["ha_paste"] = {"gain": layer["gain"]}
    graph = Graph.build(
        PipelineTemplate(id="halpha_prototype", title="Hα 离线原型", steps=steps),
        overrides,
        registry,
        inputs,
    )
    manager = JobManager(projects, bus, max_workers=1, use_processes=False, memory_budget=1 << 30)
    try:
        job = manager.submit_graph(
            project.id, graph, target=None, scale="full" if args.full else "proxy"
        )
        while manager.wait(project.id, job.id, timeout=10).finished_at is None:
            print("Hα 原型处理中：", job.live, flush=True)
        states_now = project.db.step_states()
        keys_now = graph.cache_keys(job.scale)
        report = {
            "status": job.status,
            "error": job.error,
            "scale": job.scale,
            "strength": args.strength,
            "steps": {
                step: {
                    **asdict(states_now[step]),
                    "last_key": keys_now[step],
                    "status": job.live[step],
                    "duration_s": (
                        0 if job.live[step] == "cached" else states_now[step].duration_s
                    ),
                }
                for step in job.plan
                if step in states_now and step in job.live
            },
        }
        (args.output_dir / f"run_{job.scale}_{args.strength}.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        if job.status != "done":
            raise SystemExit(1)
    finally:
        manager.shutdown()


if __name__ == "__main__":
    main()
