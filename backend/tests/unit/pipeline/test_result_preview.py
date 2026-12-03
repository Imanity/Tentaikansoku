"""真实像素局部预览须与相同设置的最终渲染一致，覆盖边缘与处理域。"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from tentaikansoku.pipeline.artifacts import Artifact, ImageLayer
from tentaikansoku.pipeline.context import StepContext
from tentaikansoku.pipeline.meteors import MeteorLayer, MeteorPatch, MeteorRefinementInput
from tentaikansoku.pipeline.operators.meteor_paste import MeteorPasteOperator, PasteParams
from tentaikansoku.pipeline.operators.result_preview import (
    PreviewStatsParams,
    ResultPreviewOperator,
    ResultPreviewParams,
    ResultStatsOperator,
)
from tentaikansoku.pipeline.operators.star_reduce import StarReduceOperator, StarReduceParams
from tentaikansoku.pipeline.result_preview import (
    PreviewImageInput,
    PreviewMaskInput,
    PreviewMeteorsInput,
    PreviewRegion,
    PreviewStarStats,
    ResultDraftInput,
)
from tentaikansoku.pipeline.segmentation import SkyMask
from tentaikansoku.storage.project_file import MeteorEdit

from .helpers import RecordingObserver


def _context(root: Path, name: str) -> StepContext:
    work = root / name
    work.mkdir()
    return StepContext(
        job_id="test",
        step_id=name,
        cache_key=name,
        scale="proxy",
        workdir=work,
        previews_dir=root / "previews" / name,
        observer=RecordingObserver(),
        cancel_event=threading.Event(),
        pool=None,
    )


@pytest.mark.parametrize(
    ("domain", "candidate", "strength", "gain"),
    [
        ("asinh", "0123456789ab", 0.65, 0.8),
        ("linear", "0123456789ac", 0.65, 0.8),
        ("asinh", None, 0.0, 0.0),
    ],
)
def test_detail_preview_matches_final_render_at_same_pixel_scale(
    tmp_path: Path,
    domain: str,
    candidate: str | None,
    strength: float,
    gain: float,
) -> None:
    h, w = 700, 1000
    y, x = np.mgrid[:h, :w].astype(np.float32)
    lum = 0.01 + 0.002 * x / w
    rng = np.random.default_rng(7)
    for cx, cy in rng.uniform([0, 0], [w, h], (80, 2)):
        lum += 0.2 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 3)
    image = np.repeat(lum[..., None], 3, axis=2).astype(np.float32)
    mask = np.clip((640 - y) / 20, 0, 1)
    for name in ["base", "mask", "meteors", "saved"]:
        (tmp_path / name).mkdir()
    np.save(tmp_path / "base/image.npy", image)
    np.save(tmp_path / "mask/mask.npy", (mask * 255).astype(np.uint8))
    base = ImageLayer(file="image.npy", width=w, height=h, channels=3).bind(tmp_path / "base")
    mask_art = SkyMask(
        file="mask.npy",
        width=w,
        height=h,
        mask_width=w,
        mask_height=h,
        has_ground=True,
        confidence=1,
    ).bind(tmp_path / "mask")
    patches = []
    for cid, px, py in [("0123456789ab", 420, 40), ("0123456789ac", 0, 670)]:
        np.save(tmp_path / "meteors" / f"{cid}.npy", np.full((20, 100, 3), 0.05, np.float32))
        patches.append(
            MeteorPatch(candidate=cid, x=px, y=py, width=100, height=20, file=f"{cid}.npy")
        )
    layer = MeteorLayer(width=w, height=h, patches=patches).bind(tmp_path / "meteors")
    saved = image.copy()
    for p in patches:
        saved[p.y : p.y + p.height, p.x : p.x + p.width] += 0.05
    np.save(tmp_path / "saved/image.npy", saved)
    sources: dict[str, Artifact] = {
        "image": PreviewImageInput(cache_key="base", image=base).bind(tmp_path),
        "mask": PreviewMaskInput(cache_key="mask", mask=mask_art).bind(tmp_path),
        "before": PreviewImageInput(cache_key="saved", image=base).bind(tmp_path),
        "meteors": PreviewMeteorsInput(cache_key="meteors", layer=layer).bind(tmp_path),
        "draft": ResultDraftInput(
            candidate=candidate,
            edits={"0123456789ab": MeteorEdit(enabled=False), "0123456789ac": MeteorEdit(gain=0.5)},
        ),
    }
    params = StarReduceParams(strength=strength, iterations=2, max_star_size=8, domain=domain)  # type: ignore[arg-type]
    stat_ctx = _context(tmp_path, "stats")
    stats = ResultStatsOperator().run(stat_ctx, sources, PreviewStatsParams(**params.model_dump()))[
        "stats"
    ]
    assert isinstance(stats, PreviewStarStats)
    sources["stats"] = stats
    ctx = _context(tmp_path, "preview")
    output = ResultPreviewOperator().run(ctx, sources, ResultPreviewParams(stars=params, gain=gain))
    region = output["region"]
    assert isinstance(region, PreviewRegion)
    assert region.width <= 768
    assert region.height <= 512
    full_ctx = _context(tmp_path, "full")
    full = StarReduceOperator().run(full_ctx, {"image": base, "mask": mask_art}, params)["image"]
    assert isinstance(full, ImageLayer)
    paste_ctx = _context(tmp_path, "paste")
    MeteorPasteOperator().run(
        paste_ctx,
        {
            "image": full.bind(full_ctx.workdir),
            "meteors": layer,
            "refinement": MeteorRefinementInput(edits=sources["draft"].edits),
        },
        PasteParams(gain=gain),
    )  # type: ignore[attr-defined]
    result = np.load(paste_ctx.workdir / "result.npy", mmap_mode="r")
    crop = (slice(region.y, region.y + region.height), slice(region.x, region.x + region.width))
    assert np.max(np.abs(np.load(ctx.workdir / "result.npy") - result[crop])) < 2e-7
    assert np.array_equal(np.load(ctx.workdir / "before.npy"), saved[crop])
    assert np.array_equal(np.load(tmp_path / "base/image.npy"), image)
