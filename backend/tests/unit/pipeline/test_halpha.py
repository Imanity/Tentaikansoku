"""正式 Hα 层的保护、导出和与既有精修预览的像素一致性。"""

import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.halpha import coverage_weight, validity_weight
from tentaikansoku.pipeline.alignment import CameraSpec
from tentaikansoku.pipeline.artifacts import ImageLayer
from tentaikansoku.pipeline.context import StepContext
from tentaikansoku.pipeline.halpha import HalphaRegionsInput
from tentaikansoku.pipeline.meteors import MeteorLayer, MeteorPatch, MeteorRefinementInput
from tentaikansoku.pipeline.operators.export import ExportParams
from tentaikansoku.pipeline.operators.halpha import (
    HalphaApply,
    HalphaApplyParams,
    HalphaExport,
    HalphaLayer,
    NoParams,
)
from tentaikansoku.pipeline.operators.halpha_prototype import HalphaProjection, SkySolution
from tentaikansoku.pipeline.operators.meteor_paste import MeteorPasteOperator, PasteParams
from tentaikansoku.pipeline.operators.result_preview import (
    PreviewStatsParams,
    ResultPreviewOperator,
    ResultPreviewParams,
    ResultStatsOperator,
)
from tentaikansoku.pipeline.operators.star_reduce import StarReduceOperator, StarReduceParams
from tentaikansoku.pipeline.result_preview import (
    PreviewHalphaInput,
    PreviewImageInput,
    PreviewMaskInput,
    PreviewMeteorsInput,
    ResultDraftInput,
)
from tentaikansoku.pipeline.segmentation import SkyMask
from tentaikansoku.storage.project_file import ExclusionStroke
from tests.unit.pipeline.helpers import RecordingObserver


def context(root: Path, name: str) -> StepContext:
    work = root / name
    work.mkdir(exist_ok=True)
    return StepContext(
        job_id="test",
        step_id=name,
        cache_key=name,
        scale="full",
        workdir=work,
        previews_dir=root / "previews" / name,
        observer=RecordingObserver(),
        cancel_event=threading.Event(),
        pool=None,
        memory_budget=64 << 20,
    )


def scene(root: Path):
    h, w = 300, 440
    y, x = np.mgrid[:h, :w].astype(np.float32)
    image = np.full((h, w, 3), 0.01, np.float32)
    image += (0.25 * np.exp(-((x - 190) ** 2 + (y - 127) ** 2) / 4))[..., None] * np.array(
        [1, 0.7, 0.4], np.float32
    )
    mask = np.ones((h, w), np.float32)
    mask[260:] = 0
    projection = np.zeros((h, w, 3), np.float32)
    projection[..., 0] = 10 + 40 * np.exp(-((x - 280) ** 2 + (y - 120) ** 2) / 6000)
    projection[..., 1] = 0.1
    projection[..., 2] = 1
    projection[70:78, 240:248, 2] = 0
    np.save(root / "image.npy", image)
    np.save(root / "mask.npy", (mask * 255).astype(np.uint8))
    np.save(root / "projection.npy", projection)
    np.save(root / "statistics.npy", projection)
    base = ImageLayer(file="image.npy", width=w, height=h, channels=3).bind(root)
    mask_art = SkyMask(
        file="mask.npy",
        width=w,
        height=h,
        mask_width=w,
        mask_height=h,
        has_ground=True,
        confidence=1,
    ).bind(root)
    survey = HalphaProjection(
        file="projection.npy",
        stats_file="statistics.npy",
        width=w,
        height=h,
        hashes={"test": "abc"},
    ).bind(root)
    solution = SkySolution(
        camera=CameraSpec.from_core(CameraModel.from_focal_35mm(w, h, 14)),
        rotation=np.eye(3).tolist(),
        matches=100,
        validation_rms_px=0.2,
        validation_p95_px=0.4,
        support=[(12, 12), (425, 12), (425, 245), (12, 245)],
    )
    regions = HalphaRegionsInput(
        clear_above=0.8,
        strokes=[ExclusionStroke(label="exclude", radius=0.04, points=[(0.65, 0.4)])],
    )
    return image, base, mask_art, survey, solution, regions


def test_layer_preserves_star_ground_exclusion_and_unsupported_edges(tmp_path: Path) -> None:
    image, base, mask, survey, solution, regions = scene(tmp_path)
    ctx = context(tmp_path, "layer")
    out = HalphaLayer().run(
        ctx,
        {
            "image": base,
            "mask": mask,
            "projection": survey,
            "solution": solution,
            "regions": regions,
        },
        NoParams(),
    )
    layer = out["enhancement"].bind(ctx.workdir)
    data = np.load(layer.path(layer.file))
    assert data.max() > 0
    assert data[127, 190] == 0
    assert data[120, 286] == 0
    assert data[240:].max() == 0
    assert data[:10].max() == 0
    assert data[70:78, 240:248].max() == 0
    applied = HalphaApply().run(
        context(tmp_path, "apply"),
        {"image": base, "enhancement": layer},
        HalphaApplyParams(strength=0.4),
    )
    final = np.load(tmp_path / "apply/result.npy")
    np.testing.assert_array_equal(final[260:], image[260:])
    np.testing.assert_array_equal(final[127, 190], image[127, 190])
    assert applied["layer"].strength == 0.4


@pytest.mark.parametrize("strength", [0, 0.55])
def test_true_pixel_refinement_with_halpha_matches_final_and_exports(
    tmp_path: Path, strength: float
) -> None:
    _image, base, mask, survey, solution, regions = scene(tmp_path)
    layerctx = context(tmp_path, "layer")
    enhancement = (
        HalphaLayer()
        .run(
            layerctx,
            {
                "image": base,
                "mask": mask,
                "projection": survey,
                "solution": solution,
                "regions": regions,
            },
            NoParams(),
        )["enhancement"]
        .bind(layerctx.workdir)
    )
    stars = StarReduceParams(strength=strength)
    starctx = context(tmp_path, "stars")
    star_image = (
        StarReduceOperator()
        .run(starctx, {"image": base, "mask": mask}, stars)["image"]
        .bind(starctx.workdir)
    )
    preview_stats = ResultStatsOperator().run(
        context(tmp_path, "stats"),
        {
            "image": PreviewImageInput(cache_key="", image=base).bind(tmp_path),
            "mask": PreviewMaskInput(cache_key="", mask=mask).bind(tmp_path),
        },
        PreviewStatsParams(**stars.model_dump(include={"max_star_size", "threshold", "domain"})),
    )["stats"]
    applyctx = context(tmp_path, "apply")
    applied = HalphaApply().run(
        applyctx,
        {"image": star_image, "enhancement": enhancement},
        HalphaApplyParams(strength=0.35),
    )
    for a in applied.values():
        a.bind(applyctx.workdir)
    patch = np.full((10, 20, 3), 0.002, np.float32)
    np.save(tmp_path / "meteor.npy", patch)
    meteors = MeteorLayer(
        width=440,
        height=300,
        patches=[
            MeteorPatch(
                candidate="0123456789ab",
                file="meteor.npy",
                x=270,
                y=115,
                width=20,
                height=10,
                segment=[270, 115, 289, 124],
            )
        ],
    ).bind(tmp_path)
    pasted = MeteorPasteOperator().run(
        context(tmp_path, "paste"),
        {"image": applied["image"], "meteors": meteors, "refinement": MeteorRefinementInput()},
        PasteParams(),
    )
    for a in pasted.values():
        a.bind(tmp_path / "paste")
    ResultPreviewOperator().run(
        context(tmp_path, "preview"),
        {
            "image": PreviewImageInput(cache_key="", image=base).bind(tmp_path),
            "mask": PreviewMaskInput(cache_key="", mask=mask).bind(tmp_path),
            "before": PreviewImageInput(cache_key="paste", image=pasted["image"]).bind(tmp_path),
            "meteors": PreviewMeteorsInput(cache_key="", layer=meteors).bind(tmp_path),
            "draft": ResultDraftInput(),
            "stats": preview_stats,
            "halpha": PreviewHalphaInput(cache_key="layer", layer=enhancement, strength=0.35).bind(
                tmp_path
            ),
        },
        ResultPreviewParams(stars=stars),
    )
    actual = np.load(tmp_path / "preview/result.npy")
    expected = np.load(tmp_path / "paste/result.npy")
    np.testing.assert_array_equal(actual, expected)
    exported = HalphaExport().run(
        context(tmp_path, "export"),
        {"image": pasted["image"], "meteors": pasted["layer"], "halpha": applied["layer"]},
        ExportParams(jpeg=False),
    )
    names = [f.name for f in exported["files"].files]
    assert "halpha_enhancement_linear_16bit.tif" in names
    assert "halpha_provenance.json" in names
    provenance = json.loads((tmp_path / "export/halpha_provenance.json").read_text())
    assert provenance["strength"] == 0.35
    assert provenance["sha256"] == {"test": "abc"}
    assert (
        cv2.imread(
            str(tmp_path / "export/halpha_enhancement_linear_16bit.tif"), cv2.IMREAD_UNCHANGED
        ).dtype
        == np.uint16
    )


def test_bad_coverage_feathers_inside_and_never_invents_data() -> None:
    mask = np.ones((50, 80), np.float32)
    mask[20:25, 40:45] = 0
    weights = validity_weight(mask)
    assert weights[20:25, 40:45].max() == 0
    assert 0 < weights[18, 42] < 1
    assert coverage_weight(np.empty((0, 2)), 80, 50, 80, 50).max() == 0
    hull = np.array([[10, 10], [70, 10], [70, 40], [10, 40]], np.float64)
    supported = coverage_weight(hull, 80, 50, 80, 50)
    assert supported[25, 40] == 1
    assert supported[:10].max() == 0


def test_full_fits_projection_last_progress_never_exceeds_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from tentaikansoku.pipeline.frames import SourceFile
    from tentaikansoku.pipeline.halpha import HalphaSurveyInput
    from tentaikansoku.pipeline.operators.halpha import HalphaProject
    from tentaikansoku.pipeline.operators.halpha_prototype import ProjectParams
    from tentaikansoku.services.events import StepProgressPayload

    fits = pytest.importorskip("astropy.io.fits")
    wcs = pytest.importorskip("astropy.wcs").WCS(naxis=2)
    wcs.wcs.ctype = ["GLON-CAR", "GLAT-CAR"]
    wcs.wcs.crpix = [180.5, 90.5]
    wcs.wcs.crval = [0, 0]
    wcs.wcs.cdelt = [-1, 1]
    header = wcs.to_header()
    header["BUNIT"] = "R"
    files = []
    hashes = {}
    for name, value, dtype in [
        ("map", 42.0, np.float32),
        ("error", 0.5, np.float32),
        ("mask", 2, np.uint8),
    ]:
        path = tmp_path / f"Halpha_{name}.fits"
        fits.writeto(path, np.full((180, 360), value, dtype), header)
        stat = path.stat()
        files.append(SourceFile(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns))
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr("tentaikansoku.pipeline.operators.halpha.SURVEY_HASHES", hashes)

    class Observer(RecordingObserver):
        def on_progress(self, step_id, current, total, message, eta_s, fraction=None):
            StepProgressPayload(
                current=current, total=total, message=message, eta_s=eta_s, fraction=fraction
            )
            super().on_progress(step_id, current, total, message, eta_s, fraction)

    work = tmp_path / "work"
    work.mkdir()
    ctx = StepContext(
        job_id="test",
        step_id="ha",
        cache_key="ha",
        scale="full",
        workdir=work,
        previews_dir=tmp_path / "previews",
        observer=Observer(),
        cancel_event=threading.Event(),
        pool=None,
    )
    # 高度5、统计高度5，.08+.92*10/10 在 Python 中会舍入到 1.0000000000000002。
    solution = SkySolution(
        camera=CameraSpec.from_core(CameraModel.from_focal_35mm(8, 5, 14)),
        rotation=np.eye(3).tolist(),
        matches=80,
        validation_rms_px=0.2,
        validation_p95_px=0.4,
    )
    out = HalphaProject().run(
        ctx, {"solution": solution, "survey": HalphaSurveyInput(files=files)}, ProjectParams()
    )
    assert np.load(work / out["projection"].file).shape == (5, 8, 3)
