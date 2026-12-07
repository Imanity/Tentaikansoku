"""实验算子的取消、条带融合、零强度与可选 FITS WCS 路径。"""

import threading
from pathlib import Path

import numpy as np
import pytest

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.pipeline.alignment import CameraSpec
from tentaikansoku.pipeline.context import StepContext
from tentaikansoku.pipeline.operator import Cancelled
from tentaikansoku.pipeline.operators.halpha_prototype import (
    FuseParams,
    HalphaFuseOperator,
    HalphaProjection,
    HalphaProjectOperator,
    HalphaSource,
    ProjectParams,
    SkySolution,
    tetra_solver,
)
from tests.unit.pipeline.helpers import RecordingObserver


def context(root: Path, *, cancelled: bool = False) -> StepContext:
    root.mkdir()
    event = threading.Event()
    if cancelled:
        event.set()
    return StepContext(
        job_id="test",
        step_id="ha",
        cache_key="ha",
        scale="full",
        workdir=root,
        previews_dir=root / "previews",
        observer=RecordingObserver(),
        cancel_event=event,
        pool=None,
        memory_budget=32 << 20,
    )


def fixture_source(root: Path) -> tuple[HalphaSource, HalphaProjection, np.ndarray]:
    h, w = 320, 400
    y, x = np.mgrid[:h, :w].astype(np.float32)
    image = np.full((h, w, 3), 0.01, np.float32)
    image += (0.2 * np.exp(-((x - 110) ** 2 + (y - 126) ** 2) / 4))[..., None]
    mask = np.full((h, w), 255, np.uint8)
    mask[280:] = 0
    survey = np.empty((h, w, 3), np.float32)
    survey[..., 0] = 10 + 40 * np.exp(-((x - 100) ** 2 + (y - 125) ** 2) / 6000)
    survey[..., 1] = 0.1
    survey[..., 2] = 1
    for name, array in [("image", image), ("mask", mask), ("projection", survey)]:
        np.save(root / f"{name}.npy", array)
    source = HalphaSource(
        image_file=str(root / "image.npy"),
        mask_file=str(root / "mask.npy"),
        stars_file="",
        camera=CameraSpec.from_core(CameraModel.from_focal_35mm(w, h, 14)),
        survey_dir=str(root),
        fingerprints={},
        clear_above=0.8,
        provenance={},
    )
    projection = HalphaProjection(file="projection.npy", width=w, height=h).bind(root)
    return source, projection, image


@pytest.mark.parametrize("strength", [0, 0.4])
def test_fusion_preserves_ground_cloud_gate_and_star_across_strip(
    tmp_path: Path, strength: float
) -> None:
    source, projection, image = fixture_source(tmp_path)
    ctx = context(tmp_path / "work")
    result = HalphaFuseOperator().run(
        ctx, {"source": source, "projection": projection}, FuseParams(strength=strength)
    )
    output = np.load(ctx.workdir / result["image"].file)
    assert np.isfinite(output).all()
    np.testing.assert_array_equal(output[256:], image[256:])
    np.testing.assert_array_equal(output[126, 110], image[126, 110])
    if strength == 0:
        np.testing.assert_array_equal(output, image)
    else:
        assert output[160, 140, 0] > image[160, 140, 0]


def test_fusion_cancels_before_writing_a_strip(tmp_path: Path) -> None:
    source, projection, _ = fixture_source(tmp_path)
    with pytest.raises(Cancelled):
        HalphaFuseOperator().run(
            context(tmp_path / "work", cancelled=True),
            {"source": source, "projection": projection},
            FuseParams(),
        )


def test_optional_fits_projection_preserves_orientation_and_units(tmp_path: Path) -> None:
    fits = pytest.importorskip("astropy.io.fits")
    wcs = pytest.importorskip("astropy.wcs").WCS(naxis=2)
    wcs.wcs.ctype = ["GLON-CAR", "GLAT-CAR"]
    wcs.wcs.crpix = [180.5, 90.5]
    wcs.wcs.crval = [0, 0]
    wcs.wcs.cdelt = [-1, 1]
    header = wcs.to_header()
    header["BUNIT"] = "R"
    for name, value in [("map", 42.0), ("error", 0.5), ("mask", 2)]:
        fits.writeto(
            tmp_path / f"Halpha_{name}.fits", np.full((180, 360), value, np.float32), header
        )
    # 纬度梯度可以检出误翻转 FITS 行或把物理量归一化的问题。
    gradient = np.broadcast_to(
        10 + np.arange(180, dtype=np.float32)[:, None] * 0.25, (180, 360)
    ).copy()
    fits.writeto(tmp_path / "Halpha_map.fits", gradient, header, overwrite=True)
    source, _, _ = fixture_source(tmp_path)
    # FITS mask 是 uint8；不能把巡天位掩码当连续权重插值。
    fits.writeto(
        tmp_path / "Halpha_mask.fits", np.full((180, 360), 2, np.uint8), header, overwrite=True
    )
    solution = SkySolution(
        camera=source.camera,
        rotation=np.eye(3).tolist(),
        matches=100,
        validation_rms_px=0.1,
        validation_p95_px=0.2,
    )
    ctx = context(tmp_path / "work")
    result = HalphaProjectOperator().run(
        ctx, {"source": source, "solution": solution}, ProjectParams()
    )
    output = np.load(ctx.workdir / result["projection"].file)
    coord = pytest.importorskip("astropy.coordinates")
    units = pytest.importorskip("astropy.units")
    yy, xx = np.mgrid[: source.camera.height, : source.camera.width]
    rays = source.camera.to_core().pixel_to_ray(xx, yy)
    reference = coord.SkyCoord(
        x=rays[:, 0] * units.one,
        y=rays[:, 1] * units.one,
        z=rays[:, 2] * units.one,
        representation_type="cartesian",
        frame="icrs",
    ).galactic
    _, expected_y = wcs.all_world2pix(reference.l.deg, reference.b.deg, 0)
    np.testing.assert_allclose(output[..., 0].ravel(), 10 + 0.25 * expected_y, atol=2e-5)
    np.testing.assert_allclose(output[..., 1], 0.5)
    assert output[..., 2].min() == 1


def test_tetra_numpy_compatibility_does_not_patch_global_numpy() -> None:
    pytest.importorskip("tetra3")
    before = getattr(np, "math", None)
    solver = tetra_solver()
    assert getattr(np, "math", None) is before
    # 真实 NumPy 2 路径：少量无匹配质心也必须能正常返回失败结果。
    result = solver.solve_from_centroids(
        np.array([[10, 10], [40, 40], [200, 80], [90, 180]]),
        (256, 256),
        fov_estimate=25,
        solve_timeout=20,
    )
    assert result["RA"] is None


def test_zero_strength_with_no_usable_sky_still_restores_image(tmp_path: Path) -> None:
    source, projection, image = fixture_source(tmp_path)
    source = source.model_copy(update={"clear_above": 0.0})
    ctx = context(tmp_path / "work")
    result = HalphaFuseOperator().run(
        ctx, {"source": source, "projection": projection}, FuseParams(strength=0)
    )
    np.testing.assert_array_equal(np.load(ctx.workdir / result["image"].file), image)


def test_strength_change_only_invalidates_fusion(tmp_path: Path) -> None:
    from tentaikansoku.pipeline.graph import Graph, PipelineTemplate, StepSpec
    from tentaikansoku.pipeline.operators.halpha_prototype import HalphaSolveOperator
    from tentaikansoku.pipeline.registry import OperatorRegistry

    source, _, _ = fixture_source(tmp_path)
    registry = OperatorRegistry()
    for op in [HalphaSolveOperator, HalphaProjectOperator, HalphaFuseOperator]:
        registry.register(op)
    template = PipelineTemplate(
        id="ha",
        title="test",
        steps=[
            StepSpec(id="solve", operator=HalphaSolveOperator.id, inputs={"source": "project.ha"}),
            StepSpec(
                id="projection",
                operator=HalphaProjectOperator.id,
                inputs={"source": "project.ha", "solution": "solve.solution"},
            ),
            StepSpec(
                id="fuse",
                operator=HalphaFuseOperator.id,
                inputs={"source": "project.ha", "projection": "projection.projection"},
            ),
        ],
    )
    a = Graph.build(template, {"fuse": {"strength": 0.35}}, registry, {"ha": source}).cache_keys(
        "full"
    )
    b = Graph.build(template, {"fuse": {"strength": 0}}, registry, {"ha": source}).cache_keys(
        "full"
    )
    assert a["solve"] == b["solve"]
    assert a["projection"] == b["projection"]
    assert a["fuse"] != b["fuse"]
