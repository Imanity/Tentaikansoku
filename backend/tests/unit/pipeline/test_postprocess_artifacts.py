"""实拍伪影的合成回归：去梯度不制造山沿，贴回不带入变化的底色。"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from tentaikansoku.core.background import BackgroundModel, BackgroundSamples
from tentaikansoku.pipeline.alignment import TransformSpec
from tentaikansoku.pipeline.artifacts import ImageLayer
from tentaikansoku.pipeline.context import StepContext
from tentaikansoku.pipeline.operators.compose import coverage_fade
from tentaikansoku.pipeline.operators.gradient import GradientParams, GradientRemoveOperator
from tentaikansoku.pipeline.operators.meteor_extract import Geometry, _save_patch, paste_frame
from tentaikansoku.pipeline.segmentation import SkyMask

from .helpers import RecordingObserver


@pytest.mark.parametrize("mode", ["subtract", "divide"])
def test_gradient_preserves_dark_mountain_to_the_boundary(tmp_path: Path, mode: str) -> None:
    h, w = 240, 360
    y, x = np.mgrid[:h, :w].astype(np.float32)
    image = np.repeat((0.04 + y / h * 0.09 + x / w * 0.02)[..., None], 3, axis=2)
    sky = y < 155 - 25 * np.exp(-(((x - 190) / 45) ** 2))
    image[~sky] = 0.012
    np.save(tmp_path / "image.npy", image)
    np.save(tmp_path / "mask.npy", sky.astype(np.uint8) * 255)
    work = tmp_path / "work"
    work.mkdir()
    ctx = StepContext(
        job_id="test",
        step_id="gradient",
        cache_key="test",
        scale="full",
        workdir=work,
        previews_dir=tmp_path / "previews",
        observer=RecordingObserver(),
        cancel_event=threading.Event(),
        pool=None,
    )
    GradientRemoveOperator().run(
        ctx,
        {
            "image": ImageLayer(file="image.npy", width=w, height=h, channels=3).bind(tmp_path),
            "mask": SkyMask(
                file="mask.npy",
                width=w,
                height=h,
                mask_width=w,
                mask_height=h,
                has_ground=True,
                confidence=1.0,
            ).bind(tmp_path),
        },
        GradientParams(mode=mode),
    )
    result = np.load(work / "result.npy")
    assert np.max(np.abs(result[~sky] - image[~sky])) < 1e-7
    assert np.std(result[sky]) < 0.15 * np.std(image[sky])


def _context(tmp_path: Path) -> StepContext:
    work = tmp_path / "work"
    work.mkdir()
    return StepContext(
        job_id="test",
        step_id="gradient",
        cache_key="test",
        scale="full",
        workdir=work,
        previews_dir=tmp_path / "previews",
        observer=RecordingObserver(),
        cancel_event=threading.Event(),
        pool=None,
    )


def test_coverage_fade_is_smooth_and_saturates() -> None:
    cov = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 80.0], dtype=np.float32)
    fade = coverage_fade(cov, 40.0)
    assert fade[0] == 0.0
    assert fade[-2] == pytest.approx(1.0)
    assert fade[-1] == pytest.approx(1.0)
    assert fade[2] == pytest.approx(0.5)
    assert np.all(np.diff(fade) >= 0)


@pytest.mark.parametrize("with_alpha", [True, False])
def test_gradient_keeps_transparent_panorama_edges_premultiplied(
    tmp_path: Path, with_alpha: bool
) -> None:
    """全景渐隐 / 无数据处是按透明度预乘的暗值：不取样，校正量同样预乘，透明处保持为 0。"""
    h, w = 200, 360
    y, x = np.mgrid[:h, :w].astype(np.float32)
    t = np.clip((300.0 - x) / 60.0, 0.0, 1.0)
    alpha = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    sky = y < 160
    clean = 0.04 + 0.06 * x / w + 0.03 * y / h
    image = np.repeat((clean * alpha)[..., None], 3, axis=2).astype(np.float32)
    image[~sky] = 0.012
    alpha[~sky] = 1.0
    np.save(tmp_path / "image.npy", image)
    np.save(tmp_path / "mask.npy", sky.astype(np.uint8) * 255)
    np.save(tmp_path / "alpha.npy", alpha)
    ctx = _context(tmp_path)
    inputs = {
        "image": ImageLayer(file="image.npy", width=w, height=h, channels=3).bind(tmp_path),
        "mask": SkyMask(
            file="mask.npy",
            width=w,
            height=h,
            mask_width=w,
            mask_height=h,
            has_ground=True,
            confidence=1.0,
        ).bind(tmp_path),
    }
    if with_alpha:
        inputs["alpha"] = ImageLayer(file="alpha.npy", width=w, height=h, channels=1).bind(tmp_path)
    GradientRemoveOperator().run(ctx, inputs, GradientParams(mode="subtract"))
    result = np.load(ctx.workdir / "result.npy").mean(axis=2)
    empty = sky & (alpha == 0.0)
    opaque = sky & (alpha >= 0.999) & (y < 140)
    if not with_alpha:
        # 旧行为：无数据处被当作天空取样、整份扣除，透明处不再为 0
        assert np.abs(result[empty]).max() > 0.005
        return
    assert np.abs(result[empty]).max() < 1e-7
    level = float(np.median(result[opaque]))
    assert np.std(result[opaque]) < 0.05 * level
    fading = sky & (alpha > 0.05) & (alpha < 0.95) & (y < 140)
    np.testing.assert_allclose(result[fading], alpha[fading] * level, atol=0.05 * level)


@pytest.mark.parametrize("mode", ["subtract", "divide"])
def test_gradient_soft_boundary_has_no_cap_discontinuity(
    tmp_path: Path, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    h, w = 240, 360
    y, x = np.mgrid[:h, :w].astype(np.float32)
    # 四阶背景在右侧很亮；目标背景远低于原背景，触发旧的 80% 地景保护上限。
    bg = 0.005 + 0.8 * (x / w) ** 4
    alpha = np.clip((160 - y) / 20, 0, 1)
    alpha = (np.round(alpha * 255) / 255).astype(np.float32)
    ground = 0.012
    image = np.repeat((alpha * bg + (1 - alpha) * ground)[..., None], 3, axis=2)

    # 使用真值背景模型，单独验证校正 / 限幅；拟合准确性由 core 的背景模型测试覆盖。
    def exact_model(samples: BackgroundSamples, **_kwargs: object) -> BackgroundModel:
        from math import comb

        coefficients = np.zeros((3, 15), np.float64)
        # x/w = (归一化 x + 1 - 1/w)/2，展开四次多项式。
        for degree in range(5):
            index = (degree + 1) * (degree + 2) // 2 - 1
            coefficients[:, index] = 0.8 / 16 * comb(4, degree) * (1 - 1 / w) ** (4 - degree)
        coefficients[:, 0] += 0.005
        return BackgroundModel("polynomial", np.ones(len(samples.x), bool), 4, coefficients, None)

    monkeypatch.setattr("tentaikansoku.pipeline.operators.gradient.fit_background", exact_model)
    np.save(tmp_path / "image.npy", image)
    np.save(tmp_path / "mask.npy", (alpha * 255).astype(np.uint8))
    work = tmp_path / "work"
    work.mkdir()
    ctx = StepContext(
        job_id="test",
        step_id="gradient",
        cache_key="test",
        scale="full",
        workdir=work,
        previews_dir=tmp_path / "previews",
        observer=RecordingObserver(),
        cancel_event=threading.Event(),
        pool=None,
    )
    GradientRemoveOperator().run(
        ctx,
        {
            "image": ImageLayer(file="image.npy", width=w, height=h, channels=3).bind(tmp_path),
            "mask": SkyMask(
                file="mask.npy",
                width=w,
                height=h,
                mask_width=w,
                mask_height=h,
                has_ground=True,
                confidence=1.0,
            ).bind(tmp_path),
        },
        GradientParams(mode=mode, order=4, neutralize=False, edge_protection=False),
    )
    result = np.load(work / "result.npy")
    # 同一列的纯天空提供实际拟合模型的校正量，排除背景拟合误差的影响。
    if mode == "subtract":
        change = result[100] - image[100]
        expected = image + alpha[..., None] * change[None, ...]
    else:
        gain = result[100] / image[100]
        expected = image * (1 + alpha[..., None] * (gain[None, ...] - 1))
    boundary = (alpha > 0) & (alpha < 1) & (x > w * 0.85)
    assert np.max(np.abs(result[boundary] - expected[boundary])) < 2e-5
    assert np.max(np.abs(result[alpha == 0] - ground)) < 1e-7


def test_meteor_patch_removes_spatial_background_without_erasing_line(tmp_path: Path) -> None:
    h, w = 110, 260
    y, x = np.mgrid[:h, :w].astype(np.float32)
    # 天光变化有斜率和弯曲；常量环中值会留下整个胶囊形软带。
    bg = 0.005 + 0.006 * x / w + 0.02 * (y / h) ** 2
    line = 0.018 * np.exp(-(((y - 55) / 3) ** 2)) * ((x > 40) & (x < 220))
    residual = np.repeat((bg + line)[..., None], 3, axis=2)
    patch = _save_patch(
        "synthetic",
        residual,
        x,
        y,
        (40.0, 55.0, 220.0, 55.0),
        25.0,
        2.0,
        np.ones((h, w), np.float32),
        w,
        h,
        (0, 0),
        str(tmp_path),
    )
    data = np.load(tmp_path / patch.file)
    off_line = (np.abs(y - 55) > 10) & (np.abs(y - 55) < 23) & (x > 60) & (x < 200)
    assert np.max(data[off_line]) < 1e-5
    assert 0.95 < data.sum() / (line.sum() * 3) < 1.05


@pytest.mark.parametrize("placement", ["stars", "ground"])
def test_paste_uses_adjacent_sky_for_a_diffuse_glow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, placement: str
) -> None:
    h, w = 100, 240
    y, x = np.mgrid[:h, :w].astype(np.float32)
    shifts = {"current": (8, 3), "before": (6, 2), "after": (10, 4)}
    images = {}
    for name, (dx, dy) in shifts.items():
        glow = 0.02 + 0.03 * np.exp(-(((x + dx - 128) / 60) ** 2) - ((y + dy - 55) / 16) ** 2)
        images[name] = np.repeat(glow[..., None], 3, axis=2)
    line = np.exp(-(((y - 52) / 1.7) ** 2)) * ((x > 50) & (x < 190)) * 0.012
    images["current"] += line[..., None]
    monkeypatch.setattr(
        "tentaikansoku.pipeline.operators.meteor_extract.load_linear",
        lambda path, **kw: images[path.name],
    )
    np.save(tmp_path / "mask.npy", np.full((h, w), 255, np.uint8))
    specs = {
        name: TransformSpec(
            model="homography", matrix=[[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]
        )
        for name, (dx, dy) in shifts.items()
    }
    seg = (50.0, 52.0, 190.0, 52.0)  # 流星所在帧（current）的像素坐标
    # 星空对齐时输出为基准坐标：current 帧 + (8, 3)
    out = (58.0, 55.0, 198.0, 55.0) if placement == "stars" else seg
    patches = paste_frame(
        (
            "current",
            "current",
            specs["current"],
            [("before", specs["before"]), ("after", specs["after"])],
            [("meteor", *seg, 20.0)],
        ),
        geometry=Geometry(None, None, placement),  # type: ignore[arg-type]
        mask_path=str(tmp_path / "mask.npy"),
        width=w,
        height=h,
        white_balance="camera",
        hot_pixels=None,
        calibration=None,
        feather=2.0,
        out_dir=str(tmp_path),
    )
    data = np.load(tmp_path / patches[0].file)
    assert abs(data.sum() / (line.sum() * 3) - 1) < 0.05
    py, px = np.mgrid[: data.shape[0], : data.shape[1]]
    lum = data.mean(axis=2)
    assert abs(float((px * lum).sum() / lum.sum()) + patches[0].x - (out[0] + out[2]) / 2) < 0.25
    assert abs(float((py * lum).sum() / lum.sum()) + patches[0].y - out[1]) < 0.25
