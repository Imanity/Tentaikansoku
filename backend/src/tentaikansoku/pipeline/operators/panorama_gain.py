"""通过JobManager执行有界的恒星通量诊断，不更改天空缓存。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
from pydantic import BaseModel, Field

from tentaikansoku.core.display import auto_stretch
from tentaikansoku.core.errors import TentaikansokuError
from tentaikansoku.core.io import load_linear_u16
from tentaikansoku.core.panorama_gain import (
    ApertureCatalog,
    GainFit,
    GainObservations,
    aperture_photometry,
    fit_star_response,
    reference_stars,
)
from tentaikansoku.pipeline.artifacts import Artifact
from tentaikansoku.pipeline.frames import FrameAnalysis, ProxyFrames
from tentaikansoku.pipeline.operator import OpContext, Operator, get_input
from tentaikansoku.pipeline.operators.export import ExportedFile, ExportFiles
from tentaikansoku.pipeline.panorama import PanoramaGeometry, PanoramaSources
from tentaikansoku.pipeline.panorama_gain import PanoramaGainDiagnostic, PanoramaGainReport
from tentaikansoku.pipeline.panorama_sampling import source_pixels, valid_sky
from tentaikansoku.pipeline.segmentation import SkyMask


class GainDiagnosticParams(BaseModel):
    max_observations: int = Field(
        60000,
        ge=600,
        le=60000,
        title="测光观测上限",
        description="限制全序列候选观测总数；共同天球候选按确定性哈希抽样，逐张测光，不保存原生解码图。",
    )


@dataclass(frozen=True)
class FramePhotometry:
    xy: np.ndarray[tuple[int, int], np.dtype[np.float64]]
    aperture: ApertureCatalog
    candidates: int
    star_ids: np.ndarray[tuple[int], np.dtype[np.int64]]


def _measure_frame(
    ctx: OpContext,
    sources: PanoramaSources,
    proxies: ProxyFrames,
    geometry: PanoramaGeometry,
    index: int,
    world: np.ndarray[tuple[int, int], np.dtype[np.float64]],
) -> FramePhotometry:
    """一次只读一张原片；位置来自共同天球候选，通量来自同解码设置的原生ROI。"""
    frame = geometry.frames[index].frame
    x, y = source_pixels(geometry.camera.to_core(), world, geometry.frames[index].rotation)
    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= 31)
        & (y >= 31)
        & (x < frame.width - 31)
        & (y < frame.height - 31)
    )
    star_ids = np.flatnonzero(valid)
    xy = np.column_stack((x[valid], y[valid])).astype(np.float64)
    native = load_linear_u16(
        Path(frame.source),
        white_balance=proxies.settings.white_balance,
        hot_pixels=proxies.hot_pixel_map(),
        calibration=proxies.calibration_frames(),
    )
    saturated = np.ones(len(xy), dtype=bool)
    radius = 11
    for i, (x, y) in enumerate(xy):
        if i % 64 == 0:
            ctx.check_cancelled()
        ix, iy = round(x), round(y)
        if radius <= ix < frame.width - radius and radius <= iy < frame.height - radius:
            saturated[i] = (
                np.max(native[iy - radius : iy + radius + 1, ix - radius : ix + radius + 1])
                >= 0.95 * 65535
            )
    mask = sources.resolve("mask")
    assert isinstance(mask, SkyMask)
    measured = aperture_photometry(
        native,
        xy,
        mask.load(),
        saturated,
        radii=(6, 10, 14, 20),
        isolation=22,
        check=ctx.check_cancelled,
    )
    factor = min(1, 1200 / max(frame.width, frame.height))
    preview = auto_stretch(
        cv2.resize(
            native,
            (round(frame.width * factor), round(frame.height * factor)),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
        / np.float32(65535)
    )
    for x, y in xy[measured.indices]:
        cv2.circle(
            preview,
            (round((x + 0.5) * factor - 0.5), round((y + 0.5) * factor - 0.5)),
            3,
            (40, 255, 120),
            1,
            cv2.LINE_AA,
        )
    ctx.preview("measurements", preview)
    del native
    return FramePhotometry(
        xy[measured.indices],
        measured,
        len(xy),
        star_ids[measured.indices],
    )


class PanoramaGainDiagnosticOperator(Operator[GainDiagnosticParams]):
    id: ClassVar[str] = "panorama_gain_diagnostic"
    version: ClassVar[int] = 8
    title: ClassVar[str] = "恒星通量诊断"
    description: ClassVar[str] = "独立留出恒星检验相对径向响应，仅诊断，不应用增益或改变天空。"
    params_model = GainDiagnosticParams
    inputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "sources": PanoramaSources,
        "geometry": PanoramaGeometry,
    }
    outputs: ClassVar[Mapping[str, type[Artifact]]] = {
        "diagnostic": PanoramaGainDiagnostic,
        "files": ExportFiles,
    }

    def run(
        self, ctx: OpContext, inputs: Mapping[str, Artifact], params: GainDiagnosticParams
    ) -> Mapping[str, Artifact]:
        sources = get_input(inputs, "sources", PanoramaSources)
        geometry = get_input(inputs, "geometry", PanoramaGeometry)
        proxies = sources.resolve("proxies")
        assert isinstance(proxies, ProxyFrames)
        count = len(geometry.frames)
        candidates, measured, skipped = [], [], []
        rejections = []
        groups, frames, radii, fluxes, snrs, growths = [], [], [], [], [], []
        coordinates = []
        growth_errors = []
        camera = geometry.camera.to_core()
        if count <= 300:
            analysis, mask = sources.resolve("analysis"), sources.resolve("mask")
            assert isinstance(analysis, FrameAnalysis)
            assert isinstance(mask, SkyMask)
            quality = {q.id: q for q in analysis.frames}
            sky = mask.load()
            catalogs = []
            # 最多16张跨时段目录构造候选，限制关联的工作集；测光覆盖所有帧。
            for i in np.unique(np.linspace(0, count - 1, min(count, 16)).astype(int)):
                ctx.check_cancelled()
                frame = geometry.frames[i]
                stars = np.load(analysis.path(quality[frame.frame.id].stars or ""))[:2000]
                xy = np.column_stack((stars["x"], stars["y"])).astype(np.float64)
                good = (
                    valid_sky(sky, camera, xy[:, 0].astype(np.float32), xy[:, 1].astype(np.float32))
                    > 0.95
                )
                catalogs.append(
                    camera.pixel_to_ray(xy[good, 0], xy[good, 1])
                    @ np.asarray(frame.rotation.matrix).T
                )
            world = reference_stars(
                catalogs,
                1.5 / camera.focal_px,
                min(4000, params.max_observations // count),
                check=ctx.check_cancelled,
            )
            for i, frame in enumerate(geometry.frames):
                ctx.check_cancelled()
                try:
                    result = _measure_frame(ctx, sources, proxies, geometry, i, world)
                except TentaikansokuError as exc:
                    ctx.log.warning(
                        "恒星通量源片不可读，跳过", frame_id=frame.frame.id, error=str(exc)
                    )
                    skipped.append(frame.frame.id)
                    result = FramePhotometry(
                        np.empty((0, 2)),
                        ApertureCatalog(
                            np.empty(0, np.int64), np.empty((0, 3)), np.empty(0), np.empty(0)
                        ),
                        0,
                        np.empty(0, np.int64),
                    )
                candidates.append(result.candidates)
                measured.append(len(result.xy))
                rejections.append(result.aperture.rejected)
                xy, aperture = result.xy, result.aperture
                coordinates.append(xy)
                groups.append(result.star_ids)
                radii.append(
                    ((xy[:, 0] - camera.cx) ** 2 + (xy[:, 1] - camera.cy) ** 2)
                    / ((camera.width / 2) ** 2 + (camera.height / 2) ** 2)
                )
                frames.append(np.full(len(xy), i, np.int64))
                fluxes.append(aperture.flux)
                snrs.append(aperture.snr)
                growths.append(aperture.growth)
                growth_errors.append(aperture.growth_error)
                ctx.progress(i + 1, count, "测量未饱和孤立星", fraction=0.85 * (i + 1) / count)
            data = GainObservations(
                np.concatenate(frames),
                np.concatenate(groups),
                np.concatenate(radii),
                np.concatenate(fluxes),
                np.concatenate(snrs),
                np.concatenate(growths),
                np.concatenate(growth_errors),
            )
            ctx.progress(9, 10, "独立恒星留出验证")
            fit = fit_star_response(
                data,
                count,
                anchor=next(
                    i for i, f in enumerate(geometry.frames) if f.frame.id == geometry.anchor
                ),
                check=ctx.check_cancelled,
            )
            assert data.growth_error is not None
            np.savez_compressed(
                ctx.workdir / "measurements.npz",
                frame=data.frame,
                star=data.star,
                radius_squared=data.radius_squared,
                flux=data.flux,
                snr=data.snr,
                growth=data.growth,
                xy=np.concatenate(coordinates),
                growth_error=data.growth_error,
            )
        else:
            fit = GainFit(reason="budget_or_frames")
        report = PanoramaGainReport(
            fit=fit,
            anchor=geometry.anchor,
            photometry_method="background_plane_correlated_noise",
            growth_filter="noise_chi2",
            frame_ids=[f.frame.id for f in geometry.frames],
            candidates=candidates,
            measured=measured,
            rejections=rejections,
            skipped=skipped,
        )
        (ctx.workdir / "gain-diagnostic.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        ctx.metric("gain_diagnostic_passed", float(fit.accepted))
        ctx.metric("gain_validation_before", fit.before)
        ctx.metric("gain_validation_after", fit.after)
        ctx.metric("gain_validation_stars", fit.validation_stars)
        ctx.metric("gain_measured", sum(measured))
        ctx.metric("gain_noise_consistent_stars", fit.noise_consistent_stars)
        ctx.metric("gain_unstable_stars", fit.unstable_stars)
        ctx.log.info(
            "恒星通量诊断完成，未应用增益",
            reason=fit.reason,
            before=fit.before,
            after=fit.after,
            gain_min=fit.gain_min,
            gain_max=fit.gain_max,
        )
        ctx.progress(1, 1, "恒星通量诊断完成")
        files = [
            ExportedFile(name=p.name, size=p.stat().st_size, format="metadata")
            for p in sorted(ctx.workdir.iterdir())
            if p.suffix in {".json", ".npz"}
        ]
        return {
            "diagnostic": PanoramaGainDiagnostic(report=report),
            "files": ExportFiles(files=files),
        }
