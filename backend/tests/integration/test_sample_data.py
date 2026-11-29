"""真实样张检查（ADR-0005 兼容矩阵）。设置 ``TKS_SAMPLE_DATA`` 指向样例根目录时运行。

每次只取少量文件（默认每个文件夹 2 张 RAW），避免大目录拖慢测试。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tentaikansoku.core.io import RAW_EXTENSIONS, load_linear, load_luminance, probe_source
from tentaikansoku.core.quality import frame_metrics
from tentaikansoku.core.stars.detect import detect_stars

pytestmark = pytest.mark.sample_data

_PER_FOLDER = 2
_MAX_FOLDERS = 8


def _sample_raws() -> list[Path]:
    root = os.environ.get("TKS_SAMPLE_DATA")
    if not root or not Path(root).is_dir():
        return []
    folders = [Path(root), *sorted(p for p in Path(root).iterdir() if p.is_dir())]
    picked: list[Path] = []
    for folder in folders[:_MAX_FOLDERS]:
        raws = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in RAW_EXTENSIONS
        )
        picked.extend(raws[:_PER_FOLDER])
    return picked


SAMPLES = _sample_raws()


@pytest.mark.skipif(not SAMPLES, reason="未设置 TKS_SAMPLE_DATA 或其中没有 RAW 样张")
@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name)
def test_raw_sample_decodes_consistently(path: Path) -> None:
    probe = probe_source(path, thumbnail_size=400)
    assert probe.kind == "raw"
    assert probe.metadata.make
    assert probe.metadata.model
    assert probe.metadata.exposure_s
    assert probe.metadata.iso

    if probe.thumbnail is not None:  # 内嵌预览与解码结果方向一致
        th, tw = probe.thumbnail.shape[:2]
        assert (tw >= th) == (probe.width >= probe.height)

    half = load_linear(path, half_size=True)
    assert half.dtype == np.float32
    assert half.shape[2] == 3
    assert abs(half.shape[1] - probe.width / 2) <= 1
    assert abs(half.shape[0] - probe.height / 2) <= 1
    # 裁掉无效区后不应有大片全黑的边（ILCE-7M5 未裁切时右 / 下边是无效像素）
    for edge in (half[:, -4:], half[-4:, :], half[:, :4], half[:4, :]):
        assert float(np.median(edge)) > 0.0

    lum = load_luminance(path, binning=2)
    assert lum.shape == half.shape[:2] or abs(lum.shape[0] - half.shape[0]) <= 1
    metrics = frame_metrics(detect_stars(lum), pixel_scale=2)
    assert metrics.star_count > 50
