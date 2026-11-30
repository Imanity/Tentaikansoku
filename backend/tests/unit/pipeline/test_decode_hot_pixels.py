"""decode 的热像素检测工作函数：逐帧分数落盘、分段汇总与整幅一致、抽帧。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from tentaikansoku.core.errors import DecodeError
from tentaikansoku.core.hotpixels import SCORE_SCALE, excess_score, find_hot_pixels
from tentaikansoku.pipeline.operators import decode
from tentaikansoku.testing.synthetic import CfaSpec, cfa_sequence


@pytest.fixture
def frames(monkeypatch: pytest.MonkeyPatch) -> list[npt.NDArray[np.uint16]]:
    sequence, _ = cfa_sequence(CfaSpec(frames=6, width=200, height=150))

    def fake_read_cfa(path: Path) -> npt.NDArray[np.uint16] | None:
        if path.name == "broken.ARW":
            raise DecodeError("截断")
        if path.name == "xtrans.RAF":
            return None
        return sequence[int(path.stem)]

    monkeypatch.setattr(decode, "read_cfa", fake_read_cfa)
    return sequence


def test_band_aggregation_matches_whole_frame(
    frames: list[npt.NDArray[np.uint16]], tmp_path: Path
) -> None:
    shapes = [decode.hot_pixel_score((i, f"{i}.ARW"), out_dir=str(tmp_path)) for i in range(6)]
    assert shapes == [(150, 200)] * 6
    files = [str(tmp_path / f"{i}.npy") for i in range(6)]
    bands = [(y, min(150, y + 32)) for y in range(0, 150, 32)]
    banded = np.concatenate([decode.hot_pixel_band(b, files=files, height=150) for b in bands])

    total = np.sum([excess_score(f).astype(np.int32) for f in frames], axis=0)
    whole = find_hot_pixels(total.astype(np.float32) / np.float32(SCORE_SCALE * 6), 6)
    assert {tuple(c) for c in banded.tolist()} == {tuple(c) for c in whole.tolist()}
    assert len(whole) > 0


def test_score_skips_unusable_frames(frames: list[npt.NDArray[np.uint16]], tmp_path: Path) -> None:
    assert decode.hot_pixel_score((0, "xtrans.RAF"), out_dir=str(tmp_path)) is None
    assert decode.hot_pixel_score((1, "broken.ARW"), out_dir=str(tmp_path)) is None
    assert not list(tmp_path.iterdir())


def test_sample_evenly_keeps_ends_and_order() -> None:
    items = list(range(100))
    picked = decode.sample_evenly(items, 16)
    assert len(picked) == 16
    assert picked[0] == 0
    assert picked[-1] == 99
    assert picked == sorted(picked)
    assert decode.sample_evenly(items[:5], 16) == items[:5]
