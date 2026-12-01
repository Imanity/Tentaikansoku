"""场景识别（core.scenario）：星点位移、规则分类。"""

from __future__ import annotations

import numpy as np
import pytest

from tentaikansoku.core.scenario import ScenarioEvidence, classify_scenario, star_motion


def _stars(seed: int = 0, n: int = 300) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 4000, (n, 2))


def test_star_motion_measures_the_shift_between_frames() -> None:
    a = _stars()
    assert star_motion(a, a + np.array([3.0, -4.0]), max_distance=60) == pytest.approx(
        5.0, abs=0.01
    )
    assert star_motion(a, a + 0.2, max_distance=60) == pytest.approx(0.28, abs=0.01)
    # 匹配不上（完全不同的星场）或星太少：无法判断
    assert star_motion(a, _stars(seed=1), max_distance=5) is None
    assert star_motion(a[:5], a[:5], max_distance=60) is None


@pytest.mark.parametrize(
    ("evidence", "scene"),
    [
        (
            ScenarioEvidence(6000, star_motion_px=6.0, ground_shift_px=0.3, ground_response=0.8),
            "fixed",
        ),
        (
            ScenarioEvidence(6000, star_motion_px=0.3, ground_shift_px=90, ground_response=0.6),
            "tracking",
        ),
        (
            ScenarioEvidence(6000, star_motion_px=0.3, ground_shift_px=None, ground_response=0.05),
            "tracking",
        ),
        (ScenarioEvidence(6000, star_motion_px=0.2), "tracking"),
        (ScenarioEvidence(6000, star_motion_px=6.0, panel_jumps=3), "panorama"),
        (ScenarioEvidence(6000), "unknown"),
    ],
)
def test_rules(evidence: ScenarioEvidence, scene: str) -> None:
    guess = classify_scenario(evidence)
    assert guess.kind == scene
    assert guess.reasons
    strong = evidence.ground_response is not None and evidence.star_motion_px is not None
    if scene in ("fixed", "tracking") and strong:
        assert guess.confidence >= 0.9
