"""短线方向不确定、轨迹拆段和弱宽线的合成回归；不使用实拍坐标拟合规则。"""

from __future__ import annotations

import math

import numpy as np

from tentaikansoku.core import meteors
from tentaikansoku.core.meteors import Streak, associate, classify


def _line(frame: int, cx: float, length: float = 40, angle: float = 0, width: float = 3) -> Streak:
    ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return Streak(
        frame,
        cx - length / 2 * ux,
        80 - length / 2 * uy,
        cx + length / 2 * ux,
        80 + length / 2 * uy,
        width,
        10,
        20,
    )


def test_short_uncertain_line_joins_established_track_but_unrelated_meteors_do_not() -> None:
    seed = [_line(i, 20 + 45 * i) for i in range(3)]
    short = _line(3, 155, 18, 8)
    wrong_position = _line(3, 40, 18, 8)
    long_different_direction = _line(3, 155, 50, 8, width=2)
    wrong_time = _line(7, 335, 18, 8)
    ids = associate([*seed, short, wrong_position, long_different_direction, wrong_time])
    assert ids[0] is not None
    assert len(set(ids[:4])) == 1
    assert ids[4:] == [None, None, None]


def test_two_frame_track_does_not_relax_direction_without_more_evidence() -> None:
    ids = associate([_line(0, 20), _line(1, 65), _line(2, 110, 18, 8)])
    assert ids[0] == ids[1]
    assert ids[2] is None


def _piece(cx: float, cy: float, length: float, angle: float, seed: int) -> meteors._Piece:
    rng = np.random.default_rng(seed)
    along = np.linspace(-length / 2, length / 2, 120)
    across = rng.normal(0, 0.6, len(along))
    ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return meteors._piece(
        cx + along * ux - across * uy, cy + along * uy + across * ux, np.ones(len(along))
    )


def test_close_short_fragment_with_noisy_direction_is_merged() -> None:
    first = _piece(80, 80, 100, 0, 0)
    angle = math.radians(8)
    second = _piece(132 + 10 * math.cos(angle), 80 + 10 * math.sin(angle), 20, 8, 1)
    merged = meteors._merge([first, second], max_gap=25)
    assert len(merged) == 1
    assert 119 < merged[0].length < 125
    assert merged[0].width < 4


def test_angular_relaxation_does_not_bridge_a_large_gap() -> None:
    first = _piece(80, 80, 100, 0, 0)
    angle = math.radians(8)
    second = _piece(140 + 10 * math.cos(angle), 80 + 10 * math.sin(angle), 20, 8, 1)
    assert len(meteors._merge([first, second], max_gap=25)) == 2


def test_blinking_evidence_applies_to_the_entire_aircraft_track() -> None:
    blink = tuple(1.0 if i % 6 == 0 else 0.05 for i in range(32))
    quiet = _line(0, 20)
    lit = Streak(1, 45, 80, 85, 80, 3, 10, 20, blink)
    separate = _line(2, 120)
    classes = classify([quiet, lit, separate], [0, 0, 1], image_width=900)
    assert [c.kind for c in classes] == ["plane", "plane", "satellite"]


def test_weak_broad_short_candidate_needs_review_without_discarding_it() -> None:
    hump = tuple(math.sin(math.pi * (i + 0.5) / 32) ** 1.5 for i in range(32))
    cases = [
        Streak(0, 20, 80, 65, 80, width, snr, 10, hump)
        for width, snr in [(7.5, 4.0), (2.0, 4.0), (7.5, 12.0)]
    ]
    classes = classify(cases, [None] * 3, image_width=2048)
    assert all(c.kind == "meteor" for c in classes)
    assert classes[0].confidence < 0.7
    assert classes[1].confidence >= 0.7
    assert classes[2].confidence >= 0.7
