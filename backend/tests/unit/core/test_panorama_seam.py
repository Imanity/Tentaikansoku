"""有真值颜色走廊和亮星位置的单源接缝。"""

import numpy as np

from tentaikansoku.core.panorama_seam import SeamSource, optimize_pair_seam


def _scene(star: bool = False) -> tuple:
    yy, xx = np.mgrid[:100, :140]
    base = np.repeat((0.03 + 0.002 * np.sin(yy * 0.05))[..., None], 3, axis=2).astype(np.float32)
    if star:
        base += (0.12 * np.exp(-((xx - 55) ** 2 + (yy - 50) ** 2) / 5))[..., None].astype(
            np.float32
        )
    other = base + (0.01 * (1 - np.exp(-((xx - 55) ** 2) / 8)))[..., None].astype(np.float32)
    labels = np.where(xx < 70, 0, 1).astype(np.int32)
    score = np.full(xx.shape, 0.3, np.float32)
    valid = np.ones(xx.shape, bool)
    return SeamSource(base, valid, score), SeamSource(other, valid, score), labels, score


def test_cut_follows_known_low_disagreement_corridor() -> None:
    a, b, labels, score = _scene()
    cut = optimize_pair_seam(a, b, labels, (0, 1), score, check=lambda: None)
    _y, x = np.nonzero(cut.labels[:, 1:] != cut.labels[:, :-1])
    assert cut.changed > 500
    assert abs(float(np.median(x)) - 55) < 3
    assert cut.after < cut.before * 0.3
    assert np.array_equal(cut.labels[:, :45], labels[:, :45])
    assert np.array_equal(cut.labels[:, 95:], labels[:, 95:])


def test_cut_detours_around_shared_bright_star() -> None:
    a, b, labels, score = _scene(star=True)
    cut = optimize_pair_seam(a, b, labels, (0, 1), score, check=lambda: None)
    y, x = np.nonzero(cut.labels[:, 1:] != cut.labels[:, :-1])
    assert cut.changed > 0
    assert np.min(np.hypot(x - 55, y - 50)) >= 3
    assert abs(float(np.median(x)) - 55) < 4


def test_invalid_and_poor_corner_sources_are_never_selected() -> None:
    a, b, labels, score = _scene()
    valid_b = b.valid.copy()
    valid_b[20:35, :62] = False
    score_b = b.score.copy()
    score_b[65:80, :65] = 0.1
    b = SeamSource(b.image, valid_b, score_b)
    labels[90:, :20] = -1
    cut = optimize_pair_seam(a, b, labels, (0, 1), score, check=lambda: None)
    assert not np.any((cut.labels == 1) & (~valid_b | (score_b < score - 0.06)))
    assert np.array_equal(cut.labels < 0, labels < 0)
    assert cut.after <= cut.before


def test_pair_without_adjacent_regions_keeps_existing_sources() -> None:
    a, b, labels, score = _scene()
    labels[:, 65:75] = 2
    cut = optimize_pair_seam(a, b, labels, (0, 1), score, check=lambda: None)
    assert cut.changed == 0
    assert np.array_equal(cut.labels, labels)


def test_fragmented_large_graph_stays_within_node_budget() -> None:
    yy, xx = np.mgrid[:400, :400]
    labels = ((xx // 10 + yy // 10) % 2).astype(np.int32)
    image = np.full((400, 400, 3), 0.03, np.float32)
    source = SeamSource(image, np.ones((400, 400), bool), np.full((400, 400), 0.3, np.float32))
    cut = optimize_pair_seam(source, source, labels, (0, 1), source.score, check=lambda: None)
    assert cut.budget_limited
    assert cut.changed == 0
    assert np.array_equal(cut.labels, labels)
