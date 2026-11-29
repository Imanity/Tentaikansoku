from __future__ import annotations

import numpy as np

from tentaikansoku.core.tiles import dzi_xml, level_size, max_level, pyramid_tiles


def test_levels_follow_deep_zoom_convention() -> None:
    assert max_level(7008, 4672) == 13
    assert level_size(7008, 4672, 13) == (7008, 4672)
    assert level_size(7008, 4672, 12) == (3504, 2336)
    assert level_size(7008, 4672, 0) == (1, 1)
    assert 'TileSize="256"' in dzi_xml(10, 20, tile_size=256)


def test_pyramid_covers_every_level() -> None:
    image = np.zeros((300, 600, 3), dtype=np.uint8)
    tiles = list(pyramid_tiles(image, tile_size=256))
    top = [t for t in tiles if t[0] == max_level(600, 300)]
    assert sorted((c, r) for _, c, r, _ in top) == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
    assert top[-1][3].shape[:2] == (300 - 256, 600 - 512)
    assert {level for level, *_ in tiles} == set(range(max_level(600, 300) + 1))
