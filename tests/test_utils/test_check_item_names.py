"""scripts/check_item_names.py: which pictures of an item the page shows."""

import numpy as np

from scripts.check_item_names import choose, spread


def test_the_odd_picture_is_always_shown():
    """A wrong reading looks unlike the rest: it must be among the pictures, however many right ones there are."""
    usual = np.tile([1.0, 0.0, 0.0], (30, 1)) + np.random.default_rng(0).normal(0, 0.02, (30, 3))
    vecs = np.vstack([usual[:17], [[0.0, 1.0, 0.0]], usual[17:]])
    assert 17 in choose(vecs, 6)


def test_few_pictures_are_all_shown():
    assert sorted(choose(np.eye(3), 6)) == [0, 1, 2]


def test_places_come_from_different_games():
    places = [("v", "game_00", i, 0) for i in range(50)] + [("v", "game_01", 1, 0), ("w", "game_00", 1, 0)]
    got = spread(places, 3)
    assert len({p[:2] for p in got}) == 3
    assert len(spread(places, 10)) == 10
