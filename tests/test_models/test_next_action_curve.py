"""How the data-size test splits its games (scripts/next_action_curve.py)."""

from scripts.next_action_curve import draw, identity, runs, spread

GAMES = [f"vod{i // 6}__game_{i % 6:02d}" for i in range(60)]


def test_a_draw_has_the_size_asked_for_and_no_game_in_both_parts():
    train, val = draw(GAMES, 50, seed=0)
    assert len(train) == 45 and len(val) == 5 and not set(train) & set(val)
    assert len(draw(GAMES, 10, seed=0)[1]) == 2


def test_the_same_draw_comes_out_twice_and_another_seed_gives_other_games():
    assert draw(GAMES, 25, seed=1) == draw(GAMES, 25, seed=1)
    assert set(sum(draw(GAMES, 25, seed=1), [])) != set(sum(draw(GAMES, 25, seed=2), []))


def test_sizes_beyond_the_games_there_are_become_all_of_them_once():
    sizes = [s for s, _ in runs((25, 50, 100, 150), total=60)]
    assert sorted(set(sizes)) == [25, 50, 60] and sizes.count(60) == 3 and sizes.count(25) == 6


def test_the_spread_is_zero_when_every_game_scores_the_same_and_grows_with_their_differences():
    same = [{"n": 100, "action": 0.5}] * 10
    apart = [{"n": 100, "action": a} for a in (0.3, 0.7) * 5]
    assert spread(same, "action") == 0
    assert 0.04 < spread(apart, "action") < 0.09


def test_fewer_repeats_are_the_first_of_the_full_plan():
    """A short run first, the rest later: what is done must be part of the plan (2026-12-26, a slow graphics card)."""
    from scripts.next_action_curve import runs
    full, one = runs((25, 50, 100, 150), 143), runs((25, 50, 100, 150), 143, draws=1)
    assert one == [(25, 0), (50, 0), (100, 0), (143, 0)] and set(one) <= set(full)


def test_a_training_with_other_settings_is_another_training():
    old = {"mode": "shared", "model": "mlp", "size": 25, "draw": 0}                 # from before the settings were stored
    assert identity(old) == identity({**old, "batch": 128, "lr": None, "decay": False})
    assert identity(old) != identity({**old, "batch": 512, "lr": 2e-3, "decay": True})
