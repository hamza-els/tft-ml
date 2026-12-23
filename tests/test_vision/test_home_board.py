"""Whose board is on screen, from the arena's colours (src/vision/arena.py: home_board_rows)."""

from src.vision.arena import home_board_rows

STREET, STAGE, OTHER = [130.0] * 12, [200.0] * 12, [60.0] * 12


def _rows(stage, sig, n, own=0, away=0):
    return [{"stage": stage, "arena_sig": sig, "augments": ["a"] * own, "away_augments": away} for _ in range(n)]


def test_an_arena_that_changes_during_the_game_stays_his_own():
    """Set 19 (2026-12-23): his street arena becomes a concert stage at 3-1; stage 1 read as someone else's board."""
    rows = (_rows(1, STREET, 30) + _rows(2, STREET, 60, own=1) + _rows(2, STREET, 5, own=1, away=1)
            + _rows(3, STAGE, 200, own=2) + _rows(3, STAGE, 5, own=2, away=2))
    assert all(home_board_rows(rows))


def test_an_away_fight_is_not_his_board_before_or_after_the_change():
    rows = (_rows(2, STREET, 60, own=1) + _rows(2, OTHER, 5, own=1, away=1) + _rows(3, STAGE, 200, own=2)
            + _rows(3, STREET, 5, own=2, away=2) + _rows(3, STAGE, 200, own=2) + _rows(3, OTHER, 5, own=2, away=2))
    home = home_board_rows(rows)
    assert not any(home[60:65]) and not any(home[-5:])
    assert not any(home[265:270])       # a street like his old one, long after his own changed: another player's


def test_frames_without_a_bar_follow_the_arena_of_that_time():
    rows = _rows(2, STREET, 60, own=1) + _rows(2, STREET, 5) + _rows(3, STAGE, 200, own=2) + _rows(3, STAGE, 5) + _rows(3, OTHER, 5)
    home = home_board_rows(rows)
    assert all(home[60:65]) and all(home[-10:-5]) and not any(home[-5:])
