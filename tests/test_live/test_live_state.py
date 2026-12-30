"""The state a live tool has: cleaned from the frames so far, with the round's history (src/live/state.py)."""
from src.live.state import LiveGame
from src.state.game_data import load_game_data

GAME = load_game_data("TFTSet18")


def row(frame, stage, rnd, gold=10, **more):
    return {"frame": frame, "time_sec": frame / 2, "in_game": True, "shop_visible": True, "planning": True, "timer_fill": 0.9, "arena_sig": [0.0] * 9,
            "stage": stage, "round_num": rnd, "gold": gold, "level": 4, "hp": 90, "xp_current": 2, "xp_needed": 10, "streak": 0, "other_hp": [],
            "shop_slots": ["Lux", "Garen", None, None, None], "shop": [], "bench_items": [], "augments": [], "augment_tiers": [], "away_augments": [],
            "units_raw": [], "bench_slots": [], **more}


def test_nothing_to_say_before_a_game_is_on():
    live = LiveGame(GAME)
    live.add({"frame": 1, "in_game": False})
    assert live.now() is None


def test_the_state_is_the_newest_frame_with_the_round_it_began_with():
    live = LiveGame(GAME)
    for i in range(6):
        live.add(row(100 + i, 2, 3, gold=20))
    state, before = live.now()
    assert (state["frame"], state["stage"], state["round_num"], state["gold"]) == (105, 2, 3, 20)
    assert state["round_start"]["gold"] == 20 and before == []


def test_past_rounds_are_kept_after_their_frames_left_the_window():
    live = LiveGame(GAME, window=6)
    for k, (rnd, gold, hp) in enumerate(((2, 11, 90), (3, 22, 80), (5, 33, 70))):
        for i in range(6):
            live.add(row(100 * (k + 1) + i, 2, rnd, gold=gold, hp=hp))
            live.now()
    state, _ = live.now()
    assert [(p["gold"], p["hp_lost"]) for p in state["past_rounds"]] == [(22, 10), (11, 10)]


def test_a_new_game_starts_from_nothing():
    live = LiveGame(GAME)
    for i in range(6):
        live.add(row(100 + i, 5, 2, gold=50))
    for i in range(6):
        live.add(row(900 + i, 1, 2, gold=3))
    state, _ = live.now()
    assert (state["stage"], state["gold"], state["past_rounds"]) == (1, 3, [])


def test_one_misread_stage_is_no_new_game():
    live = LiveGame(GAME)
    for i in range(6):
        live.add(row(100 + i, 5, 2, gold=50))
    live.add(row(106, 1, 2, gold=50))
    live.add(row(107, 5, 2, gold=50))
    assert live.now()[0]["stage"] == 5
