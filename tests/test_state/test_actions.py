"""The player's actions from cleaned states (src/state/actions.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state.actions import derive_actions, diff_units, sell_value, steady_gold  # noqa: E402
from src.state.game_data import load_game_data  # noqa: E402

GAME = load_game_data()
SHOP_A = ["Yorick", "Karma", "Rakan", "Akali", "Kobuko"]
SHOP_B = ["Varus", "Leona", "Azir", "Diana", "Shen"]


def _row(frame, gold, shop, bench=(), board=(), level=4, xp=0, need=10, planning=True, round_num=3):
    return {"frame": frame, "stage": 2, "round_num": round_num, "planning": planning, "home_board": True,
            "shop_visible": True, "shop_slots": list(shop), "gold": gold, "level": level,
            "xp_current": xp, "xp_needed": need,
            "bench": [{"name": n, "star": s, "slot": k} for n, s, k in bench],
            "board": [{"name": n, "star": s, "hex": list(h)} for n, s, h in board]}


def _kinds(actions):
    return [(a["kind"], a.get("name")) for a in actions if a["kind"] not in ("income",)]


def test_sell_values_match_the_published_table():
    table = {1: [1, 2, 3, 4, 5], 2: [3, 5, 8, 11, 14], 3: [9, 17, 26, 35, 44]}
    for star, prices in table.items():
        assert [sell_value(cost, star) for cost in range(1, 6)] == prices


def test_diff_units_moves_and_swaps():
    a = (("Azir", 1, ("h", 3, 3)), ("Karma", 1, ("s", 0)), ("Rakan", 1, ("s", 1)))
    b = (("Azir", 1, ("h", 3, 4)), ("Karma", 1, ("s", 1)), ("Rakan", 1, ("s", 0)))
    moves, vanished, appeared = diff_units(a, b)
    assert sorted((m[0], m[2], m[3]) for m in moves) == [
        ("Azir", ("h", 3, 3), ("h", 3, 4)), ("Karma", ("s", 0), ("s", 1)), ("Rakan", ("s", 1), ("s", 0))]
    assert not vanished and not appeared


def test_buy_reroll_xp_move_sell_in_one_round():
    shop1 = [None] + SHOP_A[1:]
    rows = [
        _row(10, 20, SHOP_A), _row(11, 20, SHOP_A),
        _row(12, 19, shop1, bench=[("Yorick", 1, 0)]), _row(13, 19, shop1, bench=[("Yorick", 1, 0)]),    # buy
        _row(14, 17, SHOP_B, bench=[("Yorick", 1, 0)]), _row(15, 17, SHOP_B, bench=[("Yorick", 1, 0)]),  # reroll
        _row(16, 13, SHOP_B, bench=[("Yorick", 1, 0)], xp=4), _row(17, 13, SHOP_B, bench=[("Yorick", 1, 0)], xp=4),
        _row(18, 13, SHOP_B, board=[("Yorick", 1, (3, 3))], xp=4), _row(19, 13, SHOP_B, board=[("Yorick", 1, (3, 3))], xp=4),
        _row(20, 14, SHOP_B, xp=4), _row(21, 14, SHOP_B, xp=4),                                           # sell
    ]
    actions, stats = derive_actions(rows, GAME)
    assert _kinds(actions) == [("buy", "Yorick"), ("reroll", None), ("buy_xp", None), ("to_board", "Yorick"),
                               ("sell", "Yorick")]
    assert all(a["confirmed"] for a in actions)
    buy = actions[0]
    assert buy["slot"] == 0 and buy["cost"] == 1 and buy["state_frame"] == 11 and buy["frame"] == 12
    assert actions[3]["from"] == ["s", 0] and actions[3]["to"] == ["h", 3, 3]
    assert actions[4]["value"] == 1


def test_gold_shown_late_still_confirms_the_sale():
    # the unit is gone on frame 12, the gold counter rises only on frame 14 (4U1ElMhf6m8/game_00 1555 -> 1558)
    rows = [_row(10, 5, SHOP_A, bench=[("Azir", 1, 0)]), _row(11, 5, SHOP_A, bench=[("Azir", 1, 0)]),
            _row(12, 5, SHOP_A), _row(13, 5, SHOP_A), _row(14, 8, SHOP_A), _row(15, 8, SHOP_A)]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("sell", "Azir")] and actions[0]["confirmed"] and actions[0]["value"] == 3


def test_unit_in_hand_and_one_row_misreads_are_no_actions():
    hold = _row(12, 5, SHOP_A, board=[("Azir", 1, (2, 2))])
    hold["shop_slots"] = [None] * 5                     # the sell panel: Azir held over the board
    blip = _row(14, 5, SHOP_A, bench=[("Rakan", 1, 0)])  # one row only
    rows = [_row(10, 5, SHOP_A, bench=[("Azir", 1, 0)]), _row(11, 5, SHOP_A, bench=[("Azir", 1, 0)]), hold,
            _row(13, 5, SHOP_A, bench=[("Azir", 1, 0)]), blip, _row(15, 5, SHOP_A, bench=[("Azir", 1, 0)]),
            _row(16, 5, SHOP_A, bench=[("Azir", 1, 0)])]
    actions, _ = derive_actions(rows, GAME)
    assert actions == []


def test_gold_misread_is_ignored():
    rows = [_row(10, 50, SHOP_A), _row(11, 50, SHOP_A), _row(12, 47280, SHOP_A), _row(13, 50, SHOP_A),
            _row(14, 5, SHOP_A), _row(15, 50, SHOP_A), _row(16, 50, SHOP_A)]
    g = steady_gold(rows)
    assert g[2] is None and g[4] is None
    actions, _ = derive_actions(rows, GAME)
    assert actions == []


def test_three_copies_become_a_two_star():
    shop = ["Yorick", None, None, None, None]
    rows = [_row(10, 9, shop, bench=[("Yorick", 1, 0), ("Yorick", 1, 1)]),
            _row(11, 9, shop, bench=[("Yorick", 1, 0), ("Yorick", 1, 1)]),
            _row(12, 8, [None] * 4 + ["Karma"], bench=[("Yorick", 2, 0)]),
            _row(13, 8, [None] * 4 + ["Karma"], bench=[("Yorick", 2, 0)])]
    actions, _ = derive_actions(rows, GAME)
    kinds = _kinds(actions)
    assert ("buy", "Yorick") in kinds and ("star_up", "Yorick") in kinds and ("sell", "Yorick") not in kinds
    assert all(a["confirmed"] for a in actions)
