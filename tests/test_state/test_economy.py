"""Round income and win gold (src/state/economy.py), and the action reader's use of them."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.state.actions import derive_actions, proven  # noqa: E402
from src.state.economy import is_next, round_income, win_rows  # noqa: E402
from test_actions import GAME, SHOP_A, SHOP_B, _kinds, _row  # noqa: E402


def test_round_income_as_seen_on_footage():
    # (round, gold held, streak) -> gold that came: 4U1ElMhf6m8/game_04 and Cu-Mg0jpCSs/game_02
    seen = {((2, 2), 0, 0): 4, ((2, 6), 20, -1): 7, ((3, 1), 40, 1): 9, ((3, 3), 51, 1): 10, ((4, 3), 50, -2): 11,
            ((5, 1), 12, -5): 8, ((2, 7), 16, 5): 8, ((6, 2), 1, 6): 8, ((1, 4), 0, 0): 2, ((2, 1), 0, 0): 3,
            ((2, 5), 17, 3): 0}                       # after the carousel: already paid at 2-4
    assert {k: round_income(*k) for k in seen} == seen


def test_round_order_and_win_rows():
    assert is_next((1, 4), (2, 1)) and is_next((2, 7), (3, 1)) and is_next((3, 2), (3, 3))
    assert not is_next((2, 3), (2, 5)) and not is_next((2, 7), (3, 2))
    assert win_rows([{"streak": s} for s in (-2, None, 1, 1, 2, -1, -2, 0)]) == {2, 4}


def _over_a_round(bench, after, gold, streaks=(1, 2, 2), rnd=(3, 4), shop=SHOP_B):
    """Planning with 20 gold, a won fight, the next round's planning with `gold`."""
    a = [dict(_row(f, 20, SHOP_A, bench=bench, round_num=2), streak=streaks[0]) for f in (10, 12)]
    w = [dict(_row(f, 21, SHOP_A, planning=False, round_num=2), streak=streaks[1]) for f in (60, 62)]
    b = [dict(_row(f, gold, shop, bench=after, round_num=3), streak=streaks[2]) for f in (80, 82)]
    return a + w + b


def test_move_across_a_round_is_confirmed_by_the_income():
    # 21 held: 5 + 2 interest + 1 streak
    rows = _over_a_round([("Azir", 1, 0)], [("Azir", 1, 4)], 29)
    actions, stats = derive_actions(rows, GAME)
    move = next(a for a in actions if a["kind"] == "move_bench")
    assert move["confirmed"] and move["check"] == "confirmed" and not stats["stretch_rounds"]
    assert sorted(a["source"] for a in actions if a["kind"] == "income") == ["round", "win"]


def test_sale_at_the_round_change_is_priced_against_the_income():
    rows = _over_a_round([("Azir", 1, 0)], [], 32)     # 29 + 3 for the Azir
    actions, _ = derive_actions(rows, GAME)
    sell = next(a for a in actions if a["kind"] == "sell")
    assert sell["confirmed"] and sell["value"] == 3 and sell["check"] == "confirmed"


def test_gold_that_does_not_fit_the_income_stays_unchecked():
    actions, stats = derive_actions(_over_a_round([("Azir", 1, 0)], [("Azir", 1, 4)], 24), GAME)
    move = next(a for a in actions if a["kind"] == "move_bench")
    # the gold proves nothing here; that the only copy there is moved is told by the pictures alone (2026-12-29)
    assert stats["stretch_rounds"] == 1 and move["check"] == "books" and not proven(move)


def test_win_gold_is_not_the_sale_of_a_one_cost():
    # the Yorick (1 gold) is gone at the next planning phase, but the +1 mid-fight is the won fight's
    rows = _over_a_round([("Yorick", 1, 0)], [], 30)
    actions, _ = derive_actions(rows, GAME)
    sell = next(a for a in actions if a["kind"] == "sell")
    assert sell["frame"] == 80 and sell["confirmed"]
    assert next(a for a in actions if a.get("source") == "win")["gold"] == 1


def _p(frames, gold, shop=SHOP_A, **k):
    return [_row(f, gold, shop, **k) for f in frames]


def test_two_star_unit_for_free_is_one_gain():
    # knB6dE8Rbgg/game_02 10740: an orb gives three Teemos at once, 11 gold before and after
    rows = _p((10, 12), 11) + _p((14, 16), 11, bench=[("Teemo", 2, 1)])
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["name"], a["star"]) for a in actions] == [("gain", "Teemo", 2)] and actions[0]["confirmed"]


def test_two_star_shop_card_is_one_buy_at_three_times_the_price():
    # knB6dE8Rbgg/game_02 10566: a shop of 2-star cards, Kobuko for 3 gold
    left = SHOP_A[:4] + [None]
    rows = _p((10, 12), 4) + _p((14, 16), 1, left, bench=[("Kobuko", 2, 0)])
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["name"], a["star"], a["slot"], a["cost"]) for a in actions] == [("buy", "Kobuko", 2, 4, 3)]
    assert actions[0]["confirmed"]


def test_three_cards_bought_at_once_stay_three_buys():
    shop, left = ["Karma", "Karma", "Karma", "Akali", "Rakan"], [None, None, None, "Akali", "Rakan"]
    rows = _p((10, 12), 9, shop) + _p((14, 16), 6, left, bench=[("Karma", 2, 0)])
    actions, _ = derive_actions(rows, GAME)
    assert sorted(_kinds(actions)) == [("buy", "Karma")] * 3 + [("star_up", "Karma")]


def test_unit_out_of_view_for_a_while_never_left():
    # kLX5YxRApcc/game_02 12273-12291: a 2-star Rakan unread for some seconds, gold standing still
    board = [("Azir", 2, (3, 3))]
    rows = _p((10, 12), 20, board=board) + _p(range(14, 30, 2), 20) + _p((30, 32), 20, board=[("Azir", 2, (3, 4))])
    actions, stats = derive_actions(rows, GAME)
    assert _kinds(actions) == [("move_board", "Azir")] and stats["put_back"] == 1


def test_unit_missing_for_longer_was_gone():
    board = [("Azir", 2, (3, 3))]
    rows = _p((10, 12), 20, board=board) + _p(range(14, 44, 2), 20) + _p((44, 46), 20, board=[("Azir", 2, (3, 4))])
    assert derive_actions(rows, GAME)[1]["put_back"] == 0


def test_unit_sold_and_another_bought_later_stays_so():
    # the gold shows both: 8 for a 2-star Azir, then 3 for a new one from the shop
    shop, left = SHOP_B, SHOP_B[:2] + [None] + SHOP_B[3:]
    rows = (_p((10, 12), 20, shop, bench=[("Azir", 1, 0)]) + _p(range(14, 44, 2), 23, shop)
            + _p((44, 46), 20, left, bench=[("Azir", 1, 0)]))
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("sell", "Azir"), ("buy", "Azir")]


def test_stars_do_not_go_down():
    # Cu-Mg0jpCSs/game_02 13381-13497: a 3-star Rengar on a Big Furry Friend reads 2-star for a while
    def b(star):
        return dict(board=[("Rengar", star, (0, 0))])
    rows = _p(range(10, 30, 2), 20, **b(3)) + _p((30, 32, 34), 20, **b(2)) + _p(range(36, 56, 2), 20, **b(3))
    actions, _ = derive_actions(rows, GAME)
    assert actions == []


def _sold_in_fight(golds, bench, after=(), board=(), last_board=None, shop=SHOP_A):
    """A fight with the bench unread and the gold stepping through golds; bench and board before, after after it."""
    rows = [_row(10, golds[0], shop, bench=bench, board=board), _row(12, golds[0], shop, bench=bench, board=board)]
    if last_board is not None:
        rows.append(_row(14, golds[0], shop, bench=bench, board=last_board))
    rows += [_row(20 + 2 * k, g, shop, planning=False) for k, g in enumerate(golds)]
    return rows + [_row(f, golds[-1], shop, bench=after) for f in (80, 82)]


def test_two_units_sold_between_two_gold_readings_mid_fight():
    # 4U1ElMhf6m8/game_04 19101-19189: gold 40 -> 43 -> 49: an Azir, then Hecarim and Kha'Zix together
    rows = _sold_in_fight([40, 43, 49], [("Azir", 1, 0), ("Hecarim", 1, 1), ("Kha'Zix", 1, 2)])
    actions, _ = derive_actions(rows, GAME)
    assert sorted((a["kind"], a["name"], a["frame"]) for a in actions) == [
        ("sell", "Azir", 22), ("sell", "Hecarim", 24), ("sell", "Kha'Zix", 24)]
    assert all(a["check"] == "linked" and a["confirmed"] for a in actions)


def test_sale_with_two_possible_units_is_linked_but_not_sure():
    # one 3 gold rise, two 3-costs gone: which of them was sold then can't be told
    rows = _sold_in_fight([40, 43], [("Azir", 1, 0), ("Hecarim", 1, 1)])
    actions, _ = derive_actions(rows, GAME)
    sold = [a for a in actions if a["kind"] == "sell" and a["frame"] == 22]
    assert len(sold) == 1 and sold[0]["check"] == "income"


def test_board_unit_in_the_hand_as_the_fight_starts_can_be_sold():
    # Cu-Mg0jpCSs/game_02 11895: Alistar lifted off the board on the last planning frame, sold in the fight
    board = [("Azir", 1, (3, 3)), ("Karma", 1, (0, 0))]
    rows = _sold_in_fight([40, 43], (), board=board,
                          last_board=board[1:] + [("Rakan", 1, (1, 1))])    # one row only: no settled set
    rows = rows[:-2] + [_row(f, 43, SHOP_A, board=board[1:]) for f in (80, 82)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["name"], a["frame"]) for a in actions] == [("sell", "Azir", 22)]
