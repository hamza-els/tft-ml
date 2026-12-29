"""The player's actions from cleaned states (src/state/actions.py)."""

import json
import sys
from pathlib import Path

import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state import actions  # noqa: E402
from src.state.actions import _xp_gain, diff_units, proven, sell_value, steady_gold  # noqa: E402
from src.state.game_data import load_game_data  # noqa: E402


def derive_actions(*args, **kw):
    """The actions alone, without the notes on misread pictures (tested on their own)."""
    got, stats = actions.derive_actions(*args, **kw)
    return [a for a in got if a["kind"] != "misread"], stats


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


def test_bought_copy_that_merged_has_no_spot_of_its_own():
    # SZZrxLQq_gI/game_04 18693: Cinderling on the board + one on the bench, a third bought:
    # the 2-star stands on the board copy's hex, the bought copy never stood anywhere (Hamza 2026-12-04)
    shop = ["Yorick", "Karma", "Rakan", "Akali", "Cinderling"]
    bought = shop[:4] + [None]
    before = dict(bench=[("Cinderling", 1, 1)], board=[("Cinderling", 1, (3, 0))])
    after = dict(board=[("Cinderling", 2, (3, 0))])
    rows = [_row(10, 9, shop, **before), _row(11, 9, shop, **before),
            _row(12, 8, bought, **after), _row(13, 8, bought, **after)]
    actions, _ = derive_actions(rows, GAME)
    buy = next(a for a in actions if a["kind"] == "buy")
    up = next(a for a in actions if a["kind"] == "star_up")
    assert buy.get("to") is None and buy["into"] == ["h", 3, 0] and buy["confirmed"]
    assert up["to"] == ["h", 3, 0] and up["star"] == 2


def test_cards_bought_mid_fight_count_once_and_date_the_star_up():
    # knB6dE8Rbgg/game_07 37905-37949: two Gromps bought mid-fight with one on the board, the gold
    # counter a frame late; the 2-star shows at the next planning frame (Hamza 2026-12-04)
    shop = ["Gromp", "Gromp", "Karma", "Rakan", "Akali"]
    one = dict(board=[("Gromp", 1, (3, 1))])
    two = dict(board=[("Gromp", 2, (3, 1))])
    fight = dict(planning=False, **one)
    rows = [_row(10, 7, shop, **one), _row(11, 7, shop, **one),
            _row(12, 7, shop, **fight),
            _row(13, 7, [None] + shop[1:], **fight), _row(14, 3, [None, None] + shop[2:], **fight),
            _row(15, 3, [None, None] + shop[2:], **fight),
            _row(16, 3, [None, None] + shop[2:], **two), _row(17, 3, [None, None] + shop[2:], **two)]
    actions, _ = derive_actions(rows, GAME)
    buys = [a for a in actions if a["kind"] == "buy"]
    assert [(b["name"], b["slot"]) for b in buys] == [("Gromp", 0), ("Gromp", 1)]
    assert all(b["into"] == ["h", 3, 1] and b["confirmed"] for b in buys)
    ups = [a for a in actions if a["kind"] == "star_up"]
    assert len(ups) == 1 and ups[0]["frame"] == 14 and ups[0]["unit_frame"] == 16
    assert not [a for a in actions if a["kind"] == "income"]


def test_unit_sold_mid_fight_is_dated_by_its_gold():
    # knB6dE8Rbgg/game_07 37918-37949: two Rakans sold during the fight (gold +1, +1); at the next
    # planning frame the gold had not moved, so pricing them there called them vanished
    bench = dict(bench=[("Azir", 1, 0)])
    fight = dict(planning=False, **bench)
    rows = [_row(10, 5, SHOP_A, **bench), _row(11, 5, SHOP_A, **bench),
            _row(12, 5, SHOP_A, **fight), _row(13, 5, SHOP_A, **fight),
            _row(14, 8, SHOP_A, planning=False), _row(15, 8, SHOP_A, planning=False),      # sold: no longer read
            _row(16, 8, SHOP_A), _row(17, 8, SHOP_A)]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("sell", "Azir")]
    sell = actions[0]
    assert sell["confirmed"] and sell["value"] == 3 and sell["frame"] == 14 and sell["unit_frame"] == 16


def test_special_shop_card_bought():
    # ZXj0GIXDaV0/game_08 40216: a Set 18 Wisp (Petrified Dummy, 2g) in slot 5 reads as empty; bought,
    # gold 4 -> 2, then the slot refills with a champion (Caitlyn) while the other cards stay
    shop = ["Karma", "Rakan", "Akali", "Kobuko", None]
    rows = [_row(10, 4, shop), _row(11, 4, shop), _row(12, 2, shop), _row(13, 2, shop),
            _row(14, 2, shop[:4] + ["Varus"]), _row(15, 2, shop[:4] + ["Varus"])]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["cost"], a["slot"]) for a in actions] == [("buy_special", 2, 4)]
    assert actions[0]["confirmed"] and actions[0]["frame"] == 12


# --- helpers (test-coverage pass, 2026-12-05) ---------------------------------------------------

NEED = {3: 6, 4: 10, 5: 20}      # XP needed per level, as read off the XP bar


def test_xp_gain_same_level():
    # same level: XP gained is the difference of the two readings
    assert _xp_gain({"level": 4, "xp_current": 2}, {"level": 4, "xp_current": 6}, NEED) == 4


def test_xp_gain_across_levels():
    # level 4 (2/10) -> level 6 (3/..): 8 to finish level 4, all 20 of level 5, 3 into level 6
    assert _xp_gain({"level": 4, "xp_current": 2}, {"level": 6, "xp_current": 3}, NEED) == 31


def test_xp_gain_unknown_cases():
    # level 10 has no XP bar: nothing to gain
    assert _xp_gain({"level": 10, "xp_current": None}, {"level": 10, "xp_current": None}, NEED) == 0
    # the level never goes down: a lower reading is a misread
    assert _xp_gain({"level": 5, "xp_current": 1}, {"level": 4, "xp_current": 1}, NEED) is None
    # more than 3 levels between two readings is a misread too
    assert _xp_gain({"level": 3, "xp_current": 0}, {"level": 7, "xp_current": 0}, NEED) is None
    # XP unread on one side
    assert _xp_gain({"level": 4, "xp_current": None}, {"level": 4, "xp_current": 6}, NEED) is None


def test_steady_gold_distrusts_hidden_shop_and_huge_values():
    # gold read beside the hidden shop bar, or above 300 (digits from beside the number), is not trusted
    hidden = _row(12, 20, SHOP_A)
    hidden["shop_visible"] = False
    assert steady_gold([_row(10, 20, SHOP_A), _row(11, 400, SHOP_A), hidden]) == [20, None, None]


def test_sell_value_of_two_and_three_star_units():
    # a 2-star 2-cost sells for 5 (two 2-costs' worth of copies, minus 1); a 3-star 3-cost for 26
    assert sell_value(2, 2) == 5 and sell_value(3, 3) == 26
    rows = [_row(10, 5, SHOP_A, bench=[("Shen", 2, 0)]), _row(11, 5, SHOP_A, bench=[("Shen", 2, 0)]),
            _row(12, 10, SHOP_A), _row(13, 10, SHOP_A)]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("sell", "Shen")]
    assert actions[0]["confirmed"] and actions[0]["star"] == 2 and actions[0]["value"] == 5


# --- gold check outcomes -------------------------------------------------------------------------

def test_three_rerolls_between_two_readings():
    # fast rolling: three rerolls (6 gold) pass between two readings, only one new shop seen
    rows = [_row(10, 20, SHOP_A), _row(11, 20, SHOP_A), _row(12, 14, SHOP_B), _row(13, 14, SHOP_B)]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("reroll", None)] * 3
    assert all(a["confirmed"] for a in actions)
    assert sum(1 for a in actions if a.get("burst")) >= 2


def test_rerolls_capped_per_shop_change_seen():
    # 8 gold gone with one new shop seen: four rerolls is more than one shop change allows (3);
    # the one seen is recorded, unconfirmed
    rows = [_row(10, 20, SHOP_A), _row(11, 20, SHOP_A), _row(12, 12, SHOP_B), _row(13, 12, SHOP_B)]
    actions, stats = derive_actions(rows, GAME)
    assert _rolls(actions) == [(12, False, False)]
    assert stats["stretch_unexplained"] == 1


def test_gold_down_two_with_same_shop_is_no_reroll():
    # every reroll shows a new shop: 2 gold gone with the same cards is not a reroll
    rows = [_row(10, 20, SHOP_A), _row(11, 20, SHOP_A), _row(12, 18, SHOP_A), _row(13, 18, SHOP_A)]
    actions, stats = derive_actions(rows, GAME)
    assert not [a for a in actions if a["kind"] == "reroll"]
    assert stats["stretch_unexplained"] == 1


def test_free_reroll_when_shop_turns_over_without_gold():
    # a new shop and no gold spent: a free reroll (augments, items, traits)
    rows = [_row(10, 20, SHOP_A), _row(11, 20, SHOP_A), _row(12, 20, SHOP_B), _row(13, 20, SHOP_B)]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("reroll", None)]
    assert actions[0]["free"] and actions[0]["check"] == "linked"


def test_income_within_a_round():
    # gold up with nothing bought, sold or rerolled: income (round-win gold, orbs, augments)
    rows = [_row(10, 10, SHOP_A), _row(11, 10, SHOP_A), _row(12, 13, SHOP_A), _row(13, 13, SHOP_A)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a.get("gold")) for a in actions] == [("income", 3)]
    assert actions[0]["confirmed"]


def test_new_shop_with_gold_up_is_not_income():
    # gold up while the shop turned over: something of his happened (a sale unseen, a free reroll),
    # so the rise is not taken as income
    rows = [_row(10, 10, SHOP_A), _row(11, 10, SHOP_A), _row(12, 13, SHOP_B), _row(13, 13, SHOP_B)]
    actions, _ = derive_actions(rows, GAME)
    assert not [a for a in actions if a["kind"] == "income"]


# --- fixes and unit-set rules --------------------------------------------------------------------

def test_unit_that_came_free_is_a_gain():
    # Azir shows up with no card of it in the shop and no gold spent: it came free (loot, augment)
    rows = [_row(10, 10, SHOP_A), _row(11, 10, SHOP_A),
            _row(12, 10, SHOP_A, bench=[("Azir", 1, 0)]), _row(13, 10, SHOP_A, bench=[("Azir", 1, 0)])]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("gain", "Azir")]
    assert actions[0]["check"] == "confirmed"


def test_buy_seen_in_the_shop_is_never_made_free():
    # ZXj0GIXDaV0/game_03 7409: Karma's card seen bought (slot 1, gold 10 -> 9) while the bench readings
    # flicker (no settled set: no gold checkpoint there); a sale unseen brings the gold back to 10.
    # Over the stretch the gold is flat, so "Karma came free" would close it, but its card was paid for.
    bought = [SHOP_A[0], None] + SHOP_A[2:]
    rows = [_row(10, 10, SHOP_A), _row(11, 10, SHOP_A),
            _row(12, 9, bought, bench=[("Karma", 1, 0)]), _row(13, 10, bought, bench=[("Karma", 1, 1)]),
            _row(14, 10, bought, bench=[("Karma", 1, 0)]), _row(15, 10, bought, bench=[("Karma", 1, 0)])]
    actions, _ = derive_actions(rows, GAME)
    karma = [a for a in actions if a.get("name") == "Karma"]
    assert [(a["kind"], a.get("slot")) for a in karma] == [("buy", 1)]
    assert [(a["kind"], a.get("gold")) for a in actions if a["kind"] == "income"] == [("income", 1)]


def test_unit_gone_without_gold_is_vanished():
    # Azir no longer read, no gold back: not sold (misread, hidden)
    rows = [_row(10, 10, SHOP_A, bench=[("Azir", 1, 0)]), _row(11, 10, SHOP_A, bench=[("Azir", 1, 0)]),
            _row(12, 10, SHOP_A), _row(13, 10, SHOP_A)]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("vanished", "Azir")]


def test_champion_change_at_one_spot_without_gold_is_reread():
    # Lg5Nucgkfqo/game_04 18154: bench slot 0 reads Leona, then Rakan; no gold moves: a reading change
    rows = [_row(10, 10, SHOP_A, bench=[("Leona", 1, 0)]), _row(11, 10, SHOP_A, bench=[("Leona", 1, 0)]),
            _row(12, 10, SHOP_A, bench=[("Rakan", 1, 0)]), _row(13, 10, SHOP_A, bench=[("Rakan", 1, 0)])]
    actions, _ = derive_actions(rows, GAME)
    assert sorted(_kinds(actions)) == [("reread", "Leona"), ("reread", "Rakan")]
    assert not any(a["confirmed"] for a in actions)



def test_champion_change_of_another_price_without_gold_is_reread():
    # same, Leona (1g) -> Azir (3g): only "Azir free + Leona not sold" closes the gold: a reading change
    rows = [_row(10, 10, SHOP_A, bench=[("Leona", 1, 0)]), _row(11, 10, SHOP_A, bench=[("Leona", 1, 0)]),
            _row(12, 10, SHOP_A, bench=[("Azir", 1, 0)]), _row(13, 10, SHOP_A, bench=[("Azir", 1, 0)])]
    actions, _ = derive_actions(rows, GAME)
    assert sorted(_kinds(actions)) == [("reread", "Azir"), ("reread", "Leona")]
    assert not any(a["confirmed"] for a in actions)

def test_champion_change_with_gold_is_sell_and_buy():
    # slot 0 Azir -> Karma, Karma's card empties, gold 10 -> 12 (Azir +3, Karma -1): a real sale and buy
    bought = [SHOP_A[0], None] + SHOP_A[2:]
    rows = [_row(10, 10, SHOP_A, bench=[("Azir", 1, 0)]), _row(11, 10, SHOP_A, bench=[("Azir", 1, 0)]),
            _row(12, 12, bought, bench=[("Karma", 1, 0)]), _row(13, 12, bought, bench=[("Karma", 1, 0)])]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("sell", "Azir"), ("buy", "Karma")]
    assert all(a["confirmed"] for a in actions)



def test_same_price_change_with_the_card_unseen_stays_sell_and_buy():
    # vzUwGQ4GxFQ/game_03 18619 -> 18621: Soraka -> Ahri (same price), gold unchanged; the cursor hid
    # Ahri's card, then the slot was empty: an unread slot and an empty one both read None, so the
    # shop only looks unchanged. A same-price change is a reread only when the card stays in view.
    shop = ["Yorick", None, "Rakan", "Akali", "Kobuko"]
    rows = [_row(10, 10, shop, bench=[("Azir", 1, 0)]), _row(11, 10, shop, bench=[("Azir", 1, 0)]),
            _row(12, 10, shop, bench=[("Diana", 1, 0)]), _row(13, 10, shop, bench=[("Diana", 1, 0)])]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("sell", "Azir"), ("buy", "Diana")]
    assert all(a["confirmed"] for a in actions)


def test_different_price_change_with_gold_moving_stays_sell_and_buy():
    # Azir (3g) -> Karma (1g) at slot 0, gold 10 -> 12: the trade explains the gold. Even with Karma's
    # card still shown, calling it a reread would leave 2 gold unexplained in a "confirmed" stretch.
    rows = [_row(10, 10, SHOP_A, bench=[("Azir", 1, 0)]), _row(11, 10, SHOP_A, bench=[("Azir", 1, 0)]),
            _row(12, 12, SHOP_A, bench=[("Karma", 1, 0)]), _row(13, 12, SHOP_A, bench=[("Karma", 1, 0)])]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("sell", "Azir"), ("buy", "Karma")]
    assert all(a["confirmed"] for a in actions)



def test_two_units_trading_places_are_swaps():
    before = dict(board=[("Azir", 1, (3, 3)), ("Karma", 1, (3, 4))])
    after = dict(board=[("Azir", 1, (3, 4)), ("Karma", 1, (3, 3))])
    rows = [_row(10, 10, SHOP_A, **before), _row(11, 10, SHOP_A, **before),
            _row(12, 10, SHOP_A, **after), _row(13, 10, SHOP_A, **after)]
    actions, _ = derive_actions(rows, GAME)
    assert sorted(_kinds(actions)) == [("move_board", "Azir"), ("move_board", "Karma")]
    assert all(a.get("swap") for a in actions)


def test_temporary_unknown_and_trait_units_make_no_actions():
    # a temporary unit (Hireling: no slot, not bought), an unreadable unit and a trait unit (Lifebloom)
    # coming and going are not his actions
    def with_units(frame):
        r = _row(frame, 10, SHOP_A, board=[("_unknown", 1, (3, 1)), ("Lifebloom", 1, (3, 2))])
        r["board"].append({"name": "Camille", "star": 3, "hex": [3, 3], "temporary": True})
        return r
    rows = [_row(10, 10, SHOP_A), _row(11, 10, SHOP_A), with_units(12), with_units(13),
            _row(14, 10, SHOP_A), _row(15, 10, SHOP_A)]
    actions, _ = derive_actions(rows, GAME)
    assert actions == []


def test_three_two_stars_become_a_three_star():
    # two 2-star Yoricks and two 1-stars on the bench, a third 1-star bought: 9 copies = a 3-star
    before = dict(bench=[("Yorick", 2, 0), ("Yorick", 2, 1), ("Yorick", 1, 2), ("Yorick", 1, 3)])
    after = dict(bench=[("Yorick", 3, 0)])
    bought = [None] + SHOP_A[1:]
    rows = [_row(10, 10, SHOP_A, **before), _row(11, 10, SHOP_A, **before),
            _row(12, 9, bought, **after), _row(13, 9, bought, **after)]
    actions, _ = derive_actions(rows, GAME)
    kinds = _kinds(actions)
    assert ("buy", "Yorick") in kinds and ("sell", "Yorick") not in kinds
    assert [a["star"] for a in actions if a["kind"] == "star_up"] == [3]
    assert all(a["confirmed"] for a in actions if a["kind"] == "buy")


# --- round boundaries, XP level-ups, special cards -----------------------------------------------

def test_between_rounds_unit_without_shop_card_is_a_gain():
    # a unit that appears across a round change with no card bought: mostly free (augment rounds,
    # carousels, PvE orbs), so a gain
    rows = [_row(10, 10, SHOP_A), _row(11, 10, SHOP_A),
            _row(12, 15, SHOP_B, bench=[("Azir", 1, 0)], round_num=4),
            _row(13, 15, SHOP_B, bench=[("Azir", 1, 0)], round_num=4)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["name"], a.get("source")) for a in actions] == [("gain", "Azir", "between_rounds")]


def test_between_rounds_unit_with_shop_card_is_a_buy():
    # same, but the shop showed Karma's card bought (slot 1 empties, gold 10 -> 9): a buy with its slot
    bought = [SHOP_A[0], None] + SHOP_A[2:]
    rows = [_row(10, 10, SHOP_A), _row(11, 10, SHOP_A),
            _row(12, 9, bought, bench=[("Karma", 1, 0)], round_num=4),
            _row(13, 9, bought, bench=[("Karma", 1, 0)], round_num=4)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["name"], a.get("slot")) for a in actions] == [("buy", "Karma", 1)]


def test_xp_buy_that_levels_up():
    # level 4 at 8/10 + 4 XP = level 5 at 2/20: one XP buy (4 gold), the level reached kept
    rows = [_row(10, 20, SHOP_A, level=4, xp=8, need=10), _row(11, 20, SHOP_A, level=4, xp=8, need=10),
            _row(12, 16, SHOP_A, level=5, xp=2, need=20), _row(13, 16, SHOP_A, level=5, xp=2, need=20)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a.get("level")) for a in actions] == [("buy_xp", 5)]
    assert actions[0]["confirmed"]


def test_special_card_that_gives_xp():
    # Set 18's Bronze Spoon (3 gold, 4 XP): slot 5 reads empty, gold 10 -> 7 with XP +4, then the slot
    # refills with a champion. The 4 XP came with the card: no XP was bought.
    shop = ["Karma", "Rakan", "Akali", "Kobuko", None]
    refilled = shop[:4] + ["Varus"]
    rows = [_row(10, 10, shop), _row(11, 10, shop), _row(12, 7, shop, xp=4), _row(13, 7, shop, xp=4),
            _row(14, 7, refilled, xp=4), _row(15, 7, refilled, xp=4)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a.get("cost"), a.get("xp")) for a in actions] == [("buy_special", 3, 4)]
    assert actions[0]["confirmed"]


def test_dear_special_card():
    # Set 18's Booster Shot costs 6, Three Me 10 (Cu-Mg0jpCSs/game_02 14026, 11098)
    shop = ["Karma", "Rakan", "Akali", "Kobuko", None]
    rows = [_row(10, 19, shop), _row(11, 19, shop), _row(12, 9, shop), _row(13, 9, shop),
            _row(14, 9, shop[:4] + ["Varus"]), _row(15, 9, shop[:4] + ["Varus"])]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["cost"], a["confirmed"]) for a in actions] == [("buy_special", 10, True)]


# --- found looking at the unexplained gold (2026-12-22) ------------------------------------------

def test_reroll_after_most_of_the_shop_was_bought():
    # kLX5YxRApcc/game_01 10172: three cards bought, then a reroll: only one card is seen turning into
    # another (Warwick -> Caitlyn, slot 5 now a Wisp), the empty slots fill up: a new shop all the same
    left = [SHOP_A[0], None, None, None, SHOP_A[4]]
    new = SHOP_B[:4] + [None]
    rows = [_row(10, 3, left), _row(11, 3, left), _row(12, 1, new), _row(13, 1, new)]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("reroll", None)]
    assert actions[0]["confirmed"] and not actions[0].get("free")


def test_cards_hidden_for_a_moment_are_no_reroll():
    # kLX5YxRApcc/game_00 5523: something covers most of the shop, then the same cards are back
    hidden = [None, None, SHOP_A[2], None, None]
    rows = [_row(10, 10, SHOP_A), _row(11, 10, SHOP_A), _row(12, 10, hidden), _row(13, 10, SHOP_A), _row(14, 10, SHOP_A)]
    actions, _ = derive_actions(rows, GAME)
    assert not [a for a in actions if a["kind"] == "reroll"]


def test_special_card_bought_right_before_a_champion():
    # SZZrxLQq_gI/game_01 7845: a 2g Wisp from slot 5, a second later Alune (5g), and the slot refills
    # in the same reading: the gold drop right before the refill is the champion's, the Wisp's the one before
    shop = ["Karma", "Rakan", "Akali", "Alune", None]
    after = ["Karma", "Rakan", "Akali", None, "Varus"]
    rows = [_row(10, 7, shop), _row(11, 7, shop), _row(12, 5, shop), _row(13, 0, after), _row(14, 0, after)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a.get("name"), a["cost"]) for a in actions] == [("buy_special", None, 2), ("buy", "Alune", 5)]
    assert all(a["confirmed"] for a in actions)


def test_card_in_the_shop_right_before_a_reroll_was_bought_not_free():
    # QLRxiF-_y_4/game_01 8989: Murkwolf's card in the shop, the next reading is a new shop, 2 gold down,
    # Murkwolf on the bench: bought, and the reroll was free; not a free Murkwolf and a paid reroll
    shop = ["Karma", "Rakan", "Akali", "Kobuko", "Shen"]
    rows = [_row(10, 23, shop), _row(11, 23, shop), _row(12, 21, SHOP_B, bench=[("Shen", 1, 0)]),
            _row(13, 21, SHOP_B, bench=[("Shen", 1, 0)])]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("buy", "Shen"), ("reroll", None)]
    assert actions[1]["free"]


def test_two_star_turning_into_another_two_star_is_reread():
    # 4U1ElMhf6m8/game_04 20764-20767: a 2-star Kennen shown in another look read as Varus for two
    # frames: a 2-star sold and three copies of a 2-star bought at one spot in one step, no gold for it
    shop = ["Karma", "Akali", "Kobuko", "Varus", "Shen"]              # no Rakan card: he can't have been bought
    a, b = [("Leona", 2, (3, 5))], [("Rakan", 2, (3, 5))]
    rows = [_row(10, 9, shop, board=a), _row(11, 9, shop, board=a),
            _row(12, 9, shop, board=b), _row(13, 9, shop, board=b)]
    actions, _ = derive_actions(rows, GAME)
    assert {a["kind"] for a in actions} == {"reread"}
    assert sorted(a["name"] for a in actions) == ["Leona", "Rakan"]
    assert not any(a["confirmed"] for a in actions)


def test_two_star_made_from_standing_copies_is_no_reread():
    # a unit sold off the spot where another's third copy lands: a real sale, buy and star-up
    shop = ["Karma", "Rakan", "Akali", "Kobuko", "Varus"]
    a = [("Leona", 2, (3, 5)), ("Rakan", 1, (2, 1)), ("Rakan", 1, (2, 2))]
    rows = [_row(10, 9, shop, board=a), _row(11, 9, shop, board=a),
            _row(12, 11, ["Karma", None] + shop[2:], board=[("Rakan", 2, (3, 5))]),
            _row(13, 11, ["Karma", None] + shop[2:], board=[("Rakan", 2, (3, 5))])]
    actions, _ = derive_actions(rows, GAME)
    assert sorted(k for k, _ in _kinds(actions)) == ["buy", "sell", "star_up"]


def test_units_appearing_without_their_card_in_the_shop_were_not_bought():
    # 4U1ElMhf6m8/game_04 20260-20263: Zyra bought (4 gold gone) while seven units came back into view
    # (not one of their cards in the shop): eight buys paid for with 32 gold of invented income
    shop = ["Karma", "Rakan", "Akali", "Kobuko", "Varus"]
    seen = [("Karma", 1, 0), ("Azir", 1, 1), ("Diana", 1, 2), ("Shen", 1, 3), ("Leona", 1, 4)]
    rows = [_row(10, 10, shop), _row(11, 10, shop), _row(12, 9, [None] + shop[1:], bench=seen),
            _row(13, 9, [None] + shop[1:], bench=seen)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["name"], a["slot"]) for a in actions if a["kind"] == "buy"] == [("Karma", 0)]
    assert sorted(a["name"] for a in actions if a["kind"] == "gain") == ["Azir", "Diana", "Leona", "Shen"]
    assert not [a for a in actions if a["kind"] == "income"]


# --- the reroll button's free count (2026-12-22): row["free_rerolls"] = free rolls left, 0 = a paid roll, None = unread

SHOP_C = ["Vi", "Sett", "Zyra", "Taric", "Ashe"]
SHOP_D = ["Lillia", "Sivir", "Draven", "Ornn", "Teemo"]


def _free(row, count):
    return {**row, "free_rerolls": count}


def _rolls(actions):
    return [(a["frame"], bool(a.get("free")), a["confirmed"]) for a in actions if a["kind"] == "reroll"]


def test_free_count_falling_confirms_a_free_reroll():
    # a free roll and 2 gold spent elsewhere look like a paid roll by gold alone: the button decides
    rows = [_free(_row(10, 20, SHOP_A), 3), _free(_row(11, 20, SHOP_A), 3),
            _free(_row(12, 20, SHOP_B), 2), _free(_row(13, 20, SHOP_B), 2)]
    actions, _ = derive_actions(rows, GAME)
    assert _rolls(actions) == [(12, True, True)]
    assert all(a["check"] == "confirmed" for a in actions if a["kind"] == "reroll")


def test_two_free_rerolls_between_two_frames_are_both_counted():
    rows = [_free(_row(10, 20, SHOP_A), 5), _free(_row(11, 20, SHOP_A), 5),
            _free(_row(12, 20, SHOP_B), 3), _free(_row(13, 20, SHOP_B), 3)]
    actions, _ = derive_actions(rows, GAME)
    assert _rolls(actions) == [(12, True, True), (12, True, True)]


def test_last_free_reroll_then_a_paid_one_in_one_stretch():
    rows = [_free(_row(10, 20, SHOP_A), 1), _free(_row(11, 20, SHOP_A), 1),
            _free(_row(12, None, SHOP_B), 0), _free(_row(13, 18, SHOP_C), 0), _free(_row(14, 18, SHOP_C), 0)]
    actions, _ = derive_actions(rows, GAME)
    assert _rolls(actions) == [(12, True, True), (13, False, True)]


def test_buy_and_free_reroll_together_do_not_turn_into_a_paid_one():
    # Yorick (1g) bought and a free roll: gold 20 -> 19
    rows = [_free(_row(10, 20, SHOP_A), 2), _free(_row(11, 20, SHOP_A), 2),
            _free(_row(12, 19, SHOP_B, bench=[("Yorick", 1, 0)]), 1),
            _free(_row(13, 19, SHOP_B, bench=[("Yorick", 1, 0)]), 1)]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("buy", "Yorick"), ("reroll", None)]
    assert _rolls(actions) == [(12, True, True)] and actions[0]["confirmed"]


def test_no_paid_reroll_while_free_ones_are_left():
    # gold 20 -> 18 while the count stays at 2 or more: 2 gold went somewhere else, no paid roll
    rows = [_free(_row(10, 20, SHOP_A), 3), _free(_row(11, 20, SHOP_A), 3),
            _free(_row(12, 18, SHOP_B), 2), _free(_row(13, 18, SHOP_B), 2)]
    actions, _ = derive_actions(rows, GAME)
    assert _rolls(actions) == [(12, True, True)]          # free: the new shop and the count say so


def test_one_frame_misread_of_the_free_count_is_ignored():
    rows = [_free(_row(10, 20, SHOP_A), 7), _free(_row(11, 20, SHOP_A), 7), _free(_row(12, 20, SHOP_A), 1),
            _free(_row(13, 20, SHOP_A), 7), _free(_row(14, 20, SHOP_A), 7)]
    actions, _ = derive_actions(rows, GAME)
    assert _rolls(actions) == []


def test_free_rolls_handed_out_are_no_rerolls():
    rows = [_free(_row(10, 20, SHOP_A), 0), _free(_row(11, 20, SHOP_A), 0),
            _free(_row(12, 20, SHOP_A), 4), _free(_row(13, 20, SHOP_A), 4)]
    actions, _ = derive_actions(rows, GAME)
    assert _rolls(actions) == []


def test_button_unread_keeps_the_gold_rule():
    rows = [_row(10, 20, SHOP_A), _row(11, 20, SHOP_A), _row(12, 18, SHOP_B), _row(13, 18, SHOP_B)]
    actions, _ = derive_actions(rows, GAME)
    assert _rolls(actions) == [(12, False, True)]


# --- a unit hidden for a moment (a card's tooltip over the bench, 2026-12-22)

def _hidden(back, shop_after=None, gold_after=34, gap=3):
    """Azir and Karma on the bench, Azir hidden for `gap` rows, then the bench `back`."""
    both, one = [("Azir", 1, 3), ("Karma", 1, 8)], [("Karma", 1, 8)]
    shop = ["Diana", "Rakan", "Akali", "Azir", "Shen"]
    rows = [_row(10, 34, shop, bench=both), _row(11, 34, shop, bench=both)]
    rows += [_row(12 + k, 34, shop, bench=one) for k in range(gap)]
    n = 12 + gap
    return rows + [_row(n + k, gold_after, shop_after or shop, bench=back) for k in range(2)]


def test_unit_hidden_for_a_moment_was_not_sold_and_bought_back():
    # ZXj0GIXDaV0/game_09 at 4 fps: Alistar and Ezreal under a shop card's tooltip for a second
    actions, _ = derive_actions(_hidden([("Azir", 1, 3), ("Karma", 1, 8)]), GAME)
    assert actions == []


def test_unit_gone_and_bought_again_from_the_shop_is_sold_and_bought():
    bench = [("Azir", 1, 3), ("Karma", 1, 8)]
    actions, _ = derive_actions(_hidden(bench, ["Diana", "Rakan", "Akali", None, "Shen"], gold_after=34), GAME)
    assert sorted(k for k, _ in _kinds(actions)) == ["buy", "sell"]


def test_unit_gone_for_long_while_no_gold_moved_never_left():
    # out of view for longer than HIDDEN_S, but the gold stood still all the time: not sold (2026-12-23)
    actions, stats = derive_actions(_hidden([("Azir", 1, 3), ("Karma", 1, 8)], gap=12), GAME)
    assert actions == [] and stats["put_back"]


def test_rerolls_while_the_button_is_covered_are_free_when_free_ones_are_left_after():
    # ev6dfSvJuJ8/game_04 23436-23476: 13 free rolls, a pop-up over the button, then 3: none was paid
    rows = [_free(_row(10, 20, SHOP_A), 4), _free(_row(11, 20, SHOP_A), 4),
            _row(12, 18, SHOP_B), _row(13, 18, SHOP_B),                          # 2 gold went, not on a reroll
            _row(14, 18, SHOP_C), _row(15, 18, SHOP_C), _free(_row(16, 18, SHOP_C), 2), _free(_row(17, 18, SHOP_C), 2)]
    actions, _ = derive_actions(rows, GAME)
    assert [(f, free) for f, free, _ in _rolls(actions)] == [(12, True), (14, True)]


def test_covered_button_that_shows_none_left_after_may_have_been_paid():
    rows = [_free(_row(10, 20, SHOP_A), 1), _free(_row(11, 20, SHOP_A), 1),
            _row(12, 20, SHOP_B), _row(13, 20, SHOP_B), _row(14, 18, SHOP_C), _row(15, 18, SHOP_C),
            _free(_row(16, 18, SHOP_C), 0), _free(_row(17, 18, SHOP_C), 0)]
    actions, _ = derive_actions(rows, GAME)
    assert [(f, free) for f, free, _ in _rolls(actions)] == [(12, True), (14, False)]


def test_new_shop_in_a_stretch_whose_gold_does_not_close_is_still_a_reroll():
    # kLX5YxRApcc/game_02 13677: 5 gold gone and a new shop: a reroll, though the gold is not explained
    rows = [_row(10, 20, SHOP_A), _row(11, 20, SHOP_A), _row(12, 13, SHOP_B), _row(13, 13, SHOP_B)]
    actions, _ = derive_actions(rows, GAME)
    assert _rolls(actions) == [(12, False, False)]


def test_shop_replaced_by_a_special_card_is_no_reroll():
    # ZXj0GIXDaV0/game_09 43796: the free count stays at 12 while the shop changes and gold falls: a Wisp's shop
    rows = [_free(_row(10, 20, SHOP_A), 12), _free(_row(11, 20, SHOP_A), 12),
            _free(_row(12, 18, SHOP_B), 12), _free(_row(13, 18, SHOP_B), 12)]
    actions, _ = derive_actions(rows, GAME)
    assert _rolls(actions) == []


def test_free_count_read_a_moment_after_the_new_shop_is_one_reroll():
    # 4U1ElMhf6m8/game_04 19431-19435: the last free roll, the button covered on the frame of the new shop
    rows = [_free(_row(10, 20, SHOP_A), 1), _free(_row(11, 20, SHOP_A), 1), _row(12, 20, SHOP_B),
            _free(_row(13, 20, SHOP_B), 0), _free(_row(14, 20, SHOP_B), 0)]
    actions, _ = derive_actions(rows, GAME)
    assert [(f, free) for f, free, _ in _rolls(actions)] == [(12, True)]


def _fight_row(frame, gold, bench, board=(), **k):
    """A fight frame whose bench was read by slot."""
    return dict(_row(frame, gold, SHOP_A, bench=bench, board=board, planning=False, **k), bench_read=True)


def test_bench_units_sold_mid_fight_are_priced_where_they_left():
    # two sales at once: no single gold rise equals either's value, only the fight's bench tells
    three, one = [("Azir", 1, 0), ("Karma", 1, 1), ("Rakan", 1, 2)], [("Karma", 1, 1)]
    rows = [_row(10, 5, SHOP_A, bench=three), _row(12, 5, SHOP_A, bench=three),
            _fight_row(20, 5, three), _fight_row(22, 5, three), _fight_row(24, 9, one), _fight_row(26, 9, one),
            _row(60, 19, SHOP_A, bench=one, round_num=5), _row(62, 19, SHOP_A, bench=one, round_num=5)]
    actions, _ = derive_actions(rows, GAME)
    assert sorted(_kinds(actions)) == [("sell", "Azir"), ("sell", "Rakan")]
    assert all(a["confirmed"] and (a["state_frame"], a["frame"]) == (22, 24) for a in actions)


def test_board_is_carried_through_a_fight_read_on_the_bench_only():
    board = [("Rakan", 1, (3, 3))]
    rows = [_row(10, 5, SHOP_A, bench=[("Karma", 1, 1)], board=board), _row(12, 5, SHOP_A, bench=[("Karma", 1, 1)], board=board),
            _fight_row(20, 5, [("Karma", 1, 1)]), _fight_row(22, 5, [("Karma", 1, 1)]),
            _row(30, 5, SHOP_A, bench=[("Karma", 1, 1)], board=board), _row(32, 5, SHOP_A, bench=[("Karma", 1, 1)], board=board)]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == []


def test_star_up_over_a_fight_is_no_sale():
    # two copies merge into the third mid-fight; without a bar the star is not seen until planning
    three, one = [("Karma", 1, 0), ("Karma", 1, 1)], [("Karma", 1, 0)]
    shop2 = [SHOP_A[0], None] + SHOP_A[2:]
    rows = [_row(10, 5, SHOP_A, bench=three), _row(12, 5, SHOP_A, bench=three),
            _fight_row(20, 5, three), _fight_row(22, 5, three),
            dict(_fight_row(24, 4, one), shop_slots=shop2), dict(_fight_row(26, 4, one), shop_slots=shop2),
            _row(30, 4, shop2, bench=[("Karma", 2, 0)]), _row(32, 4, shop2, bench=[("Karma", 2, 0)])]
    actions, _ = derive_actions(rows, GAME)
    assert sorted(k for k, _ in _kinds(actions)) == ["buy", "star_up"]


def test_gold_mid_fight_is_not_the_sale_of_a_unit_on_the_board():
    # a fighting unit can't be sold: of two Azirs gone after the fight, the 3 gold that came in during it
    # is the bench one's (kLX5YxRApcc/game_02 14301: Lux on the bench sold, not the one on the board)
    board = [("Azir", 1, (3, 3))]
    rows = [_row(10, 5, SHOP_A, board=board), _row(12, 5, SHOP_A, board=board),
            _row(20, 5, SHOP_A, planning=False), _row(22, 5, SHOP_A, planning=False),
            _row(24, 8, SHOP_A, planning=False), _row(26, 8, SHOP_A, planning=False),
            _row(60, 8, SHOP_A), _row(62, 8, SHOP_A)]
    actions, _ = derive_actions(rows, GAME)
    assert not [a for a in actions if a["kind"] == "sell" and a["frame"] == 24]
    rows = [dict(r, bench=[{"name": "Azir", "star": 1, "slot": 0}] if r["frame"] < 20 else [], board=[]) for r in rows]
    actions, _ = derive_actions(rows, GAME)
    assert [a["frame"] for a in actions if a["kind"] == "sell"] == [24]


def test_special_card_bought_with_a_champion_costs_the_rest_of_the_gold():
    # 4U1ElMhf6m8/game_04 18653: gold 50 -> 43 for Aphelios (4) and a Wisp (3), whose slot refills a moment later
    a = ["Azir", "Karma", "Diana", "Rakan", None]
    b = [None, "Karma", "Diana", "Rakan", None]
    c = [None, "Karma", "Diana", "Rakan", "Shen"]
    unit = [("Azir", 1, 0)]
    rows = [_row(10, 50, a), _row(11, 50, a), _row(12, 45, b, unit), _row(13, 45, b, unit),
            _row(14, 45, c, unit), _row(15, 45, c, unit)]
    actions, _ = derive_actions(rows, GAME)
    assert [(x["kind"], x.get("name"), x["cost"], x["confirmed"], x["check"]) for x in actions] == [
        ("buy", "Azir", 3, True, "confirmed"), ("buy_special", None, 2, True, "confirmed")]


def test_only_the_last_shop_slot_holds_special_cards():
    # another slot that fills by itself was covered (the cursor), whatever the gold did
    a = [None, "Karma", "Diana", "Rakan", "Shen"]
    b = ["Azir", "Karma", "Diana", "Rakan", "Shen"]
    rows = [_row(10, 9, a), _row(11, 9, a), _row(12, 7, a), _row(13, 7, a), _row(14, 7, b), _row(15, 7, b)]
    actions, _ = derive_actions(rows, GAME)
    assert not [x for x in actions if x["kind"] == "buy_special"]


def test_a_new_shop_is_not_a_refilled_special_slot():
    # eUOJYk4MKaY/game_00 2848: every card bought (the last for 3), then a reroll: all slots fill, not just one
    a = ["Azir", None, None, None, None]
    b = [None] * 5
    c = [None, "Varus", "Leona", "Rakan", "Shen"]
    unit = [("Azir", 1, 0)]
    rows = [_row(10, 9, a), _row(11, 9, a), _row(12, 6, b, unit), _row(13, 6, c, unit), _row(14, 6, c, unit)]
    actions, _ = derive_actions(rows, GAME)
    assert not [x for x in actions if x["kind"] == "buy_special"]


def test_unit_showing_up_after_its_card_left_is_one_buy():
    # Cu-Mg0jpCSs/game_02 11417: a 2-star Alistar card (6 gold) leaves the shop, the gold falls and the unit
    # shows a moment later: one buy of a 2-star, not a 1-star bought and a 2-star bought
    gone = SHOP_B[:2] + [None] + SHOP_B[3:]             # Azir, 3 gold a copy
    two = [("Azir", 2, 3)]
    rows = [_row(10, 20, SHOP_B), _row(11, 20, SHOP_B), _row(12, 20, gone), _row(13, 20, gone),
            _row(14, 11, gone, two), _row(15, 11, gone, two)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["name"], a.get("star"), a["slot"], a["cost"], a["to"]) for a in actions] == [
        ("buy", "Azir", 2, 2, 9, ["s", 3])]
    assert actions[0]["check"] == "confirmed" and actions[0]["frame"] == 12


def test_unit_whose_card_stays_in_the_shop_was_free():
    # 4U1ElMhf6m8/game_04 19043: a Soraka appears on the bench, her card still in the shop, while a unit
    # sold brings gold: not bought with gold from nowhere
    rows = [_row(10, 20, SHOP_B, [("Diana", 1, 1)]), _row(11, 20, SHOP_B, [("Diana", 1, 1)]),
            _row(12, 23, SHOP_B, [("Azir", 1, 1)]), _row(13, 23, SHOP_B, [("Azir", 1, 1)])]
    actions, _ = derive_actions(rows, GAME)
    got = {(a["kind"], a.get("name")): a for a in actions}
    assert set(got) == {("sell", "Diana"), ("gain", "Azir")}
    assert all(a["check"] == "confirmed" for a in actions)


def test_unit_whose_card_the_cursor_covered_was_bought():
    # the slot reads empty before and after: covered by the cursor, then bought
    cover = SHOP_B[:2] + [None] + SHOP_B[3:]
    unit = [("Azir", 1, 1)]
    rows = [_row(9, 20, SHOP_B), _row(10, 20, SHOP_B), _row(11, 20, cover), _row(12, 17, cover, unit), _row(13, 17, cover, unit)]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("buy", "Azir")] and actions[0]["confirmed"]


# --- units seen on the bench during a fight only (slot readings) ---------------------------------

def test_loot_unit_sold_in_the_same_fight():
    # Cu-Mg0jpCSs/game_02 11914-11923: an orb gives a unit mid-fight, sold two readings later: on neither
    # planning phase, but the bench shows it come and go as its price comes in
    keep = [("Karma", 1, 1)]
    rows = [_row(10, 5, SHOP_A, bench=keep), _row(12, 5, SHOP_A, bench=keep),
            _fight_row(20, 5, keep), _fight_row(22, 5, keep + [("Azir", 1, 4)]), _fight_row(24, 5, keep + [("Azir", 1, 4)]),
            _fight_row(26, 8, keep), _fight_row(28, 8, keep),
            _row(40, 8, SHOP_A, bench=keep), _row(42, 8, SHOP_A, bench=keep)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a.get("name"), a["frame"], a["check"]) for a in actions] == [
        ("gain", "Azir", 22, "confirmed"), ("sell", "Azir", 26, "confirmed")]


def test_unit_read_on_one_fight_frame_only_is_a_misread():
    keep = [("Karma", 1, 1)]
    rows = [_row(10, 5, SHOP_A, bench=keep), _row(12, 5, SHOP_A, bench=keep),
            _fight_row(20, 5, keep), _fight_row(22, 5, keep + [("Azir", 1, 4)]), _fight_row(24, 5, keep),
            _row(40, 5, SHOP_A, bench=keep), _row(42, 5, SHOP_A, bench=keep)]
    actions, _ = derive_actions(rows, GAME)
    assert actions == []


def test_board_unit_benched_right_before_the_fight_keeps_its_star():
    # Cu-Mg0jpCSs/game_02 11896: a 2-star Sejuani leaves the board in the last second of planning, is read on
    # the bench without a bar (no star) and sold there for a 2-star's price
    board = [("Azir", 2, (3, 3))]
    rows = [_row(10, 5, SHOP_A, board=board), _row(12, 5, SHOP_A, board=board),
            _fight_row(14, 5, [("Azir", None, 4)]), _fight_row(16, 5, [("Azir", None, 4)]),
            _fight_row(18, 13, []), _fight_row(20, 13, []),
            _row(40, 13, SHOP_A), _row(42, 13, SHOP_A)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["name"], a["star"], a["frame"], a["confirmed"]) for a in actions] == [
        ("to_bench", "Azir", 2, 14, True), ("sell", "Azir", 2, 18, True)]
    assert actions[1]["value"] == 8


def test_unit_bought_in_a_fight_and_not_there_after_it_was_sold():
    # eUOJYk4MKaY/game_00 2036-2094: Azir bought mid-fight (3 gold), never seen on the bench, 3 gold back later
    left = SHOP_B[:2] + [None] + SHOP_B[3:]
    rows = [_row(10, 9, SHOP_B), _row(12, 9, SHOP_B),
            _row(20, 9, SHOP_B, planning=False), _row(22, 6, left, planning=False), _row(24, 6, left, planning=False),
            _row(30, 9, left, planning=False), _row(32, 9, left, planning=False),
            _row(60, 9, left), _row(62, 9, left)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a.get("name"), a["frame"], a["check"]) for a in actions] == [
        ("buy", "Azir", 22, "confirmed"), ("sell", "Azir", 30, "linked")]


def test_copy_bought_in_a_fight_does_not_take_the_board_units_star():
    # eUOJYk4MKaY/game_00 1956: a Rakan bought mid-fight, a 2-star Rakan on the board: the new one is a 1-star
    board = [("Azir", 2, (3, 3))]
    left = SHOP_B[:2] + [None] + SHOP_B[3:]
    fight = lambda f, g, shop, bench: dict(_fight_row(f, g, bench), shop_slots=shop)
    rows = [_row(10, 9, SHOP_B, board=board), _row(12, 9, SHOP_B, board=board),
            fight(20, 9, SHOP_B, []), fight(22, 9, SHOP_B, []),
            fight(24, 6, left, [("Azir", None, 0)]), fight(26, 6, left, [("Azir", None, 0)]),
            _row(40, 6, left, board=board, bench=[("Azir", 1, 0)]), _row(42, 6, left, board=board, bench=[("Azir", 1, 0)])]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["name"], a.get("star", 1), a["cost"], a["frame"]) for a in actions] == [("buy", "Azir", 1, 3, 24)]


def test_special_card_whose_slot_is_never_seen_refilled():
    # Cu-Mg0jpCSs/game_02 14026: Booster Shot bought for 6 gold; the next readable shop is already another one
    shop = ["Karma", "Rakan", "Akali", "Kobuko", None]
    rows = [_row(10, 20, shop), _row(11, 20, shop), _row(12, 14, shop), _row(13, 14, shop),
            _row(20, 14, SHOP_B), _row(21, 12, SHOP_B), _row(22, 12, SHOP_B)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a.get("cost"), a["frame"], a["confirmed"]) for a in actions] == [
        ("buy_special", 6, 12, True), ("reroll", None, 20, True)]


def test_gold_falling_before_the_new_shop_shows_is_a_reroll_not_a_special_card():
    shop = ["Karma", "Rakan", "Akali", "Kobuko", None]
    rows = [_row(10, 20, shop), _row(11, 20, shop), _row(12, 18, shop), _row(13, 18, SHOP_B), _row(14, 18, SHOP_B)]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("reroll", None)] and actions[0]["confirmed"]


def test_special_card_read_as_a_champion():
    # "Tremors" (3 gold) is read as Teemo (2 gold): the last slot's card goes for another price than the
    # champion's, and no such unit comes (kLX5YxRApcc/game_02 14553)
    a = ["Karma", "Rakan", "Akali", "Kobuko", "Azir"]
    b = a[:4] + ["Varus"]
    rows = [_row(10, 20, a), _row(11, 20, a), _row(12, 18, a[:4] + [None]), _row(13, 18, b), _row(14, 18, b)]
    actions, _ = derive_actions(rows, GAME)
    assert [(x["kind"], x.get("name"), x["cost"], x["slot"]) for x in actions] == [("buy_special", None, 2, 4)]
    assert actions[0]["confirmed"]


def test_gold_lost_while_a_champions_empty_slot_stays_empty_is_no_special_card():
    # the last slot held a champion, bought before: nothing special was in it
    a = ["Karma", "Rakan", "Akali", "Kobuko", "Azir"]
    b = a[:4] + [None]
    unit = [("Azir", 1, 0)]
    rows = [_row(10, 20, a), _row(11, 20, a), _row(12, 17, b, unit), _row(13, 17, b, unit),
            _row(30, 14, b, unit), _row(31, 14, b, unit)]
    actions, _ = derive_actions(rows, GAME)
    assert not [x for x in actions if x["kind"] == "buy_special"]


def test_no_special_card_is_made_up_to_balance_a_sale():
    # Cu-Mg0jpCSs/game_02 10307: a unit gone while the gold stands still, the Wisp still in the last slot
    shop = ["Karma", "Rakan", "Akali", "Kobuko", None]
    rows = [_row(10, 5, shop, [("Azir", 1, 0)]), _row(11, 5, shop, [("Azir", 1, 0)]), _row(12, 5, shop), _row(13, 5, shop),
            _row(14, 5, shop)]
    actions, _ = derive_actions(rows, GAME)
    assert not [x for x in actions if x["kind"] == "buy_special"]


def test_no_special_card_when_another_card_left_too():
    # eUOJYk4MKaY/game_00 4290: two cards bought and a sale at once: gold down 1 is not a 1-gold special card
    a = ["Karma", "Rakan", "Akali", "Kobuko", "Azir"]
    b = ["Karma", "Rakan", "Akali", None, None]
    rows = [_row(10, 17, a), _row(11, 17, a), _row(12, 16, b), _row(13, 16, b), _row(14, 16, b)]
    actions, _ = derive_actions(rows, GAME)
    assert not [x for x in actions if x["kind"] == "buy_special"]


def test_reroll_of_a_shop_bought_empty():
    # eUOJYk4MKaY/game_00 2850: four cards bought one by one, the fifth just before the reroll: the new shop
    # only fills empty slots, but with other cards than those slots held
    a = ["Azir", "Karma", "Diana", "Varus", "Leona"]
    left = [None, None, None, None, "Leona"]
    new = ["Shen", "Rakan", "Yorick", "Akali", None]
    four = [("Azir", 1, 0), ("Karma", 1, 1), ("Diana", 1, 2), ("Varus", 1, 3)]
    rows = [_row(10, 30, a), _row(11, 30, a), _row(12, 22, left, four), _row(13, 22, left, four),
            _row(14, 19, new, four + [("Leona", 1, 4)]), _row(15, 19, new, four + [("Leona", 1, 4)])]
    actions, _ = derive_actions(rows, GAME)
    got = _kinds(actions)
    assert got.count(("reroll", None)) == 1 and ("buy", "Leona") in got
    assert all(x["confirmed"] and x["check"] == "confirmed" for x in actions)


def test_shop_uncovered_again_is_no_reroll():
    a = ["Azir", "Karma", "Diana", "Varus", "Leona"]
    covered = [None, None, None, None, "Leona"]
    rows = [_row(10, 30, a), _row(11, 30, a), _row(12, 30, covered), _row(13, 30, covered), _row(14, 28, a), _row(15, 28, a)]
    actions, _ = derive_actions(rows, GAME)
    assert not [x for x in actions if x["kind"] == "reroll"]


def test_card_gone_as_its_unit_arrives_is_a_buy_even_when_gold_stands_still():
    # 4U1ElMhf6m8/game_04 17330: the win's gold came on the frame before, so gold read 10, 10
    shop1 = [None] + SHOP_A[1:]
    rows = [_row(10, 10, SHOP_A), _row(11, 10, SHOP_A)] + [
        _row(f, 10, shop1, bench=[("Yorick", 1, 0)]) for f in (12, 13, 14, 15)]
    actions, _ = derive_actions(rows, GAME)
    buys = [a for a in actions if a["kind"] in ("buy", "gain")]
    assert [(a["kind"], a["name"], a.get("slot")) for a in buys] == [("buy", "Yorick", 0)]


def test_card_covered_for_a_moment_as_a_unit_arrives_is_no_buy():
    covered = [None] + SHOP_A[1:]
    rows = [_row(10, 10, SHOP_A), _row(11, 10, SHOP_A), _row(12, 10, covered, bench=[("Yorick", 1, 0)])] + [
        _row(f, 10, SHOP_A, bench=[("Yorick", 1, 0)]) for f in (13, 14, 15)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["name"]) for a in actions if a["kind"] in ("buy", "gain")] == [("gain", "Yorick")]


def test_unit_unreadable_at_its_own_spot_never_left():
    # kLX5YxRApcc/game_02 15498-15514: Draven behind an effect as planning starts, read as _unknown at the same
    # hex, then back in view as a reroll brings a Draven card
    at, unread, second = [("Draven", 1, (3, 6))], [("_unknown", 1, (3, 6))], [("Draven", 1, 0)]
    new = ["Yorick", "Draven", "Rakan", "Akali", "Kobuko"]
    rows = [_row(10, 10, SHOP_A, board=at, bench=second), _row(11, 10, SHOP_A, board=at, bench=second),
            _row(40, 10, SHOP_A, planning=False), _row(60, 16, SHOP_B, planning=False, round_num=4),
            _row(61, 16, SHOP_B, board=unread, bench=second, round_num=4),
            _row(62, 16, SHOP_B, board=unread, bench=second, round_num=4)] + [
        _row(f, 14, new, board=at, bench=second, round_num=4) for f in (63, 64, 65)]
    actions, _ = derive_actions(rows, GAME)
    assert [a["kind"] for a in actions if a["kind"] != "income"] == ["reroll"]
    assert all(a["confirmed"] for a in actions)


@pytest.mark.parametrize("end", [30, 60])
def test_bench_reading_tells_which_of_two_equal_units_was_sold_when(end):
    # 4U1ElMhf6m8/game_04 19118-19121, 18849-18851: units of one price gone over a fight, a card bought with
    # the second one's gold so the counter stands still: the bench shows which left at which moment
    price, card = 1, "Akali"
    left = [None if c == card else c for c in SHOP_A]
    rows = [_row(10, 10, SHOP_A, bench=[("Varus", 1, 0), ("Leona", 1, 1)]),
            _row(11, 10, SHOP_A, bench=[("Varus", 1, 0), ("Leona", 1, 1)]),
            _fight_row(20, 10, [("Varus", 1, 0), ("Leona", 1, 1)]), _fight_row(21, 10, [("Varus", 1, 0), ("Leona", 1, 1)]),
            _fight_row(22, 10 + price, [("Varus", 1, 0)]),
            dict(_fight_row(23, 10 + price, [(card, 1, 4)]), shop_slots=left),        # he moves it about
            dict(_fight_row(24, 10 + price, [(card, 1, 5)]), shop_slots=left),
            _row(end, 10 + price, left, bench=[(card, 1, 6)]), _row(end + 1, 10 + price, left, bench=[(card, 1, 6)])]
    actions, _ = derive_actions(rows, GAME)
    assert sorted((a["kind"], a["name"], a["frame"]) for a in actions) == [
        ("buy", card, 23), ("sell", "Leona", 22), ("sell", "Varus", 23)]
    assert all(proven(a) for a in actions)


def _held(frame, gold, price, bench=(), **k):
    """A frame with the sell panel up: a unit in the hand, its price printed."""
    return dict(_row(frame, gold, [None] * 5, bench=bench, **k), sell_price=price)


def test_loot_unit_sold_at_once_is_a_sale_by_the_sell_panels_price():
    # eUOJYk4MKaY/game_00 4413: Rammus from an orb, read once, dragged ("Sell for 3g"), gold 28 -> 31
    keep = [("Varus", 1, 0)]
    rows = [_fight_row(10, 28, keep), _fight_row(11, 28, keep),
            dict(_held(13, 28, 3, keep + [("Azir", None, 5)], planning=False), bench_read=True),
            _fight_row(14, 31, keep), _fight_row(15, 31, keep), _fight_row(16, 31, keep)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a.get("name"), a.get("value")) for a in actions] == [("gain", "Azir", None), ("sell", "Azir", 3)]
    assert proven(actions[1]) and actions[1]["frame"] == 14


def test_sale_of_a_unit_never_read_is_logged_without_a_name():
    keep = [("Varus", 1, 0)]
    rows = [_fight_row(10, 28, keep), _fight_row(11, 28, keep), _held(13, 28, 4, keep, planning=False),
            _fight_row(14, 32, keep), _fight_row(15, 32, keep), _fight_row(16, 32, keep)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a.get("name"), a.get("value")) for a in actions] == [("sell", None, 4)]
    assert not proven(actions[0])                        # which unit is not known


def _hand(row, name, slot, **k):
    return dict(row, in_hand={"slot": slot, "name": name, "p": 0.95, **k})


def test_sale_of_a_unit_no_cleaned_row_shows_is_named_by_the_slot_it_was_taken_from():
    # Set 19: loot sold within a second of landing, its slot framed as the panel opened (src/state/in_hand.py)
    keep = [("Varus", 1, 0)]
    rows = [_fight_row(10, 28, keep), _fight_row(11, 28, keep),
            _hand(_held(13, 28, 3, keep, planning=False), "Azir", 5),
            _fight_row(14, 31, keep), _fight_row(15, 31, keep), _fight_row(16, 31, keep)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a.get("name"), a.get("star"), a.get("value"), a.get("from")) for a in actions] == [
        ("gain", "Azir", 1, None, None), ("sell", "Azir", 1, 3, ["s", 5])]
    assert proven(actions[1])


def test_the_unit_in_the_hand_must_be_worth_the_printed_price():
    # a 3-cost can't sell for 4: the slot was misread, or something else is in the hand
    keep = [("Varus", 1, 0)]
    rows = [_fight_row(10, 28, keep), _fight_row(11, 28, keep),
            _hand(_held(13, 28, 4, keep, planning=False), "Azir", 5),
            _fight_row(14, 32, keep), _fight_row(15, 32, keep), _fight_row(16, 32, keep)]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a.get("name"), a.get("value")) for a in actions] == [("sell", None, 4)]


def test_the_hand_tells_which_of_two_units_of_one_price_was_sold():
    # the case of test_panel_sale_that_could_be_either_of_two_units, with the slot seen
    two = [("Azir", 1, 0), ("Diana", 1, 1), ("Varus", 1, 2)]
    rows = [_row(10, 5, SHOP_A, bench=two), _row(11, 5, SHOP_A, bench=two)] + [
        dict(r, home_board=False, bench=[]) for r in (
            _row(20, 5, SHOP_A, planning=False), _hand(_held(22, 5, 3, planning=False), "Diana", 1),
            _row(23, 8, SHOP_A, planning=False), _row(24, 8, SHOP_A, planning=False))] + [
        _row(60, 8, SHOP_A, bench=two[2:]), _row(61, 8, SHOP_A, bench=two[2:])]
    actions, _ = derive_actions(rows, GAME)
    assert [(a.get("name"), a["value"], proven(a)) for a in actions if a["frame"] == 23] == [("Diana", 3, True)]
    assert "Diana" not in [a["name"] for a in actions if a["frame"] == 60]


def test_unit_dragged_and_put_down_is_no_sale():
    keep = [("Varus", 1, 0)]
    rows = [_fight_row(10, 28, keep), _fight_row(11, 28, keep), _held(13, 28, 1, keep, planning=False),
            _fight_row(14, 28, keep), _fight_row(15, 28, keep), _fight_row(16, 28, keep)]
    assert derive_actions(rows, GAME)[0] == []


def test_panel_price_beats_the_usual_one():
    # 4U1ElMhf6m8/game_04 19785: a 1-star Draven sells for 10, not 5
    two = [("Azir", 1, 0), ("Varus", 1, 1)]
    rows = [_row(10, 5, SHOP_A, bench=two), _row(11, 5, SHOP_A, bench=two), _held(12, 5, 6, two),
            _row(13, 11, SHOP_A, bench=two[1:]), _row(14, 11, SHOP_A, bench=two[1:])]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["name"], a["value"], a["check"]) for a in actions] == [("sell", "Azir", 6, "confirmed")]


def test_another_units_panel_price_does_not_double_a_sale():
    # eUOJYk4MKaY/game_00 2487-2491: Rakan (1g) and Murkwolf (2g) sold in one go, only "Sell for 2g" seen
    two = [("Varus", 1, 0), ("Shen", 1, 1), ("Karma", 1, 2)]
    rows = [_row(10, 5, SHOP_A, bench=two), _row(11, 5, SHOP_A, bench=two), _held(12, 5, 2, two),
            _row(13, 8, SHOP_A, bench=two[2:]), _row(14, 8, SHOP_A, bench=two[2:])]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["name"], a["value"], proven(a)) for a in actions] == [("Shen", 2, True), ("Varus", 1, True)]


def test_stale_bench_in_a_fight_does_not_hold_back_a_sale():
    # eUOJYk4MKaY/game_00 3626-3631: the camera on another arena, the bench not read and still showing both
    two = [("Shen", 1, 0), ("Varus", 1, 1)]
    stale = [dict(_row(f, g, SHOP_A, bench=two, planning=False), home_board=False) for f, g in ((20, 5), (21, 5))]
    after = [dict(_row(f, 7, SHOP_A, bench=two, planning=False), home_board=False) for f in (23, 24, 25)]
    rows = [_row(10, 5, SHOP_A, bench=two), _row(11, 5, SHOP_A, bench=two)] + stale + [
        dict(_held(22, 5, 2, two, planning=False), home_board=False)] + after + [
        _row(60, 7, SHOP_A, bench=two[1:]), _row(61, 7, SHOP_A, bench=two[1:])]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["name"], a["frame"], proven(a)) for a in actions] == [("sell", "Shen", 23, True)]


def test_panel_sale_takes_the_unit_that_just_left_among_equals():
    # 4U1ElMhf6m8/game_04 19742-19748: Hecarim from an orb, glimpsed and sold for 3, while another 3-cost
    # is also missing at the next planning phase
    keep, azir = [("Varus", 1, 0)], [("Varus", 1, 0), ("Azir", 1, 1)]
    rows = [_row(10, 28, SHOP_A, bench=azir), _row(11, 28, SHOP_A, bench=azir),
            _row(12, 28, SHOP_A, bench=azir, planning=False), _row(13, 28, SHOP_A, bench=azir, planning=False),
            dict(_held(14, 28, 3, azir + [("Diana", None, 5)], planning=False), bench_read=True),
            _row(15, 31, SHOP_A, bench=azir, planning=False), _row(16, 31, SHOP_A, bench=azir, planning=False),
            _row(60, 31, SHOP_A, bench=keep), _row(61, 31, SHOP_A, bench=keep)]
    actions, _ = derive_actions(rows, GAME)
    assert ("sell", "Diana", 15) in [(a["kind"], a.get("name"), a["frame"]) for a in actions]


def test_equal_units_all_sold_over_a_fight_are_named_whichever_went_first():
    # ev6dfSvJuJ8/game_04 24334-24344, 4U1ElMhf6m8/game_03 15867-15906: as many sales at that price as units of
    # that price gone: the panel says a unit was sold, not which, but every one of them was
    two = [("Azir", 1, 0), ("Diana", 1, 1), ("Varus", 1, 2)]
    away = dict(planning=False)
    rows = [_row(10, 5, SHOP_A, bench=two), _row(11, 5, SHOP_A, bench=two)] + [
        dict(r, home_board=False, bench=[]) for r in (
            _row(20, 5, SHOP_A, **away), _held(22, 5, 3, **away), _row(23, 8, SHOP_A, **away), _row(24, 8, SHOP_A, **away),
            _row(30, 11, SHOP_A, **away), _row(31, 11, SHOP_A, **away))] + [
        _row(60, 11, SHOP_A, bench=two[2:]), _row(61, 11, SHOP_A, bench=two[2:])]
    actions, _ = derive_actions(rows, GAME)
    assert sorted((a["kind"], a["name"], a.get("value"), proven(a)) for a in actions) == [
        ("sell", "Azir", 3, True), ("sell", "Diana", 3, True)]
    assert sorted(a["frame"] for a in actions) == [23, 30]


def test_panel_sale_that_could_be_either_of_two_units_stays_nameless():
    two = [("Azir", 1, 0), ("Diana", 1, 1), ("Varus", 1, 2)]
    rows = [_row(10, 5, SHOP_A, bench=two), _row(11, 5, SHOP_A, bench=two)] + [
        dict(r, home_board=False, bench=[]) for r in (
            _row(20, 5, SHOP_A, planning=False), _held(22, 5, 3, planning=False),
            _row(23, 8, SHOP_A, planning=False), _row(24, 8, SHOP_A, planning=False))] + [
        _row(60, 8, SHOP_A, bench=two[2:]), _row(61, 8, SHOP_A, bench=two[2:])]
    actions, _ = derive_actions(rows, GAME)
    assert [(a.get("name"), a["value"]) for a in actions if a["frame"] == 23] == [(None, 3)]
    assert not any(proven(a) for a in actions)
    assert {a["name"] for a in actions if a["frame"] == 60} == {"Azir", "Diana"}


# --- the shop slots' kinds and printed prices (2026-12-23) ---------------------------------------

def _seen(row, kinds, prices=(None,) * 5):
    row["shop_kinds"] = [{"c": "champion", "w": "special", "e": "empty", ".": None}[x] for x in kinds]
    row["shop_prices"] = list(prices)
    return row


def test_wisp_bought_costs_what_its_card_says():
    # the card's price goes first, the gold falls a moment later, then the slot refills; 1 gold came in at
    # the same moment (as in 4U1ElMhf6m8/game_03 15608), so by the gold alone the card cost 2
    shop, after, p = SHOP_A[:4] + [None], SHOP_A[:4] + ["Varus"], (1, 1, 1, 1, 3)
    rows = [_seen(_row(10, 9, shop), "ccccw", p), _seen(_row(11, 9, shop), "ccccw", p),
            _seen(_row(12, 9, shop), "ccccw"), _seen(_row(13, 7, shop), "ccccw"),
            _seen(_row(14, 7, after), "ccccc"), _seen(_row(15, 7, after), "ccccc")]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["cost"], a["slot"]) for a in actions if a["kind"] == "buy_special"] == [(3, 4)]
    assert sum(a["gold"] for a in actions if a["kind"] == "income") == 1


def test_wisp_bought_whose_slot_stays_empty():
    shop, p = SHOP_A[:4] + [None], (1, 1, 1, 1, 4)
    rows = [_seen(_row(10, 9, shop), "ccccw", p), _seen(_row(11, 9, shop), "ccccw", p),
            _seen(_row(12, 5, shop), "cccce"), _seen(_row(13, 5, shop), "cccce")]
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["cost"], a["frame"], a["check"]) for a in actions] == [("buy_special", 4, 12, "confirmed")]


def test_covered_wisp_and_a_new_shop_are_no_wisp_bought():
    shop, p = SHOP_A[:4] + [None], (1, 1, 1, 1, 2)
    rows = [_seen(_row(10, 9, shop), "ccccw", p), _seen(_row(11, 9, shop), "ccccw", p),
            _seen(_row(12, 9, shop), "cccc."), _seen(_row(13, 9, shop), "ccccw", p),
            _seen(_row(14, 7, SHOP_B), "ccccc"), _seen(_row(15, 7, SHOP_B), "ccccc")]
    actions, _ = derive_actions(rows, GAME)
    assert [a["kind"] for a in actions] == ["reroll"]


def test_wisp_that_leaves_when_the_fight_starts_was_not_bought():
    # knB6dE8Rbgg/game_02 11720: unsold, a Wisp fades as the fight begins and a champion takes the slot
    shop, after, p = SHOP_A[:4] + [None], SHOP_A[:4] + ["Varus"], (1, 1, 1, 1, 3)
    rows = [_seen(_row(10, 9, shop), "ccccw", p), _seen(_row(11, 9, shop), "ccccw", p),
            _seen(_row(12, 9, shop, planning=False), "ccccw"), _seen(_row(13, 9, after, planning=False), "ccccc"),
            _seen(_row(14, 9, after, planning=False), "ccccc")]
    assert derive_actions(rows, GAME)[0] == []
    # bought in the fight: the gold falls
    for r in rows[3:]:
        r["gold"] = 6
    assert [(a["kind"], a["cost"]) for a in derive_actions(rows, GAME)[0]] == [("buy_special", 3)]


def test_sale_among_unsettled_frames_is_dated_by_the_one_gold_change_it_explains():
    # the board is rearranged for some frames (no two readings alike) while Azir is sold and 5 gold go
    # unexplained: the sale is the one change that closes with it (4U1ElMhf6m8/game_04 17765-17778: Yunara)
    spots = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]
    team = lambda k: [("Karma", 1, spots[k])]
    azir = [("Azir", 1, 0)]
    rows = [_row(10, 20, SHOP_A, azir, team(0)), _row(11, 20, SHOP_A, azir, team(0)),
            _row(12, 20, SHOP_A, azir, team(1)), _row(13, 23, SHOP_A, (), team(2)), _row(14, 23, SHOP_A, (), team(3)),
            _row(15, 18, SHOP_A, (), team(4)),
            _row(16, 18, SHOP_A, (), team(0)), _row(17, 18, SHOP_A, (), team(0))]
    sell = next(a for a in derive_actions(rows, GAME)[0] if a["kind"] == "sell")
    assert (sell["name"], sell["state_frame"], sell["frame"], proven(sell)) == ("Azir", 12, 13, True)


def test_purchase_and_reroll_read_off_the_shop_are_proven_where_the_gold_does_not_close():
    # 1 gold of the 13 lost is unexplained: the slot read empty still proves the purchase, and the reroll
    # button at 0 free rolls the paid reroll
    gone, unit = SHOP_A[:1] + [None] + SHOP_A[2:], [("Karma", 1, 0)]
    rows = [_seen(_row(10, 20, SHOP_A), "ccccc"), _seen(_row(11, 20, SHOP_A), "ccccc"),
            _seen(_row(12, 14, gone, unit), "ceccc"), _seen(_row(13, 14, gone, unit), "ceccc"),
            _seen(_row(22, 14, gone, unit), "ceccc"), _seen(_row(23, 14, gone, unit), "ceccc"),
            _seen(_row(24, 9, SHOP_B, unit), "ccccc"), _seen(_row(25, 9, SHOP_B, unit), "ccccc")]
    for r in rows:
        r["free_rerolls"] = 0
    got = {a["kind"]: a for a in derive_actions(rows, GAME)[0]}
    assert (got["buy"]["name"], got["buy"]["cost"], got["buy"]["check"], proven(got["buy"])) == ("Karma", 1, "linked", True)
    assert (got["reroll"]["frame"], got["reroll"].get("free"), got["reroll"]["check"], proven(got["reroll"])) == (24, None, "linked", True)


@pytest.mark.parametrize("offered, hidden, sure", [(False, False, True), (True, False, False), (False, True, False)])
def test_unit_whose_card_was_never_in_the_shop_came_free(offered, hidden, sure):
    # over a round change the gold proves nothing; the shop, read all along, never offered Azir: a carousel
    # or an orb. Not known when his card was in a shop that a reroll replaced, or the shop was out of view
    shop = SHOP_B if offered else SHOP_A
    third = ["Karma", "Shen", "Diana", "Varus", "Rakan"]
    rows = [_seen(_row(10, 5, shop), "ccccc"), _seen(_row(11, 5, shop), "ccccc"),
            _seen(_row(16, 5, shop, planning=False), "ccccc"), _seen(_row(22, 5, third, planning=False), "ccccc")]
    if hidden:
        rows += [dict(_row(40, None, [None] * 5, planning=False), shop_visible=False)]
    rows += [_seen(_row(60 if hidden else 28, 17, SHOP_A, [("Azir", 1, 0)], round_num=5), "ccccc"),
             _seen(_row(61 if hidden else 29, 17, SHOP_A, [("Azir", 1, 0)], round_num=5), "ccccc")]
    got = [a for a in derive_actions(rows, GAME)[0] if a.get("name") == "Azir"]
    assert [(a["kind"], proven(a)) for a in got] == [("gain", sure)]


def test_sale_whose_gold_shows_a_reading_before_the_unit_is_gone():
    # ev6dfSvJuJ8/game_04 24259-24261: two orb units sold for 6, the bench still showing them on that reading;
    # one more gold comes with the reading they are gone on
    keep, orb = [("Varus", 1, 0)], [("Varus", 1, 0), ("Azir", 1, 2), ("Diana", 1, 3)]
    rows = [_row(10, 32, SHOP_A, bench=orb), _row(11, 32, SHOP_A, bench=orb),
            _fight_row(20, 32, orb), _fight_row(21, 32, orb), _fight_row(22, 38, orb), _fight_row(23, 39, keep),
            _fight_row(24, 39, keep), _fight_row(25, 39, keep), _row(60, 39, SHOP_A, bench=keep), _row(61, 39, SHOP_A, bench=keep)]
    got = derive_actions(rows, GAME)[0]
    assert sorted((a["name"], a["value"], a["frame"]) for a in got if a["kind"] == "sell") == [("Azir", 3, 22), ("Diana", 3, 22)]
    assert all(proven(a) for a in got if a["kind"] == "sell")


def test_reroll_is_proven_by_the_gold_around_its_own_new_shop():
    # the button is covered: gold standing still over a new shop is a free reroll, 2 gold less a paid one,
    # whatever 3 gold from nowhere do elsewhere in the same stretch
    shop_c = ["Vi", "Lux", "Sett", "Ahri", "Taric"]
    free = [_row(10, 20, SHOP_A), _row(11, 20, SHOP_A), _row(12, 20, SHOP_B), _row(13, 20, SHOP_B)]
    assert [(a["kind"], a.get("free"), proven(a)) for a in derive_actions(free, GAME)[0]] == [("reroll", True, True)]
    # the gold falls a moment after the shop turned: not known yet on the frame itself
    late = [_row(10, 20, SHOP_A), _row(11, 20, SHOP_A), _row(12, 20, SHOP_B), _row(13, 18, SHOP_B), _row(14, 18, SHOP_B)]
    assert [(a["kind"], a.get("free"), proven(a)) for a in derive_actions(late, GAME)[0]] == [("reroll", None, True)]


def test_xp_bought_while_gold_came_in_is_proven_by_the_xp():
    # 4 XP on one reading and gold down by 3: XP bought (4 gold) and 1 gold from the fight
    rows = [_row(10, 20, SHOP_A, planning=False), _row(11, 20, SHOP_A, planning=False),
            _row(12, 17, SHOP_A, xp=4, planning=False), _row(13, 17, SHOP_A, xp=4, planning=False)]
    got = [a for a in derive_actions(rows, GAME)[0] if a["kind"] == "buy_xp"]
    assert [(a["frame"], proven(a)) for a in got] == [(12, True)]
    # XP that came with no gold spent (Slow Study) is not bought
    rows = [dict(r, gold=20) for r in rows]
    assert not [a for a in derive_actions(rows, GAME)[0] if a["kind"] == "buy_xp" and proven(a)]


# --- shops the game turns over by itself (2026-12-23) ---------------------------------------------

def _shop_no(k):
    names = ["Yorick", "Karma", "Rakan", "Akali", "Kobuko", "Varus", "Leona", "Azir", "Diana", "Shen", "Lux", "Vi", "Elise"]
    return [names[(5 * k + q) % len(names)] for q in range(5)]


def _shops_every(step, golds, button=None):
    """A new shop every `step` frames, two frames kept of each."""
    return [dict(_row(100 + step * k + d, g, _shop_no(k), planning=False), free_rerolls=button)
            for k, g in enumerate(golds) for d in (0, 1)]


@pytest.mark.parametrize("button", [None, 0])
def test_shop_that_rerolls_itself_every_two_seconds_is_not_his_doing(button):
    # the Wisp Animate Shop: "for 18 seconds, your shop rerolls for free every 2 seconds"
    # (eUOJYk4MKaY/game_00 4285-4313, QLRxiF-_y_4/game_02 14292-14320)
    actions, _ = derive_actions(_shops_every(4, [16] * 7, button), GAME)
    assert not [a for a in actions if a["kind"] == "reroll"]


def test_cards_bought_as_the_shop_rerolls_itself():
    # QLRxiF-_y_4/game_02 14288: the first of the nine shops, two cards bought on the same half second
    actions, _ = derive_actions(_shops_every(4, [16, 13, 13, 10, 10, 10, 10]), GAME)
    assert not [a for a in actions if a["kind"] == "reroll"]


def test_reroll_he_pays_for_while_the_shop_rerolls_itself_is_his():
    rows = _shops_every(4, [16] * 7)
    extra = [_row(118, 14, SHOP_B, planning=False), _row(119, 14, SHOP_B, planning=False)]
    rows = [dict(r, gold=14) if r["frame"] >= 118 else r for r in rows if r["frame"] not in (118, 119)]
    actions, _ = derive_actions(sorted(rows + extra, key=lambda r: r["frame"]), GAME)
    assert [(a["frame"], a.get("free")) for a in actions if a["kind"] == "reroll"] == [(118, None)]


def test_rolls_he_pays_for_at_a_steady_pace_are_his():
    actions, _ = derive_actions(_shops_every(4, [30, 28, 26, 24, 22, 20, 18]), GAME)
    assert [a["kind"] for a in actions] == ["reroll"] * 6


def test_free_rolls_at_a_steady_pace_are_his_when_the_button_counts_them():
    rows = _shops_every(4, [16] * 7)
    for r in rows:
        r["free_rerolls"] = 8 - (r["frame"] - 100) // 4
    actions, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a.get("free")) for a in actions] == [("reroll", True)] * 6


def test_new_shop_with_nothing_paid_and_no_free_roll_left_is_no_reroll():
    # a Wisp that swaps the shop ("All Fives", "Flash Fire"): the button asks for gold before and after,
    # and none went (Lg5Nucgkfqo/game_09 61709)
    rows = [dict(_row(f, 28, s, planning=False), free_rerolls=0) for f, s in (
        (10, SHOP_A), (11, SHOP_A), (12, SHOP_B), (13, SHOP_B), (14, SHOP_B))]
    actions, _ = derive_actions(rows, GAME)
    assert actions == []


@pytest.mark.parametrize("price, star, spot", [(1, 1, "into"), (3, 2, "to"), (None, 2, "to"), (31, 2, "to")])
def test_cards_price_tells_a_two_star_card_from_a_copy_that_completed_one(price, star, spot):
    # Lg5Nucgkfqo/game_03 15769: an Azir card for 3 gold finished a 2-star whose copies were never read; it was
    # logged as a 2-star card for 9. Some cards are 2-star ones, at three times the cost
    gone, p = SHOP_A[:1] + [None] + SHOP_A[2:], (1, price, 1, 1, 1)
    left = 20 - (3 if star == 2 else 1)
    unit = [("Karma", 2, 0)]
    rows = [_seen(_row(10, 20, SHOP_A), "ccccc", p), _seen(_row(11, 20, SHOP_A), "ccccc", p),
            _seen(_row(12, left, gone, unit), "ceccc"), _seen(_row(13, left, gone, unit), "ceccc")]
    got = [a for a in derive_actions(rows, GAME)[0] if a["kind"] != "star_up"]
    assert [(a["kind"], a["cost"], a.get("star", 1), a.get(spot)) for a in got] == [("buy", 20 - left, star, ["s", 0])]


@pytest.mark.parametrize("hidden, sure", [(20, False), (1, True)])
def test_new_shop_after_a_long_hidden_one_is_not_proven_a_paid_reroll_by_the_button(hidden, sure):
    # QLRxiF-_y_4/game_05 25344-25423: an item choice hid the shop for 40 s; no gold went. The button at 0 on
    # both sides says a roll would have cost gold, not that he rolled
    rows = [_seen(_row(10, 5, SHOP_A), "ccccc"), _seen(_row(11, 5, SHOP_A), "ccccc"),
            _seen(_row(12 + hidden, 6, SHOP_B), "ccccc"), _seen(_row(13 + hidden, 6, SHOP_B), "ccccc")]
    for r in rows:
        r["free_rerolls"] = 0
    # 3 gold came in as well: the gold alone closes nothing
    assert any(a["kind"] == "reroll" and proven(a) for a in derive_actions(rows, GAME)[0]) == sure


@pytest.mark.parametrize("golds, panel, sure", [
    ((62, 63, 65), 2, True),          # +1 is loot, then the 2 gold the sell panel showed
    ((62, 63, 65), None, True),       # no panel read: Shen is gone from the bench as the 2 gold come in
    ((62, 64, 65), None, False),      # 2 gold came in while he still stood there
])
def test_sale_is_proven_where_its_own_gold_comes_in(golds, panel, sure):
    # Cu-Mg0jpCSs/game_02 11914-11919: three loot units appear right after, so the stretch as a whole has loot
    # gold in it and proves nothing; the gold at the very reading Shen leaves does
    shen, loot = [("Shen", 1, 4)], [("Warwick", 1, 4), ("Kayle", 1, 5), ("Elise", 1, 6)]
    a, b, c = golds
    rows = [_row(10, a, SHOP_A), _row(12, a, SHOP_A), _fight_row(20, a, ()), _fight_row(21, a, ()),
            _fight_row(22, a, shen), _fight_row(23, a, shen), _fight_row(24, b, shen),
            _fight_row(25, c, ()), _fight_row(27, c, loot), _fight_row(28, c, loot), _fight_row(30, c, loot),
            _row(60, c + 9, SHOP_A, loot, round_num=5), _row(62, c + 9, SHOP_A, loot, round_num=5)]
    rows[6].update(sell_price=panel, shop_slots=[None] * 5)           # he is dragged: the sell panel lies over the shop
    sell = next(e for e in derive_actions(rows, GAME)[0] if e["kind"] == "sell")
    assert (sell["name"], proven(sell)) == ("Shen", sure)
    assert not sure or (sell["state_frame"], sell["frame"]) == (24, 25)


@pytest.mark.parametrize("round_num, offered, sure", [(4, False, True), (4, True, False), (3, False, False)])
def test_unit_that_came_while_the_carousel_hid_the_shop_came_free(round_num, offered, sure):
    # 4U1ElMhf6m8/game_04 20254: x-4 is the carousel. The shop is closed all round, so nothing can be bought
    # there: a unit that arrives is the one he picked (or an orb's)
    shop, unit = (SHOP_B if offered else SHOP_A), [("Azir", 1, 0)]
    hide = lambda r: dict(r, shop_visible=False, shop_slots=[None] * 5)
    rows = [_seen(_row(10, 5, shop), "ccccc"), _seen(_row(11, 5, shop), "ccccc"),
            _seen(_fight_row(16, 5, ()), "ccccc") | {"shop_slots": list(shop)}]
    rows += [hide(_fight_row(f, 5, unit if f >= 60 else (), round_num=round_num)) for f in (18, 30, 50, 60, 70)]
    rows += [_seen(_row(f, 17, SHOP_A, unit, round_num=5), "ccccc") for f in (74, 75)]
    got = [a for a in derive_actions(rows, GAME)[0] if a.get("name") == "Azir"]
    assert [(a["kind"], proven(a)) for a in got] == [("gain", sure)]


@pytest.mark.parametrize("star, offered, sure", [(1, False, True), (1, True, False), (2, True, True)])
def test_move_is_proven_when_no_other_copy_can_have_come(star, offered, sure):
    # the gold of the stretch doesn't close (a unit gone over rounds, income unknown): it says nothing about a
    # move. Azir seen at one spot, then at another, is the same Azir unless he was sold and another one bought:
    # no 2-star comes from the shop for a 1-star's price, and a card never offered can't be bought
    shop = SHOP_B if offered else SHOP_A
    third = ["Karma", "Shen", "Diana", "Varus", "Rakan"]
    a, b = [("Azir", star, (0, 0))], [("Azir", star, (3, 6))]
    rows = [_seen(_row(10, 9, shop, [("Shen", 1, 3)], a), "ccccc"), _seen(_row(11, 9, shop, [("Shen", 1, 3)], a), "ccccc"),
            _seen(_row(16, 9, shop, planning=False), "ccccc"), _seen(_row(22, 9, third, planning=False), "ccccc"),
            _seen(_row(28, 60, third, (), b, round_num=7), "ccccc"), _seen(_row(29, 60, third, (), b, round_num=7), "ccccc")]
    got = next(e for e in derive_actions(rows, GAME)[0] if e["kind"] == "move_board")
    assert (got["name"], proven(got)) == ("Azir", sure)


def test_unit_carried_for_seconds_before_its_sale_is_the_one_sold():
    # 4U1ElMhf6m8/game_00 3419-3426: Alune is picked up, held over the sell panel for 3 s, then 5 gold come in.
    # It was logged as Alune gone without gold and, beside it, a sale without a name
    # (2 gold for something else came in as she was picked up)
    who, price = "Alune", sell_value(GAME.cost("Alune"), 1)
    board = [(who, 1, (3, 5)), ("Shen", 2, (0, 0))]
    rows = [_row(10, 20, SHOP_A, board=board), _row(11, 20, SHOP_A, board=board),
            *[_row(f, 22, SHOP_A, board=board[1:]) for f in (12, 13)],
            _held(14, 22, price, board=board[1:]), _held(17, 22, price, board=board[1:]),
            *[_row(f, 22 + price, SHOP_A, board=board[1:]) for f in (18, 19, 20)]]
    sells = [a for a in derive_actions(rows, GAME)[0] if a["kind"] in ("sell", "vanished")]
    assert [(a["kind"], a.get("name"), a.get("value"), proven(a)) for a in sells] == [("sell", who, price, True)]


def test_copies_hidden_right_before_they_merge_are_part_of_the_star_up():
    # QLRxiF-_y_4/game_02 13843-13845: a tooltip hides his bench copies for a frame, then the last card is
    # bought and all merge: it was read as copies vanishing and as many "bought" with invented gold
    shop, gone = ["Yorick", "Karma", "Rakan", "Akali", "Kobuko"], ["Yorick", None, "Rakan", "Akali", "Kobuko"]
    full, hid = [("Karma", 1, 0), ("Karma", 1, 1), ("Shen", 1, 5)], [("Shen", 1, 5)]
    rows = [_row(10, 9, shop, full), _row(11, 9, shop, full), _row(12, 9, shop, hid), _row(13, 9, shop, hid),
            _row(14, 8, gone, hid + [("Karma", 2, 0)]), _row(15, 8, gone, hid + [("Karma", 2, 0)])]
    got = [a for a in derive_actions(rows, GAME)[0]]
    assert sorted((a["kind"], a["name"], a["confirmed"]) for a in got) == [("buy", "Karma", True), ("star_up", "Karma", True)]
    assert sorted(next(a for a in got if a["kind"] == "star_up")["from"]) == [["s", 0], ["s", 1]]


def test_a_copy_sold_during_the_fight_is_no_part_of_a_star_up_right_after_it():
    # knB6dE8Rbgg/game_02 10641-10740: Teemo sold mid-fight, a 2-star one given right after the fight; the sale is
    # dated by the first planning frame without it, but it was last seen long before
    shop = ["Yorick", "Karma", "Rakan", "Akali", "Kobuko"]
    rows = [_row(10, 9, shop, [("Teemo", 1, 5)]), _row(11, 9, shop, [("Teemo", 1, 5)]),
            _row(100, 10, shop), _row(101, 10, shop),
            _row(103, 10, shop, [("Teemo", 2, 1)]), _row(104, 10, shop, [("Teemo", 2, 1)])]
    got = [a["kind"] for a in derive_actions(rows, GAME)[0]]
    assert "sell" in got and "star_up" not in got


def test_a_shop_seen_only_long_after_a_unit_came_does_not_say_its_card_stayed():
    # CARD_LOOK was defined twice (4 rows, then 120 frames for the printed prices): the shop was taken as the
    # same one however long it had been out of view after the unit showed up
    from src.state.actions import card_stayed
    assert card_stayed([SHOP_A, SHOP_A, None, None, SHOP_A], "Karma", 0, 2)
    assert not card_stayed([SHOP_A, SHOP_A] + [None] * 10 + [SHOP_A], "Karma", 0, 2)


# the trait panel as a witness (Hamza, 2026-12-23: a change of the traits has one possible cause)

def _with_panel(rows, late=0):
    """Each row's trait panel as the game would show its board; late: rows by which it follows."""
    from src.state.trait_fit import fitter
    g19 = load_game_data("TFTSet19")
    counts = [fitter(g19).counts(r["board"]) for r in rows]
    for i, r in enumerate(rows):
        r["traits_raw"] = {"traits": counts[max(0, i - late)], "more": 0, "unread": 0}
    return g19, rows


SHOP_19 = ["Olaf", "Braum", "Galio", "Swain", "Annie"]
STANDS = [("Nasus", 1, (0, 3)), ("Vi", 1, (0, 4))]


@pytest.mark.parametrize("late", [0, 1])
def test_traits_agree_with_a_unit_put_on_the_board(late):
    off, on = dict(bench=[("Bard", 1, 0)], board=STANDS), dict(board=[*STANDS, ("Bard", 1, (3, 3))])
    game, rows = _with_panel([_row(10 + k, 10, SHOP_19, **(off if k < 3 else on)) for k in range(7)], late)
    actions, _ = derive_actions(rows, game)
    assert [(a["kind"], a["name"], a["traits"]) for a in actions] == [("to_board", "Bard", "agree")]


def test_traits_that_never_moved_speak_against_a_buy():
    game, rows = _with_panel([_row(10 + k, 10, SHOP_19, board=STANDS + ([("Bard", 1, (3, 3))] if k > 2 else [])) for k in range(12)])
    for r in rows:
        r["traits_raw"] = rows[0]["traits_raw"]
    actions, _ = derive_actions(rows, game)
    assert [(a["kind"], a["traits"]) for a in actions if a.get("name") == "Bard"] == [("gain", "against"), ("to_board", "against")]


def test_a_sale_the_gold_leaves_open_is_proven_by_the_traits():
    # Vi leaves the board as loot gold comes in: 10 -> 17 is no price of hers
    rows = [_row(10 + k, 10 if k < 3 else 17, SHOP_19, board=STANDS if k < 3 else STANDS[:1]) for k in range(7)]
    plain, _ = derive_actions(rows, load_game_data("TFTSet19"))
    game, rows = _with_panel(rows)
    actions, _ = derive_actions(rows, game)
    sale = next(a for a in actions if a.get("name") == "Vi")
    assert sale["kind"] == "sell" and sale["traits"] == "agree" and proven(sale)
    assert not proven(next(a for a in plain if a.get("name") == "Vi"))


def test_a_unit_that_only_got_its_name_wasnt_bought():
    # K'Sante stood there all along, covered by the Little Legend (K9afoFFDdHk/game_02 13173.5)
    rows = [_row(10 + k, 10, SHOP_19, board=STANDS + [("_unknown" if k < 3 else "K'Sante", 2, (0, 2))]) for k in range(7)]
    actions, _ = derive_actions(rows, load_game_data("TFTSet19"))
    assert _kinds(actions) == [("reread", "K'Sante")]


def test_the_panel_may_be_ahead_of_the_cleaned_board():
    # Seraphine for Zeri: the panel showed Zeri's traits a frame before the cleaned board did (LTMieHzCBSw/game_02 17202)
    off, on = dict(bench=[("Bard", 1, 0)], board=STANDS), dict(board=[*STANDS, ("Bard", 1, (3, 3))])
    game, rows = _with_panel([_row(10 + k, 10, SHOP_19, **(off if k < 3 else on)) for k in range(7)])
    rows[2]["traits_raw"] = rows[3]["traits_raw"]
    assert [a["traits"] for a in derive_actions(rows, game)[0]] == ["agree"]


def test_an_item_put_on_is_an_action_too():
    rows = [_row(k, 10, SHOP_A, board=[("Yorick", 1, (0, 0))]) for k in range(10, 17)]
    for r in rows:
        on = r["frame"] >= 13
        r["bench_items"] = [] if on else ["Recurve Bow"]
        r["board"][0]["items"] = ["Recurve Bow"] if on else []
    actions, stats = derive_actions(rows, load_game_data())
    assert [(a["kind"], a["item"], a["name"], a["state_frame"], a["frame"]) for a in actions] == [
        ("equip", "Recurve Bow", "Yorick", 12, 13)]
    assert proven(actions[0]) and stats["equip"] == stats["equip_confirmed"] == 1


def _twice(**second):
    """One Ekko in the shop: his gold falls a row before his card goes, and the card is booked again with income made up for it."""
    rows = [{"frame": 1, "shop_slots": ["Garen", "Ekko"]}, {"frame": 1.5, "shop_slots": ["Garen", "Ekko"]}, {"frame": 2, "shop_slots": ["Garen", None]}]
    first = {"kind": "buy", "name": "Ekko", "to": ["s", 3], "state_frame": 1, "frame": 1.5, "cost": 3, "confirmed": True, "stretch": 7}
    again = {"kind": "buy", "name": "Ekko", "slot": 1, "state_frame": 1.5, "frame": 2, "unit_unseen": True, "cost": 3, "confirmed": True, "stretch": 8, **second}
    return rows, [first, again, {"kind": "income", "gold": 3, "state_frame": 1.5, "frame": 2, "confirmed": True, "stretch": 8}]


def test_a_purchase_seen_twice_counts_once():
    rows, acts = _twice()
    got = actions.once(acts, rows)
    assert [(a["kind"], a["frame"]) for a in got] == [("buy", 1.5)] and got[0]["slot"] == 1


def test_a_second_purchase_stays():
    rows, acts = _twice()
    for r in rows[:2]:
        r["shop_slots"] = ["Ekko", "Ekko"]                                      # there were two of him, and both went
    rows[2]["shop_slots"] = [None, None]
    assert len(actions.once(acts, rows)) == 3
    rows, acts = _twice()
    assert len(actions.once(acts[:2], rows)) == 2                               # the gold fell a second time: nothing was made up
    rows, acts = _twice(unit_unseen=False)
    assert len(actions.once(acts, rows)) == 3                                   # a second unit was seen
    rows, acts = _twice()
    acts[2]["source"] = "win"
    assert len(actions.once(acts, rows)) == 3
    rows, acts = _twice()
    acts.insert(1, {"kind": "reroll", "state_frame": 1.5, "frame": 1.5, "confirmed": True, "stretch": 8})
    assert len(actions.once(acts, rows)) == 4                                   # another shop


def test_a_purchase_seen_twice_had_its_card():
    # 11q1c-qgT18/game_00 3805: Yuumi's gold and her place on the bench a row before her card left: "no card" of the first look goes too
    rows, acts = _twice()
    acts[0]["no_card"] = True
    got = actions.once(acts, rows)
    assert got[0]["slot"] is not None and "no_card" not in got[0]


def test_a_purchase_seen_twice_as_a_round_starts():
    # v2947419635/game_02 10764: the first look at his units is from before the fight, with the old round's shop
    rows, acts = _twice()
    rows.insert(0, {"frame": -90, "shop_slots": ["Zoe", "Zoe"]})
    acts[0]["state_frame"] = -90
    assert [a["frame"] for a in actions.once(acts, rows)] == [1.5]


def test_one_of_two_cards_bought_and_seen_twice():
    # v2948418081/game_12 58435: two Lux in the shop, one left after both "purchases"
    rows, acts = _twice()
    for r, cards in zip(rows, (["Ekko", "Ekko"], ["Ekko", "Ekko"], ["Ekko", None])):
        r["shop_slots"] = cards
    assert [a["frame"] for a in actions.once(acts, rows)] == [1.5]
    rows[2]["shop_slots"] = [None, None]                                        # both went
    assert len(actions.once(acts, rows)) == 3


# a unit always lands on the bench: seen on the board at once, he put it there (truth research, 2026-12-26)

def _moves(actions):
    return [(a["kind"], a["name"], a.get("star"), a["frame"]) for a in actions if a["kind"] in ("to_board", "to_bench")]


def test_unit_bought_and_first_seen_on_the_board_was_put_there():
    shop = [None] + SHOP_A[1:]
    rows = [_row(10, 20, SHOP_A), _row(11, 20, SHOP_A), _row(12, 19, shop, board=[("Yorick", 1, (3, 3))]), _row(13, 19, shop, board=[("Yorick", 1, (3, 3))])]
    actions, stats = derive_actions(rows, GAME)
    assert _kinds(actions) == [("buy", "Yorick"), ("to_board", "Yorick")]
    assert actions[1]["to"] == ["h", 3, 3] and actions[1]["star"] == 1 and actions[1]["confirmed"] and proven(actions[1])
    assert stats["to_board"] == stats["to_board_confirmed"] == 1


def test_star_up_of_bench_copies_first_seen_on_the_board_was_put_there():
    shop = [None] + SHOP_A[1:]
    two = [("Yorick", 1, 0), ("Yorick", 1, 1)]
    rows = [_row(10, 20, SHOP_A, bench=two), _row(11, 20, SHOP_A, bench=two),
            _row(12, 19, shop, board=[("Yorick", 2, (3, 3))]), _row(13, 19, shop, board=[("Yorick", 2, (3, 3))])]
    actions, _ = derive_actions(rows, GAME)
    assert _kinds(actions) == [("buy", "Yorick"), ("star_up", "Yorick"), ("to_board", "Yorick")] and actions[2]["star"] == 2


def test_star_up_over_a_board_copy_stands_there_by_itself():
    shop = [None] + SHOP_A[1:]
    rows = [_row(10, 20, SHOP_A, bench=[("Yorick", 1, 0)], board=[("Yorick", 1, (3, 3))]), _row(11, 20, SHOP_A, bench=[("Yorick", 1, 0)], board=[("Yorick", 1, (3, 3))]),
            _row(12, 19, shop, board=[("Yorick", 2, (3, 3))]), _row(13, 19, shop, board=[("Yorick", 2, (3, 3))])]
    assert _moves(derive_actions(rows, GAME)[0]) == []
    rows[2:] = [_row(f, 19, shop, bench=[("Yorick", 2, 0)]) for f in (12, 13)]                       # on the bench instead: taken off
    assert _moves(derive_actions(rows, GAME)[0]) == [("to_bench", "Yorick", 2, 12)]


def test_unit_clearly_missing_for_long_is_not_put_back():
    """v2947419635/game_10 43700: two Varus sold a round before were put into 10+ s of pictures without them when new ones came."""
    actions, stats = derive_actions(_hidden([("Azir", 1, 3), ("Karma", 1, 8)], gap=30), GAME)
    assert not stats["put_back"] and {a["kind"] for a in actions} >= {"gain"}


def _open(row):
    """The shop bar with every slot's kind read."""
    return dict(row, shop_kinds=["champion" if n else "empty" for n in row["shop_slots"]])


def test_three_units_out_of_view_were_not_sold_and_bought_back():
    # 11q1c-qgT18/game_00 3811: the bench hidden for 6 s at 0 gold; sales and purchases close the gold, but the shop held none of them
    shop = ["Diana", "Rakan", "Akali", "Shen", "Karma"]
    bench = [("Azir", 1, 0), ("Varus", 1, 1), ("Soraka", 1, 2)]
    rows = [_open(_row(10 + k, 0, shop, bench=bench)) for k in range(3)] + [_open(_row(f, 0, shop)) for f in (13, 19)]
    rows += [_open(_row(25.5 + k, 0, shop, bench=bench)) for k in range(3)]
    actions, _ = derive_actions(rows, GAME)
    assert actions == []


def test_a_bench_unit_read_as_another_of_its_price_is_a_reread_when_the_shop_never_had_it():
    # K9afoFFDdHk/game_01 10017.5: Ziggs on slot 8 read as Kennen for five seconds, no Kennen left in the shop
    a, b = next((a, b) for a in GAME.champions for b in GAME.champions if a < b and GAME.cost(a) == GAME.cost(b) == 1)
    shop = ["Diana", "Rakan", "Akali", "Shen", "Karma"]
    shop = [n if n not in (a, b) else "Azir" for n in shop]
    rows = [_open(_row(10 + k, 5, shop, bench=[(a, 1, 8)])) for k in range(3)] + [_open(_row(13 + k, 5, shop, bench=[(b, 1, 8)])) for k in range(3)]
    actions, _ = derive_actions(rows, GAME)
    assert {x["kind"] for x in actions} <= {"reread"}
    # its card in the shop and gone after: sold and bought
    with_card = [b, *shop[1:]]
    rows = [_open(_row(10 + k, 5, with_card, bench=[(a, 1, 8)])) for k in range(3)] + [_open(_row(13 + k, 5, [None, *shop[1:]], bench=[(b, 1, 8)])) for k in range(3)]
    actions, _ = derive_actions(rows, GAME)
    assert sorted(x["kind"] for x in actions) == ["buy", "sell"]


# --- moves with the unit out of sight in between (truth research, 2026-12-26) ---------------------------------------------

def _looks(*steps):
    """(frame, units on the board, units on the bench), two rows each."""
    u = lambda names, at: [{"name": n, "star": 1, at: [0, k] if at == "hex" else k} for k, n in enumerate(names)]
    return [{"frame": f + d, "planning": True, "home_board": True, "board": u(b, "hex"), "bench": u(w, "slot"), "shop_slots": ["Zoe"]}
            for f, b, w in steps for d in (0, 0.5)]


def test_a_unit_carried_out_of_sight_and_put_down_was_moved():
    # v2960754709/game_03 15113: Viego leaves the bench, is on no picture for two seconds, then stands on the board
    rows = _looks((10, ["Vi"], ["Viego"]), (12, ["Vi"], []), (16, ["Vi", "Viego"], []))
    lost = {"kind": "reread", "name": "Viego", "to": ["h", 0, 1], "state_frame": 12.5, "frame": 16, "confirmed": False, "stretch": 1}
    got = actions.carried([lost], rows)
    assert [(a["kind"], a["name"], a["star"], a["state_frame"], a["frame"], a["to"], a["confirmed"]) for a in got] == [
        ("to_board", "Viego", 1, 10.5, 16, ["h", 0, 1], True)]
    assert [a["kind"] for a in actions.carried([], _looks((10, ["Vi"], []), (12, [], []), (14, [], ["Vi"])))] == ["to_bench"]


def test_moves_already_known_and_new_units_are_not_moves_again():
    rows = _looks((10, ["Vi"], ["Viego"]), (16, ["Vi", "Viego"], []))
    move = {"kind": "to_board", "name": "Viego", "star": 1, "state_frame": 10.5, "frame": 16, "confirmed": True}
    assert actions.carried([move], rows) == [move]
    trade = [{"kind": k, "name": "Viego", "star": 1, "state_frame": 11, "frame": 14, "confirmed": True} for k in ("sell", "gain")]
    assert actions.carried(trade, rows) == trade
    assert actions.carried([], _looks((10, ["Vi"], []), (16, ["Vi", "Viego"], []))) == []
    late = _looks((10, ["Vi"], ["Viego"]), (12, ["Vi"], []), (90, ["Vi", "Viego"], []))       # away for 39 s: not in his hand
    assert actions.carried([], late) == []


def test_more_moves_known_than_seen_adds_none():
    rows = _looks((10, ["Vi"], []), (16, [], ["Vi"]))
    moves = [{"kind": "to_bench", "name": "Vi", "star": 1, "state_frame": 11, "frame": f, "confirmed": True} for f in (12, 14)]
    assert actions.carried(moves, rows) == moves


def test_a_move_dated_after_the_picture_that_shows_it_is_the_same_move():
    # v2948418081/game_04 21862: on the board from 21864.5, the step dated 21865.5
    rows = _looks((10, [], ["Vi"]), (12, ["Vi"], []), (20, ["Vi"], []), (30, ["Vi"], []))
    move = {"kind": "to_board", "name": "Vi", "star": 1, "state_frame": 10.5, "frame": 13, "confirmed": True}
    assert actions.carried([move], rows) == [move]
    assert [(a["state_frame"], a["frame"]) for a in actions.carried([], rows)] == [(10.5, 12)]


def _act(kind, frame, name="Kayn", **more):
    return {"kind": kind, "name": name, "star": 1, "state_frame": frame - 0.5, "frame": frame, "confirmed": True, "check": "confirmed", **more}


def _real(got):
    return [a for a in got[0] if a["kind"] != "phantom"], got[1]


def test_where_and_how_long_a_phantom_stood_is_told():
    """11q1c-qgT18/game_06 26809: the next round's first picture still shows the copy that is not there."""
    got, _ = actions.phantoms([_act("gain", 10, into=["h", 3, 5], star=None), _act("vanished", 19, **{"from": ["h", 1, 4]})])
    assert [(a["kind"], a["name"], a["star"], a["from"], a["frame"], a["until"], a["confirmed"]) for a in got] == [("phantom", "Kayn", 1, ["h", 1, 4], 10, 19, False)]


def test_a_unit_he_moved_in_between_was_there():
    """v2948418081/game_07 37202: Locke came, went from slot 0 to slot 5 and was sold."""
    acts = [_act("gain", 10, to=["s", 0]), _act("move_bench", 14, **{"from": ["s", 0]}, to=["s", 5]), _act("vanished", 18, **{"from": ["s", 5]})]
    assert actions.phantoms(acts) == (acts, 0)


def test_a_unit_gained_and_gone_at_one_spot_was_never_there():
    """9UQXNhcp0Xc/game_09 38567: Nasus on slot 7 for three seconds, no card gone, no gold."""
    other = _act("buy", 11, "Vi")
    acts = [_act("gain", 10, to=["s", 7], source="card_stayed", star=None), other, _act("vanished", 13, **{"from": ["s", 7]})]
    assert _real(actions.phantoms(acts)) == ([other], 1)


def test_a_unit_gained_at_one_spot_and_gone_at_another_was_moved():
    """v2947479150/game_02 7772: Kayn from slot 1 back to slot 0, drawn at both for a moment."""
    got, n = _real(actions.phantoms([_act("gain", 10, to=["s", 0], star=None), _act("vanished", 13, **{"from": ["s", 1]})]))
    assert n == 1 and [(a["kind"], a["name"], a["star"], a["from"], a["to"], a["frame"], a["confirmed"]) for a in got] == [
        ("move_bench", "Kayn", 1, ["s", 1], ["s", 0], 10, True)]
    got, _ = actions.phantoms([_act("gain", 10, to=["h", 2, 0]), _act("vanished", 13, **{"from": ["s", 1]})])
    assert got[0]["kind"] == "to_board"


def test_a_made_up_copy_in_a_star_up_is_the_one_that_was_gone_after():
    """9UQXNhcp0Xc/game_01 4855: two Ziggs and a bought one merge; one of the two is still drawn for 3 s."""
    buy, up = _act("buy", 10, "Ziggs", into=["h", 3, 1]), _act("star_up", 10, "Ziggs", star=2, to=["h", 3, 1])
    assert _real(actions.phantoms([buy, _act("gain", 10, "Ziggs", into=["h", 3, 1], star=None), up, _act("vanished", 17, "Ziggs", **{"from": ["h", 3, 0]})])) == ([buy, up], 1)


def test_the_pair_at_one_spot_goes_first():
    """v2947479150/game_02 8849: a Sett that came (slot 1) and one that was never there (slot 2)."""
    real = _act("gain", 10, "Sett", to=["s", 1])
    assert _real(actions.phantoms([real, _act("gain", 12, "Sett", to=["s", 2]), _act("vanished", 18, "Sett", **{"from": ["s", 2]})])) == ([real], 1)


def test_what_is_no_phantom():
    far = [_act("gain", 10, to=["s", 7]), _act("vanished", 60, **{"from": ["s", 7]})]
    assert actions.phantoms(far) == (far, 0)
    stars = [_act("gain", 10, to=["s", 7]), _act("vanished", 12, star=2, **{"from": ["s", 7]})]
    assert actions.phantoms(stars) == (stars, 0)
    names = [_act("gain", 10, to=["s", 7]), _act("vanished", 12, "Vi", **{"from": ["s", 7]})]
    assert actions.phantoms(names) == (names, 0)


def test_a_move_seen_in_the_hand_is_not_booked_again_when_it_is_read():
    """v2947419635/game_12 53630: Locke stands on the board from 53630, the move is read at 53653."""
    rows = _looks((10, [], ["Vi"]), (12, [], []), (14, ["Vi"], []), (24, ["Vi"], []), (26, ["Vi"], []), (40, ["Vi"], []), (42, ["Vi"], []))
    read = _act("to_board", 41, "Vi", **{"from": ["s", 0]}, to=["h", 0, 0])
    got = actions.carried([read], rows)
    assert [(a["kind"], a["frame"]) for a in got] == [("to_board", 14)] and got[0]["from"] == ["s", 0]


# --- unread and misread units (2026-12-29) --------------------------------------------------------------------------------

def test_a_unit_put_on_the_board_and_unread_there_for_a_while_was_moved():
    # 11q1c-qgT18/game_04 18804: Jax off bench slot 1, "can't tell" on hex (1, 2) until the next round, then read as Jax: a reread, no move
    on = dict(board=[("_unknown", 1, (1, 2))])
    rows = [_row(10 + k, 5, SHOP_A, bench=[("Azir", 1, 1)]) for k in range(3)] + [_row(13, 5, SHOP_A)]
    rows += [_row(14 + k, 5, SHOP_A, **on) for k in range(3)] + [_row(30 + k, 5, SHOP_A, board=[("Azir", 1, (1, 2))]) for k in range(3)]
    acts, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a.get("name"), a.get("from"), a.get("to"), a["frame"], a["confirmed"]) for a in acts] == [
        ("to_board", "Azir", ["s", 1], ["h", 1, 2], 14, True)]


def test_an_unread_unit_beside_a_copy_that_still_stands_is_not_it():
    # the bench copy never left: what stood unread there is not known to be it
    rows = [_row(10 + k, 5, SHOP_A, bench=[("Azir", 1, 1)]) for k in range(3)]
    rows += [_row(14 + k, 5, SHOP_A, bench=[("Azir", 1, 1)], board=[("_unknown", 1, (1, 2))]) for k in range(3)]
    rows += [_row(30 + k, 5, SHOP_A, bench=[("Azir", 1, 1)], board=[("Azir", 1, (1, 2))]) for k in range(3)]
    acts, _ = derive_actions(rows, GAME)
    assert not [a for a in acts if a["kind"] == "to_board"]


def test_a_unit_read_as_another_for_a_moment_never_left():
    # v2961688740/game_07 32708: an effect over bench slot 2, Akali read as Mel, then Kennen, then Akali again: a purchase without a card, paid with
    # a sale that wasn't. Her card isn't in the shop, another card is bought meanwhile
    shop = ["Karma", "Rakan", "Shen", "Kobuko", "Diana"]
    rows = [_row(10 + k, 9, shop, bench=[("Akali", 1, 2)]) for k in range(3)]
    rows += [_row(13 + k, 9, shop, bench=[("Varus", 1, 2)]) for k in range(2)]
    less = GAME.cost("Karma")
    rows += [_row(15 + k, 9 - less, [None, *shop[1:]], bench=[("Akali", 1, 2), ("Karma", 1, 3)]) for k in range(3)]
    acts, _ = derive_actions(rows, GAME)
    assert _kinds(acts) == [("buy", "Karma")]


def test_a_unit_moved_away_and_back_was_not_misread():
    # Akali makes room for Varus and comes back: she stood elsewhere meanwhile
    one, two = [("Akali", 1, 2), ("Varus", 1, 4)], [("Varus", 1, 2), ("Akali", 1, 4)]
    rows = [_row(10 + k, 9, SHOP_B, bench=b) for k, b in enumerate([one, one, two, two, one, one])]
    acts, _ = derive_actions(rows, GAME)
    assert [a["kind"] for a in acts] == ["move_bench"] * 4


def test_the_unit_misread_over_another_ones_spot_stays_where_it_stood():
    # Varus, read on Akali's spot for a moment, is missing from his own: he never moved
    one, two = [("Akali", 1, 2), ("Varus", 1, 4)], [("Varus", 1, 2)]
    rows = [_row(10 + k, 9, SHOP_B, bench=b) for k, b in enumerate([one, one, two, two, one, one])]
    acts, _ = derive_actions(rows, GAME)
    assert acts == []


def test_an_action_counts_from_the_first_picture_that_shows_it():
    # v2968872817/game_05 25872.5: Galio stands there from the round's first picture on, another unit still moves on the next: booked at 25874,
    # after the round's start that already shows him
    before = [("Karma", 1, 0)]
    rows = [_row(10 + k, 9, SHOP_B, bench=before) for k in range(3)]
    rows += [_row(60 + k, 9, SHOP_A, bench=b, board=[("Azir", 1, (0, 3))], round_num=5)
             for k, b in enumerate([[("Karma", 1, 4)], [("Karma", 1, 6)], [("Karma", 1, 8)], [("Karma", 1, 8)]])]
    acts, _ = derive_actions(rows, GAME)
    came = [a for a in acts if a.get("name") == "Azir"]
    assert came and all(a["frame"] == 60 for a in came)
    assert [a["frame"] for a in acts if a["kind"] == "move_bench"] == [62]


def test_a_blip_does_not_date_an_action():
    # there for one picture, gone, then there for good
    rows = [_row(10 + k, 9, SHOP_B, bench=b) for k, b in enumerate([[("Azir", 1, 0)]] * 3 + [[("Azir", 1, 5)], [("Azir", 1, 3)], [("Azir", 1, 5)], [("Azir", 1, 5)]])]
    acts, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["frame"]) for a in acts] == [("move_bench", 15)]


def test_a_unit_sold_and_bought_back_without_a_card_at_another_spot_never_left():
    # nkFgoUAcU-w/game_00 3421.5: the bench unread for a second as units are moved, Ekko back three slots on: his price out and in, no card of him
    shop = ["Diana", "Rakan", "Akali", "Shen", "Karma"]
    rows = [_open(_row(10 + k, 9, shop, bench=[("Azir", 1, 2)])) for k in range(3)] + [_open(_row(13 + k, 9, shop)) for k in range(2)]
    rows += [_open(_row(15 + k, 9, shop, bench=[("Azir", 1, 5)])) for k in range(3)]
    acts, _ = derive_actions(rows, GAME)
    assert [(a["kind"], a["from"], a["to"]) for a in acts] == [("move_bench", ["s", 2], ["s", 5])]


def _spots(*looks):
    """Per (frame, [(name, star, spot)]) one row's units, as the reader's sets."""
    return [f for f, _ in looks], [tuple(sorted(us)) for _, us in looks]


def test_where_a_copy_nobody_saw_land_stands():
    # v2948418081/game_17 78558.5: Jax bought, on the bench for one picture only, then on a hex: the purchase has no spot and no move was booked
    rows, snaps = [{"frame": f} for f in (10, 11, 12, 13, 14)], [(), (), (("Jax", 1, ("s", 1)),), (("Jax", 1, ("h", 2, 2)),), (("Jax", 1, ("h", 2, 2)),)]
    buy = _act("buy", 12, "Jax", unit_unseen=True)
    got = actions.landed([buy], rows, snaps)
    assert got[0]["to"] == ["h", 2, 2] and got[0]["unit_frame"] == 13
    assert [(a["kind"], a["to"], a["frame"]) for a in actions.placed(got)] == [("to_board", ["h", 2, 2], 13)]


def test_a_copy_that_merged_or_that_another_action_accounts_for_lands_nowhere():
    rows = [{"frame": f} for f in (10, 11, 12, 13)]
    one, two = ("Jax", 1, ("h", 2, 2)), ("Jax", 2, ("h", 2, 2))
    assert "to" not in actions.landed([_act("buy", 12, "Jax")], rows, [(one,), (one,), (two,), (two,)])[0]
    known = _act("buy", 12, "Jax", to=["s", 3])
    got = actions.landed([_act("gain", 12, "Jax"), known], rows, [(), (), (("Jax", 1, ("s", 3)),), (("Jax", 1, ("s", 3)),)])
    assert "to" not in got[0]


def test_a_move_over_a_shop_nobody_saw_is_sure_when_no_copy_came_or_went():
    # 9UQXNhcp0Xc/game_01 6759: Rell from the bench to a hex over a fight, the gold open: the only copy there is
    move = _act("to_board", 20, "Rell", state_frame=10, confirmed=False, check="rounds")
    assert actions.sure_moves([move])[0]["confirmed"] and actions.sure_moves([move])[0]["check"] == "books"
    sold = [move, _act("sell", 15, "Rell"), _act("buy", 16, "Rell")]
    assert not actions.sure_moves(sold)[0]["confirmed"]


def test_a_spot_another_purchase_is_known_to_have_filled_later_is_taken():
    # 9UQXNhcp0Xc/game_05 24243: a copy bought in the fight stands on the hex in the next planning; a gain of the books isn't that one too
    rows, snaps = [{"frame": f} for f in (10, 11, 40, 41)], [(), (), (("Jax", 1, ("h", 2, 2)),), (("Jax", 1, ("h", 2, 2)),)]
    bought = _act("buy", 12, "Jax", to=["h", 2, 2], unit_frame=40)
    assert "to" not in actions.landed([bought, _act("gain", 40, "Jax")], rows, snaps)[1]


def test_a_copy_drawn_twice_and_paid_for_with_its_own_sale_was_never_there():
    # v2948143748/game_12 48739.5: Jax carried from slot to slot is drawn on both, "bought" without a card and "sold" within a second, gold unmoved
    came, gone = _act("buy", 12, no_card=True, cost=2, to=["s", 3], stretch=4), _act("sell", 14, value=2, stretch=4, **{"from": ["s", 3]})
    left, n = actions.phantoms([came, gone])
    assert n == 1 and [a["kind"] for a in left] == ["phantom"]
    for a, b in ((came, {**gone, "stretch": 5}), ({**came, "no_card": False}, gone), (came, {**gone, "value": 3})):
        assert actions.phantoms([a, b])[1] == 0


def _drawn(frame, *units, **more):
    """A row with units on the bench: (name, slot, read or only filled in by the cleaning)."""
    r = _row(frame, 9, SHOP_B, **more)
    r["bench"] = [{"name": n, "star": 1, "slot": k, **({} if read else {"filled": True})} for n, k, read in units]
    return r


def test_a_unit_filled_in_beside_itself_is_one_unit():
    # v2947479150/game_04 18909: Ekko pushed about between two slots, read on one and filled in on the other in turn: "gained" and never lost
    one, a, b = [("Azir", 2, True)], [("Azir", 2, False), ("Azir", 3, True)], [("Azir", 2, True), ("Azir", 3, False)]
    rows = [_drawn(10 + k, *u) for k, u in enumerate([one, one, a, a, b, b, a, a, [("Azir", 1, True)], [("Azir", 1, True)]])]
    acts, _ = derive_actions(rows, GAME)
    assert {a["kind"] for a in acts} <= {"move_bench", "phantom"} and len([a for a in acts if a["kind"] == "move_bench"]) == 1
    ghosts = [(a["from"], a["frame"], a["until"]) for a in acts if a["kind"] == "phantom"]
    assert (["s", 2], 12, 14) in ghosts and (["s", 3], 14, 16) in ghosts          # what the pictures drew that wasn't there, for who starts from one


def test_two_copies_seen_at_once_are_two():
    both, one_hidden = [("Azir", 2, True), ("Azir", 3, True)], [("Azir", 2, True), ("Azir", 3, False)]
    rows = [_drawn(10 + k, *u) for k, u in enumerate([both, both, one_hidden, one_hidden, one_hidden])]
    assert derive_actions(rows, GAME)[0] == []


def test_a_copy_bought_just_then_is_real_though_never_read_beside_the_other():
    shop = ["Azir", *SHOP_A[1:]]
    old, new = [("Azir", 2, True)], [("Azir", 2, False), ("Azir", 3, True)]
    rows = [dict(_drawn(10 + k, *old), shop_slots=shop) for k in range(3)]
    rows += [dict(_drawn(13 + k, *new), shop_slots=[None, *shop[1:]], gold=9 - GAME.cost("Azir")) for k in range(3)]
    acts, _ = derive_actions(rows, GAME)
    assert _kinds(acts) == [("buy", "Azir")]


def test_a_unit_bought_onto_the_spot_of_a_ghost_is_no_misreading():
    # nkFgoUAcU-w/game_02 11882: a Gnar filled in on slot 1, Illaoi's card bought, he stands on slot 1; then Gnar is put there
    gnar, illaoi = ("Gnar", 1, ("s", 1)), ("Illaoi", 1, ("s", 1))
    rows = [{"frame": 10 + k} for k in range(4)]
    snaps = [(gnar,), (illaoi,), (illaoi,), (gnar,)]
    assert actions.fill_misread(list(snaps), rows, [["Illaoi"], [None], [None], [None]]) == 0
    assert actions.fill_misread(list(snaps), rows, [["Illaoi"]] * 4) == 1


def test_a_move_does_not_count_while_the_old_spot_still_shows_the_unit():
    # v2948418081/game_07 34205.5: the copy on the bench was the one just bought, the board's went to the bench later
    a, b, c = [("Zoe", 1, (3, 0))], [("Zoe", 1, 1)], [("Zoe", 1, 1), ("Zoe", 1, 2)]
    e = {"kind": "to_bench", "name": "Zoe", "star": 1, "from": ["h", 3, 0], "to": ["s", 1]}
    before = actions._snapshot({"board": [{"name": "Zoe", "star": 1, "hex": [3, 0]}], "bench": [{"name": "Zoe", "star": 1, "slot": 1}]}, set())
    after = actions._snapshot({"board": [], "bench": [{"name": "Zoe", "star": 1, "slot": k} for k in (1, 2)]}, set())
    assert actions._first_shown(e, [None, before, after], [1], 2) == 2
    assert actions._first_shown(e, [None, after, after], [1], 2) == 1


def test_only_as_many_ghosts_as_there_are_copies_too_many():
    # v2947419635/game_08 36222.5: two Mels, drawn three times after the fight, only one of them read: one is a ghost
    had, much, then = [("Azir", 6, True), ("Azir", 3, True)], [("Azir", 6, False), ("Azir", 7, False), ("Azir", 8, True)], [("Azir", 7, True), ("Azir", 8, True)]
    rows = [_drawn(10 + k, *u) for k, u in enumerate([had, had, much, much, then, then])]
    ghosts = [a for a in derive_actions(rows, GAME)[0] if a["kind"] == "phantom"]
    assert [(a["from"], a["frame"], a["until"]) for a in ghosts] == [(["s", 6], 12, 14)]


def test_a_unit_carried_on_after_its_sale_is_not_there():
    # LTMieHzCBSw/game_04 24849: Ekko sold, drawn once more by the cleaning (never read), gone
    ekko = {"name": "Ekko", "star": 2, "hex": [0, 3]}
    rows = [{"frame": 10 + k, "board": b, "bench": []} for k, b in enumerate([[ekko], [], [dict(ekko, carried=True)], []])]
    snaps = [actions._snapshot(r, set()) for r in rows]
    ghosts = actions.drop_doubles(snaps, rows, [None] * 4)
    assert snaps[1:] == [(), (), ()] and [(g["name"], g["from"], g["frame"], g["until"]) for g in ghosts] == [("Ekko", ["h", 0, 3], 12, 13)]
    rows[2]["board"] = [ekko]                                      # read: he was there
    snaps = [actions._snapshot(r, set()) for r in rows]
    assert actions.drop_doubles(snaps, rows, [None] * 4) == [] and snaps[2]


def test_the_items_of_a_ghost_come_off_when_the_unit_left():
    # v2948418081/game_17 80809.5: Renata sold, drawn on the board once more, her items were "taken off" after the sale
    ghost = {"kind": "phantom", "name": "Azir", "from": ["s", 2], "frame": 12, "until": 13}
    rows = [_drawn(10 + k, ("Azir", 2, True), ("Varus", 3, True)) for k in range(4)]
    assert [[u["name"] for u in r["bench"]] for r in actions._without(rows, [ghost])] == [["Azir", "Varus"], ["Azir", "Varus"], ["Varus"], ["Azir", "Varus"]]
    assert len(rows[2]["bench"]) == 2


def test_one_rise_of_gold_is_one_sale_of_the_unit_last_in_his_hand():
    # v2949346794/game_09 63460.5: Sett carried over the panel, put down, picked up again and sold; both looks at the panel fit the gold
    keep = [("Azir", 1, 0), ("Diana", 1, 1)]
    rows = [_fight_row(10, 28, keep), _fight_row(11, 28, keep), _hand(_held(12, 28, 3, keep, planning=False), "Azir", 0), _fight_row(13, 28, keep),
            _hand(_held(14, 28, 3, keep, planning=False), "Diana", 1), _fight_row(15, 31, keep[:1]), _fight_row(16, 31, keep[:1]), _fight_row(17, 31, keep[:1])]
    assert actions.panel_sales(rows, [r["gold"] for r in rows]) == [(4, 5, 3)]
    acts, _ = derive_actions(rows, GAME)
    assert [(a["name"], a["value"]) for a in acts if a["kind"] == "sell"] == [("Diana", 3)]


def test_a_unit_read_in_his_hand_is_no_ghost():
    # K9afoFFDdHk/game_03 15905: Elise from an orb, read as he drags her to the sell panel, filled in on the next row
    elise = {"name": "Elise", "star": 1, "slot": 5}
    rows = [{"frame": 10 + k, "home_board": True, "board": [], "bench": b} for k, b in enumerate([[], [elise], [dict(elise, filled=True)], []])]
    snaps = [None if k == 1 else actions._snapshot(r, set()) for k, r in enumerate(rows)]
    assert actions.drop_doubles(snaps, rows, [None] * 4) == [] and snaps[2]


def test_a_copy_still_drawn_after_the_merge_went_into_it():
    # 11q1c-qgT18/game_02 12472.5: two Zacs and a third bought; one of the old ones is drawn on for 2 s: "bought" and "sold" once more
    one, two, up = {"name": "Yorick", "star": 1, "slot": 1}, {"name": "Yorick", "star": 1, "slot": 2}, {"name": "Yorick", "star": 2, "slot": 1}
    benches = [[one, two]] * 2 + [[up, dict(two, filled=True)]] * 3 + [[up]] * 3

    def rows(shops, gold, benches=benches):
        return [{**_row(10 + k, g, s), "bench": b} for k, (g, s, b) in enumerate(zip(gold, shops, benches))]
    once = rows([SHOP_A] * 2 + [[None] + SHOP_A[1:]] * 6, [20] * 2 + [19] * 6)
    acts, _ = derive_actions(once, GAME)
    assert _kinds(acts) == [("buy", "Yorick"), ("star_up", "Yorick"), ("phantom", "Yorick")]
    # another card of it left: the copy is his
    twice = rows([["Yorick", "Yorick"] + SHOP_A[2:]] * 2 + [[None, None] + SHOP_A[2:]] * 6, [20] * 2 + [18] * 3 + [19] * 3)
    assert _kinds(derive_actions(twice, GAME)[0]) == [("buy", "Yorick"), ("buy", "Yorick"), ("star_up", "Yorick"), ("sell", "Yorick")]
    # read there: it is there
    seen = rows([SHOP_A] * 2 + [[None] + SHOP_A[1:]] * 6, [20] * 2 + [19] * 6, [[one, two]] * 2 + [[up, two]] * 3 + [[up]] * 3)
    assert actions.drop_merged([actions._snapshot(r, set()) for r in seen], seen, [None] * 8) == []


def test_a_sale_and_a_purchase_much_later_are_two_things():
    # 9UQXNhcp0Xc/game_03 16449: a Vayne sold for 4 gold in one round, another bought in the next (her card gone, read a picture late):
    # the first was "put back" on the bench between, and a Vayne "vanished" when the books were balanced
    sale = {"kind": "sell", "name": "Azir", "star": 1, "from": ["s", 4], "value": 3, "state_frame": 10, "frame": 11, "confirmed": True, "check": "confirmed", "stretch": 5}
    buy = {"kind": "buy", "name": "Azir", "to": ["s", 4], "cost": 3, "no_card": True, "state_frame": 80, "frame": 81, "confirmed": True, "check": "confirmed", "stretch": 9}
    assert actions._hidden_pairs([sale, buy]) == []
    assert actions._hidden_pairs([sale, dict(buy, stretch=5)]) == [("Azir", 1, ("s", 4), 10, 81)]      # one stretch of gold: his price out and in
    # v2951534354/game_06 26446: Viego from the bench to the board through his hand, another card of his price bought meanwhile
    assert actions._hidden_pairs([sale, dict(buy, state_frame=11.5, frame=12)]) == [("Azir", 1, ("s", 4), 10, 12)]


def test_a_copy_bought_in_a_fight_and_found_after_it_was_there_all_along():
    # v2948418081/game_09 43323.5: Olaf bought in the fight, on the bench at once, unread on the first pictures after it, then "came" without a card
    rows = [{"frame": f, "planning": f >= 40, "home_board": True} for f in (10, 11, 40, 42, 44)]
    buy = _act("buy", 11, "Azir", cost=3)
    lost = _act("vanished", 11, "Azir", star=1, source="ledger")
    came = _act("gain", 42, "Azir", to=["s", 8])
    got, n = actions.never_left([buy, lost, came], rows)
    assert n == 1 and [(a["kind"], a.get("to"), a.get("unit_frame")) for a in got] == [("buy", ["s", 8], 42)]
    # seen on the bench right after the purchase (v2949270678/game_09 35068.5: Lillia, then on the board): it went from there to where it was found
    rows[1]["bench"] = [{"name": "Azir", "star": 1, "slot": 2}]
    got, n = actions.never_left([buy, lost, dict(came, to=["h", 0, 3])], rows)
    assert n == 1 and [(a["kind"], a.get("from"), a.get("to"), a["frame"]) for a in got] == [("buy", None, ["s", 2], 11), ("to_board", ["s", 2], ["h", 0, 3], 42)]
    # nobody saw where the copy came up again (a gain of the books): left to `landed`, which looks for its spot (K9afoFFDdHk/game_05 25118.5)
    got, n = actions.never_left([buy, lost, dict(came, to=None, source="ledger")], rows)
    assert n == 1 and got == [buy]
    # seen to go, sold or bought again in between, or clearly missing for long: two copies
    assert actions.never_left([buy, dict(lost, source=None), came], rows)[1] == 0
    assert actions.never_left([buy, lost, _act("buy", 40, "Azir", cost=3), came], rows)[1] == 0
    late = [{"frame": f, "planning": f >= 40, "home_board": True} for f in range(10, 100)]
    assert actions.never_left([buy, lost, dict(came, frame=99)], late)[1] == 0


def test_a_change_of_name_the_books_say_was_real_has_its_spot():
    # v2948143748/game_04 (Pandora's Bench: the three bench units on the right turn into others every round) 17898: Lucian became Renata Glasc
    # on slot 8; taken for a misreading there, then "gained" and "vanished" nowhere by the books
    went, came = _act("reread", 20, "Azir", star=2, to=None, confirmed=False), _act("reread", 20, "Diana", star=2, to=["s", 8], confirmed=False)
    went["from"] = ["s", 8]
    lost, got = _act("vanished", 20, "Azir", star=2, source="ledger"), _act("gain", 20.5, "Diana", star=2, source="ledger")
    out = actions.told_apart([went, came, lost, got])
    assert [(a["kind"], a["name"], a.get("from"), a.get("to"), a["source"]) for a in out] == [
        ("vanished", "Azir", ["s", 8], None, "ledger"), ("gain", "Diana", None, ["s", 8], "ledger")]
    assert actions.told_apart([went, came]) == [went, came]                                          # the books don't miss it: a misreading
    assert actions.told_apart([came, dict(got, star=1)]) == [came, dict(got, star=1)]


def test_what_the_pictures_get_wrong_is_told_and_put_right():
    # 11q1c-qgT18/game_06 29399.75: the row a round starts with shows K'Sante as Gwen, the rows around it don't
    rows = [_row(k, 10, SHOP_A, board=[("Azir", 1, (0, 1)), ("Jax" if k == 6 else "Vi", 2, (1, 2))]) for k in (2, 4, 6, 8, 10)]
    rows[2]["board"][1]["items"] = ["Red Buff"]
    got, _ = actions.derive_actions(rows, GAME)
    wrong, = [a for a in got if a["kind"] == "misread"]
    assert (wrong["frame"], wrong["until"], wrong["confirmed"]) == (6, 8, False)
    assert wrong["was"] == [["Jax", 2, ["h", 1, 2]]] and wrong["is"] == [["Vi", 2, ["h", 1, 2]]]
    right = actions.put_right(rows, json.loads(json.dumps(got)))
    assert [[(u["name"], u["star"], u["hex"]) for u in r["board"]] for r in right] == [[("Azir", 1, [0, 1]), ("Vi", 2, [1, 2])]] * 5
    assert right[2]["board"][1]["items"] == ["Red Buff"] and rows[2]["board"][1]["name"] == "Jax" and right[0] is rows[0]


def test_a_unit_missing_from_a_picture_is_put_back_with_what_it_held():
    rows = [_row(k, 10, SHOP_A, board=[("Azir", 1, (0, 1)), ("Vi", 2, (1, 2))]) for k in (2, 4)]
    rows[1]["board"][1]["items"] = ["Red Buff"]
    rows.append(_row(6, 10, SHOP_A, board=[("Azir", 1, (0, 1))]))
    fix = {"kind": "misread", "frame": 6, "until": 7, "was": [], "is": [["Vi", 2, ["h", 1, 2]]]}
    unit = actions.put_right(rows, [fix])[2]["board"][1]
    assert (unit["name"], unit["star"], unit["hex"], unit["items"]) == ("Vi", 2, [1, 2], ["Red Buff"])


def test_a_picture_the_trait_panel_bears_out_is_left_alone(monkeypatch):
    rows = [_row(k, 10, SHOP_A, board=[("Azir", 1, (0, 1)), ("Jax" if k == 6 else "Vi", 2, (1, 2))]) for k in (2, 4, 6, 8, 10)]
    rows[2]["traits_raw"] = {"some": "panel"}

    class Panel:
        def adds_up(self, units, panel, extra=()):
            return None if panel is None else any(u["name"] == "Jax" for u in units)
    monkeypatch.setattr(actions, "fitter", lambda game: Panel())
    snaps = [actions._snapshot(r, set()) for r in rows]
    snaps[2] = snaps[1]
    assert actions.misreads(rows, snaps, set(), GAME) == []


def test_units_only_standing_elsewhere_are_no_misread():
    rows = [_row(k, 10, SHOP_A, bench=[("Azir", 1, 3)]) for k in (2, 4)]
    snaps = [actions._snapshot(r, set()) for r in rows]
    snaps[1] = (("Azir", 1, ("s", 4)),)
    assert actions.misreads(rows, snaps, set(), GAME) == []
