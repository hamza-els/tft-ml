"""His own round played again on the simulator (src/models/next_action/replay.py)."""
import pytest

from src.models.next_action.replay import compare, his_rounds, replay
from src.state.game_data import load_game_data


@pytest.fixture(scope="module")
def game():
    return load_game_data("TFTSet19")


def unit(name, star=1, items=(), **at):
    return {"name": name, "star": star, "items": list(items), "p": 0.95, **at}


def row(frame, **kw):
    return {"frame": frame, "stage": 3, "round_num": 2, "gold": 20, "hp": 80, "level": 4, "xp_current": 0, "xp_needed": 10, "streak": 2, "other_hp": [],
            "planning": True, "home_board": True, "timer_fill": 0.5, "free_rerolls": 0, "augments": [], "item_in_hand": None, "bench_items": [],
            "shop_slots": ["Vi", "Jax", None, None, None], "shop_prices": [5, 2, None, None, None], "board": [], "bench": [], **kw}


def act(kind, frame, **kw):
    return {"kind": kind, "frame": frame, "confirmed": True, **{"state_frame": frame - 1, **kw}}


def test_a_round_starts_at_his_first_look_and_ends_at_his_last(game):
    rows = [row(1, planning=False), row(2), row(3, gold=15, bench=[unit("Vi")], shop_slots=[None, "Jax", None, None, None]), row(4, planning=False, gold=15)]
    got, = his_rounds(rows, [act("buy", 3, name="Vi", cost=5)], game)
    assert got["round"] == (3, 2) and got["start"]["frame"] == 2 and got["last"]["frame"] == 3
    r, missed = replay(got, game)
    assert missed == [] and compare(r.row, got["last"]) == {"board": True, "units": True, "items": True, "gold": 0, "level": True}


def test_a_shop_is_put_together_from_all_its_rows(game):
    # the card he bought is gone on later rows, another was covered on the first; the reroll's row starts the next shop
    rows = [row(1, shop_slots=["Vi", None, None, None, None], shop_prices=[5, None, None, None, None]),
            row(2, shop_slots=[None, "Jax", None, None, None], shop_prices=[None, 2, None, None, None]),
            row(3, gold=18, shop_slots=["Zac", None, None, None, None], shop_prices=[1, None, None, None, None])]
    got, = his_rounds(rows, [act("reroll", 3)], game)
    assert got["world"].shops == [[("Vi", 5), ("Jax", 2), None, None, None], [("Zac", 1), None, None, None, None]]
    assert got["start"]["shop_slots"][:2] == ["Vi", "Jax"]


def test_two_rerolls_between_two_rows_leave_one_shop_nobody_saw(game):
    rows = [row(1), row(2, gold=16, shop_slots=["Zac"] + [None] * 4, shop_prices=[1] + [None] * 4)]
    got, = his_rounds(rows, [act("reroll", 2), act("reroll", 2)], game)
    assert got["world"].shops[1] is None and got["world"].shops[2][0] == ("Zac", 1)


def test_what_he_did_not_choose_comes_with_its_shop(game):
    rows = [row(1), row(2, gold=18), row(5, gold=19, bench=[unit("Bard")]), row(6, gold=19, bench=[unit("Bard")])]
    acts = [act("reroll", 2), act("income", 3, gold=1, source="win"), act("gain", 4, name="Bard"), act("income", 1, gold=9, source="round")]
    got, = his_rounds(rows, acts, game)
    assert got["world"].outside == {1: [{"gold": 1}, {"unit": ("Bard", 1)}]}
    r, missed = replay(got, game)
    assert missed == [] and compare(r.row, got["last"])["units"] and r.row["gold"] == 19


def test_an_item_from_nowhere_came_from_outside(game):
    # loot isn't among the actions: what he puts on without having it must have come in
    rows = [row(1, board=[unit("Vi", hex=[0, 1])]), row(2, board=[unit("Vi", 1, ["Red Buff"], hex=[0, 1])])]
    got, = his_rounds(rows, [act("equip", 2, item="Red Buff", name="Vi")], game)
    assert got["world"].outside == {0: [{"item": "Red Buff"}]}
    r, missed = replay(got, game)
    assert missed == [] and compare(r.row, got["last"])["items"]


def test_what_cannot_be_done_is_told(game):
    got, = his_rounds([row(1), row(2)], [act("sell", 2, name="Zac", star=1, value=1)], game)
    _, missed = replay(got, game)
    assert missed == [("sell", "Zac", 1)]


def test_a_swap_that_puts_him_on_the_bench_first(game):
    board = [unit(n, hex=[0, i]) for i, n in enumerate(["Vi", "Zac", "Bard", "Olaf"])]
    full = [unit(n, slot=i) for i, n in enumerate(["Jax", "Sett", "Zoe", "Annie", "Jinx", "Nasus", "Neeko", "Lillia", "Kennen"])]
    end = row(2, board=[unit("Jax", hex=[0, 0]), *board[1:]], bench=[unit("Vi", slot=0), *full[1:]])
    acts = [act("to_bench", 2, name="Vi", star=1, swap=True), act("to_board", 2, name="Jax", star=1, swap=True)]
    got, = his_rounds([row(1, board=board, bench=full), end], acts, game)
    r, missed = replay(got, game)                   # with a full bench only the other order is possible
    assert missed == [] and compare(r.row, got["last"])["board"]


def test_rounds_he_never_looked_at_his_board_in_are_left_out(game):
    assert his_rounds([row(1, home_board=False), row(2, planning=False)], [], game) == []


def test_gold_and_xp_are_those_before_the_first_thing_that_changes_them(game):
    # the cards of an augment choice hide the bottom bar: gold and XP are still those before the round's income
    rows = [row(1, gold=40, xp_current=6), row(5, gold=52, xp_current=8), row(6, gold=52, xp_current=8), row(7, gold=48, level=5, xp_current=2, xp_needed=20)]
    acts = [act("income", 2, gold=12, source="round"), act("pick_augment", 5, name="Cursed Crown", options=["Cursed Crown", "Silver Spoon"]), act("buy_xp", 7)]
    got, = his_rounds(rows, acts, game)
    assert (got["start"]["frame"], got["start"]["gold"], got["start"]["xp_current"]) == (1, 52, 8)
    r, missed = replay(got, game)
    assert missed == [] and compare(r.row, got["last"])["gold"] == 0 and compare(r.row, got["last"])["level"]


def test_a_card_bought_before_any_row_showed_it_is_in_the_shop(game):
    rows = [row(1, shop_slots=[None, "Jax", None, None, None], shop_prices=[None, 2, None, None, None]),
            row(2, gold=15, bench=[unit("Vi")], shop_slots=[None, "Jax", None, None, None], shop_prices=[None, 2, None, None, None])]
    got, = his_rounds(rows, [act("buy", 2, name="Vi", slot=3, cost=5)], game)
    assert got["world"].shops[0][3] == ("Vi", 5) and got["start"]["shop_slots"][3] == "Vi"


def test_a_card_seen_before_his_board_was_is_there_unless_he_bought_it(game):
    rows = [row(1, planning=False), row(3, shop_slots=[None] * 5, shop_prices=[None] * 5, bench=[unit("Vi")])]
    got, = his_rounds(rows, [act("buy", 2, name="Vi", slot=0, cost=5)], game)
    assert got["world"].shops[0] == [("Vi", 5), ("Jax", 2), None, None, None] and got["steps"][0]["key"] == ("buy", "Vi") and got["start"]["bench"] == []
    rows[1]["bench"] = []                                    # his first look doesn't show the unit: then the card alone is gone
    got, = his_rounds(rows, [act("buy", 2, name="Vi", slot=0, cost=5)], game)
    assert got["world"].shops[0] == [None, ("Jax", 2), None, None, None] and got["steps"] == []


def test_a_purchase_read_just_after_the_reroll_was_from_the_shop_before(game):
    rows = [row(1), row(3, gold=18, shop_slots=["Zac"] + [None] * 4, shop_prices=[1] + [None] * 4), row(4, gold=13, bench=[unit("Vi")], shop_slots=["Zac"] + [None] * 4)]
    got, = his_rounds(rows, [act("reroll", 3), act("buy", 4, name="Vi", slot=0, cost=5)], game)
    assert sorted((s["frame"], s["shop"], s["key"][0]) for s in got["steps"]) == [(3, 0, "buy"), (3, 0, "reroll")]       # done in the first shop
    r, missed = replay(got, game)
    assert missed == [] and r.row["gold"] == 13


def test_a_free_reroll_costs_nothing(game):
    got, = his_rounds([row(1, free_rerolls=None), row(3)], [act("reroll", 3, free=True)], game)
    r, missed = replay(got, game)
    assert missed == [] and r.row["gold"] == 20 and got["start"]["free_rerolls"] == 1


def test_the_shop_of_the_round_before_is_not_mixed_in(game):
    old, new = ["Zac", "Bard", "Olaf", "Sett", "Zoe"], ["Vi", "Jax", None, "Annie", "Jinx"]
    rows = [row(1, shop_slots=old, shop_prices=[1] * 5), row(2, shop_slots=new, shop_prices=[5, 2, None, 2, 3]), row(3, shop_slots=new, shop_prices=[5, 2, None, 2, 3])]
    got, = his_rounds(rows, [], game)
    assert [c and c[0] for c in got["world"].shops[0]] == new


def test_a_misread_card_starts_no_new_shop(game):
    a, b = ["Zac", "Bard", "Olaf", "Sett", "Zoe"], ["Zac", "Bard", None, "Zed", None]
    got, = his_rounds([row(1, shop_slots=a, shop_prices=[1] * 5), row(2, shop_slots=b, shop_prices=[1] * 5)], [], game)
    assert [c and c[0] for c in got["world"].shops[0]] == a


def test_a_card_nobody_saw_takes_its_slot_in_a_full_shop(game):
    cards = dict(shop_slots=["Zac", "Bard", "Olaf", "Sett", "Zoe"], shop_prices=[1] * 5)
    got, = his_rounds([row(1, **cards), row(2, gold=15, bench=[unit("Vi")], **cards)], [act("buy", 2, name="Vi", slot=2, cost=5)], game)
    r, missed = replay(got, game)
    assert missed == [] and r.row["shop_slots"] == ["Zac", "Bard", None, "Sett", "Zoe"]


def test_what_needed_a_sale_read_a_moment_later_waits_for_it(game):
    full = [unit(n, slot=i) for i, n in enumerate(["Jax", "Sett", "Zoe", "Annie", "Jinx", "Nasus", "Neeko", "Lillia", "Kennen"])]
    end = row(4, gold=16, bench=[*full[1:], unit("Vi")], shop_slots=[None, "Jax", None, None, None])
    got, = his_rounds([row(1, bench=full), end], [act("buy", 2, name="Vi", slot=0, cost=5), act("sell", 3, name="Jax", star=1, value=1)], game)
    r, missed = replay(got, game)
    assert missed == [] and compare(r.row, got["last"])["units"]


def test_waiting_ends(game):
    acts = [act("sell", 2, name="Zac", star=1, value=1), act("gain", 60, name="Zac")]
    got, = his_rounds([row(1), row(70)], acts, game)
    r, missed = replay(got, game)
    assert missed == [("sell", "Zac", 1)] and len(r.row["bench"]) == 1


def test_a_row_with_a_unit_in_his_hand_is_no_start_and_no_end(game):
    # the sell panel shows while he holds one, and the unit he holds is on no bench slot (11q1c-qgT18/game_00 1269: Kennen)
    panel = dict(shop_visible=True, shop_slots=[None] * 5, shop_prices=[None] * 5)
    kennen = [unit("Kennen", slot=6)]
    rows = [row(1, **panel), row(2, bench=kennen), row(3, bench=kennen), row(4, **panel)]
    got, = his_rounds(rows, [], game)
    assert (got["start"]["frame"], got["last"]["frame"]) == (2, 3)
    assert his_rounds([row(1, **panel)], [], game)[0]["start"]["frame"] == 1                  # nothing better in that round


def test_a_round_starts_and_ends_on_a_board_two_pictures_agree_on(game):
    """v2953440803/game_06 31381: one picture through the augment cards read Gragas as Kennen."""
    vi, jax = {"bench": [unit("Vi")]}, {"bench": [unit("Jax")]}
    got, = his_rounds([row(1, **jax), row(2, **vi), row(3, **vi), row(4, **vi), row(5, **jax)], [], game)
    assert (got["start"]["frame"], got["last"]["frame"]) == (2, 4)
    got, = his_rounds([row(1, **jax), row(2, **vi)], [], game)                                 # no two agree: first and last as before
    assert (got["start"]["frame"], got["last"]["frame"]) == (1, 2)


def test_a_board_behind_the_augment_cards_is_no_start(game):
    vi, jax = {"bench": [unit("Vi")]}, {"bench": [unit("Jax")], "choice": {"kind": "augment"}}
    got, = his_rounds([row(1, **jax), row(2, **jax), row(3, **vi), row(4, **vi)], [], game)
    assert got["start"]["frame"] == 3


def test_a_picture_that_stood_for_two_seconds_needs_no_second_one(game):
    vi, jax = {"bench": [unit("Vi")]}, {"bench": [unit("Jax")]}
    got, = his_rounds([row(1, **jax), row(5, **vi), row(6, **vi)], [], game)
    assert got["start"]["frame"] == 1


def test_a_purchase_without_a_card_never_takes_the_place_of_one_he_buys(game):
    """11q1c-qgT18/game_00 3805: Yuumi's card overwritten by a later "purchase" the shop never held."""
    cards = {"shop_slots": ["Vi", "Jax", "Zoe", "Bard", "Lux"], "shop_prices": [5, 2, 1, 3, 2]}
    rows = [row(1, **cards), row(5, **cards), row(9, **cards)]
    got, = his_rounds(rows, [act("buy", 5, name="Vi", cost=5), act("buy", 9, name="Taliyah", cost=5)], game)
    assert "Vi" in [c[0] for c in got["world"].shops[0]]
    assert ("buy", "Vi") not in replay(got, game)[1]


def test_what_the_game_puts_on_the_board_is_not_compared():
    a = {**row(1), "board": [unit("Vi", hex=[0, 1])]}
    idol = load_game_data("TFTSet19").extra_units
    assert "Infernal Idol" in idol
    b = {**a, "board": [*a["board"], unit("Infernal Idol", hex=[0, 3])]}
    got, = his_rounds([a, {**a, "frame": 5}, {**b, "frame": 9}, {**b, "frame": 14}], [], load_game_data("TFTSet19"))
    c = compare(replay(got, load_game_data("TFTSet19"))[0].row, got["last"])
    assert c["board"] and c["units"]


def _held(*items):
    return {"board": [unit("Vi", 1, list(items), hex=[0, 1])], "bench": [], "level": 4, "gold": 1}


def test_what_thiefs_gloves_deal_is_not_his_choice():
    assert compare(_held("Thief's Gloves", "Red Buff", "Void Staff"), _held("Thief's Gloves", "Blue Buff", "Giant Slayer"))["items"]
    assert not compare(_held("Thief's Gloves"), _held("Red Buff"))["items"]


def test_an_icon_that_could_not_be_read_can_be_any_item():
    assert compare(_held("Red Buff", None), _held("Red Buff", "Void Staff"))["items"]
    assert compare(_held("Red Buff", "Void Staff"), _held("Red Buff", None))["items"]
    assert not compare(_held("Red Buff", None), _held("Red Buff", "Void Staff", "Blue Buff"))["items"]
    assert not compare(_held("Red Buff", None), _held("Blue Buff"))["items"]


def test_a_round_ends_on_a_picture_whose_items_another_agrees_on(game):
    on, off = {"board": [unit("Vi", 1, ["Red Buff"], hex=[0, 1])]}, {"board": [unit("Vi", hex=[0, 1])]}
    got, = his_rounds([row(1, **on), row(2, **on), row(3, **on), row(4, **off)], [], game)
    assert got["last"]["frame"] == 3


def test_an_item_counts_from_when_it_is_on_the_unit(game):
    """It leaves the column when he picks it up and lands a second or two later: the round can end in between."""
    a, b = {"board": [unit("Vi", hex=[0, 1])], "bench_items": ["Red Buff"]}, {"board": [unit("Vi", hex=[0, 1])]}
    got, = his_rounds([row(1, **a), row(2, **a), row(6, **b), row(7, **b)], [act("equip", 6, item="Red Buff", name="Vi", unit_frame=9)], game)
    assert compare(replay(got, game)[0].row, got["last"])["items"]


def test_an_item_moved_from_one_unit_to_another(game):
    a = {"board": [unit("Vi", 1, ["Red Buff"], hex=[0, 1]), unit("Jax", hex=[0, 2])]}
    b = {"board": [unit("Vi", hex=[0, 1]), unit("Jax", 1, ["Red Buff"], hex=[0, 2])]}
    got, = his_rounds([row(1, **a), row(2, **a), row(6, **b), row(7, **b)], [act("equip", 6, item="Red Buff", name="Jax", from_unit="Vi")], game)
    assert compare(replay(got, game)[0].row, got["last"])["items"]


def test_reforged_items_are_gone(game):
    a, b = {"board": [unit("Vi", 1, ["Red Buff"], hex=[0, 1])]}, {"board": [unit("Vi", hex=[0, 1])]}
    got, = his_rounds([row(1, **a), row(2, **a), row(6, **b), row(7, **b)], [act("unequip", 6, item="Red Buff", name="Vi", via="reforged")], game)
    r, missed = replay(got, game)
    assert missed == [] and compare(r.row, got["last"])["items"] and "Red Buff" not in r.row["bench_items"]


def test_an_unreadable_icon_is_read_from_the_pictures_after(game):
    a, b = {"board": [unit("Vi", 1, ["Red Buff", None], hex=[0, 1])]}, {"board": [unit("Vi", 1, ["Red Buff", "Blue Buff"], hex=[0, 1])]}
    got, = his_rounds([row(1, **a), row(2, **a), row(4, **b), row(5, **b)], [], game)
    assert sorted(got["start"]["board"][0]["items"], key=str) == ["Blue Buff", "Red Buff"]
    got, = his_rounds([row(1, **a), row(2, **a), row(6, **b), row(7, **b)], [act("equip", 5, item="Blue Buff", name="Vi")], game)
    assert got["start"]["board"][0]["items"] == ["Red Buff", None]      # he put something on: it may be that


def test_an_item_that_came_onto_a_unit_from_nowhere_is_given(game):
    """v2948418081/game_04 21966: a Bias Selector's item, never in the column. No choice the model could make."""
    a, b = {"board": [unit("Vi", hex=[0, 1])]}, {"board": [unit("Vi", 1, ["Red Buff"], hex=[0, 1])]}
    got, = his_rounds([row(1, **a), row(2, **a), row(6, **b), row(7, **b)],
                      [act("equip", 6, item="Red Buff", name="Vi", confirmed=False, check="no_drop")], game)
    assert [s.get("give") for s in got["steps"]] == [{"on": ("Red Buff", "Vi")}]
    assert compare(replay(got, game)[0].row, got["last"])["items"]


@pytest.mark.parametrize("kind", ["sell", "vanished"])
def test_the_copy_on_the_board_is_the_one_sold(game, kind):
    """v2968040497/game_01 7568: one Kennen fights, one sits on the bench, and the one on the board goes."""
    a = {"board": [unit("Vi", hex=[0, 1])], "bench": [unit("Vi", slot=2)]}
    b = {"board": [], "bench": [unit("Vi", slot=2)], "gold": 11 if kind == "sell" else 10}
    got, = his_rounds([row(1, **a), row(2, **a), row(6, **b), row(7, **b)], [act(kind, 6, name="Vi", star=1, **{"from": ["h", 0, 1]})], game)
    r, missed = replay(got, game)
    assert missed == [] and compare(r.row, got["last"])["board"]


def test_the_shine_of_a_radiant_item_is_not_compared(game):
    """nkFgoUAcU-w/game_06 31690: one Warmog's Armor read Radiant and normal in turn."""
    a, b = {"board": [unit("Vi", 1, ["Radiant Warmog's Armor"], hex=[0, 1])]}, {"board": [unit("Vi", 1, ["Warmog's Armor"], hex=[0, 1])]}
    got, = his_rounds([row(1, **a), row(2, **a), row(6, **b), row(7, **b)], [], game)
    assert compare(replay(got, game)[0].row, got["last"])["items"]


# --- a round goes on to the start of the next one (Hamza, 2026-12-28)

def two_rounds(next_board, **kw):
    """Round 3-2: planning until frame 3, a fight until 9; round 3-3 begins at 10, his board is seen from 12."""
    rows = [row(1, bench_items=["Red Buff"], board=[unit("Vi", hex=[0, 1])]), row(3, bench_items=["Red Buff"], board=[unit("Vi", hex=[0, 1])]),
            row(6, planning=False, bench_items=["Red Buff"], board=[unit("Vi", hex=[0, 1])]), row(9, planning=False, board=[unit("Vi", hex=[0, 1])])]
    return rows + [row(10, round_num=3, planning=False, board=[unit("Vi", hex=[0, 1])]), row(12, round_num=3, board=next_board, **kw), row(14, round_num=3, board=next_board, **kw)]


def test_an_item_put_on_in_the_fight_counts_for_that_round(game):
    from src.models.next_action.replay import leads_on
    acts = [act("equip", 8, item="Red Buff", name="Vi", unit_frame=12)]          # it left the column in the fight; the unit shows it in the next planning
    a, b = his_rounds(two_rounds([unit("Vi", 1, ["Red Buff"], hex=[0, 1])]), acts, game)
    assert [s["key"] for s in a["steps"] if "key" in s] == [("equip", "Red Buff", "Vi")] and not [s for s in b["steps"] if "key" in s]
    r, missed = replay(a, game, until=float("inf"))
    assert missed == [] and r.row["board"][0]["items"] == ["Red Buff"]
    assert replay(a, game)[0].row["board"][0]["items"] == []                     # not yet at the end of planning
    assert leads_on(a, game) == {"board": True, "units": True, "items": True, "level": True}


def test_an_item_only_seen_after_the_next_start_counts_there(game):
    acts = [act("equip", 8, item="Red Buff", name="Vi", unit_frame=14)]          # else it would be in neither round, or the next start would lack it
    a, b = his_rounds(two_rounds([unit("Vi", hex=[0, 1])]), acts, game)
    assert not [s for s in a["steps"] if "key" in s] and [s["key"] for s in b["steps"] if "key" in s] == [("equip", "Red Buff", "Vi")]


def test_what_he_does_before_his_board_is_seen_is_the_new_rounds(game):
    from src.models.next_action.replay import leads_on
    acts = [act("gain", 10, name="Bard"), act("buy", 11, name="Jax", cost=2), act("sell", 11, name="Vi", star=1, value=5, **{"from": "h01"})]
    a, b = his_rounds(two_rounds([], bench=[unit("Bard"), unit("Jax")]), acts, game)
    assert not a["steps"] and a["between"] == [{"unit": ("Bard", 1)}] and sorted(keys(b)) == [("buy", "Jax"), ("sell", "Vi", 1)]
    assert leads_on(a, game)["units"] and leads_on(a, game)["board"]


def test_a_round_that_does_not_lead_to_the_next_start_is_told(game):
    from src.models.next_action.replay import leads_on
    a, b = his_rounds(two_rounds([unit("Zac", hex=[0, 1])]), [], game)
    assert not leads_on(a, game)["board"] and leads_on(b, game) is None          # nothing after the last one


def test_the_two_xp_of_a_new_round_can_make_the_level(game):
    from src.models.next_action.replay import leads_on
    rows = two_rounds([unit("Vi", hex=[0, 1])], level=5, xp_current=0, xp_needed=20)
    rows = [{**r, "xp_current": 8} if r["round_num"] == 2 else r for r in rows]
    assert leads_on(his_rounds(rows, [], game)[0], game)["level"]
    assert not leads_on(his_rounds(two_rounds([unit("Vi", hex=[0, 1])], level=5), [], game)[0], game)["level"]


def test_a_round_that_was_skipped_leaves_no_next_start(game):
    rows = [{**r, "round_num": 4} if r["round_num"] == 3 else r for r in two_rounds([unit("Vi", hex=[0, 1])])]
    a, _ = his_rounds(rows, [], game)
    assert a["next"] is None and a["between"] == []


def test_a_chest_used_before_any_picture_showed_it_was_handed_out(game):
    """v2948143748/game_00 3-2: a Lucky Item Chest leaves without ever having lain in the column of a round's start."""
    rnd, = his_rounds([row(1), row(3)], [act("use_item", 2, item="Lucky Item Chest", name=None)], game)
    assert replay(rnd, game)[1] == []


def _second_start(first: list, *pictures, acts=(), game=None):
    """The bench at the start of 3-3, after a 3-2 that showed `first`; pictures: (frame, bench)."""
    rows = [row(f, bench=[unit(n, slot=k) for k, n in enumerate(names)], round_num=rd)
            for rd, pics in ((2, [(1, first), (2, first)]), (3, pictures)) for f, names in pics]
    got = his_rounds(rows, list(acts), game)
    assert got[1]["start"]["frame"] == pictures[0][0] and got[0]["next"]["bench"] == got[1]["start"]["bench"]
    return sorted(u["name"] for u in got[1]["start"]["bench"])


def test_a_start_picture_that_hides_a_unit_gives_way_to_one_the_round_before_leads_to(game):
    """11q1c-qgT18/game_04 19259: one of two Galios isn't drawn for five seconds, nobody touched them."""
    assert _second_start(["Vi", "Jax"], (11, ["Vi"]), (12, ["Vi"]), (13, ["Vi", "Jax"]), (14, ["Vi", "Jax"]), game=game) == ["Jax", "Vi"]
    assert _second_start(["Vi"], (11, ["Vi", "Jax"]), (12, ["Vi", "Jax"]), (13, ["Vi"]), (14, ["Vi"]), game=game) == ["Vi"]


def test_the_first_picture_stays_the_start_when_nothing_better_is_seen(game):
    # it agrees itself; no picture agrees; the one that agrees was seen once only
    assert _second_start(["Vi"], (11, ["Vi"]), (12, ["Vi"]), (13, ["Vi", "Jax"]), (14, ["Vi", "Jax"]), (15, ["Vi", "Jax"]), game=game) == ["Vi"]
    assert _second_start(["Zac"], (11, ["Vi"]), (12, ["Vi"]), (13, ["Vi", "Jax"]), (14, ["Vi", "Jax"]), game=game) == ["Vi"]
    assert _second_start(["Vi", "Jax"], (11, ["Vi"]), (12, ["Vi"]), (13, ["Vi", "Jax"]), (14, ["Vi"]), (15, ["Vi"]), game=game) == ["Vi"]


def test_what_he_changed_himself_is_not_the_start(game):
    bought = [act("buy", 13, name="Jax", cost=2)]
    assert _second_start(["Vi", "Jax"], (11, ["Vi"]), (12, ["Vi"]), (13, ["Vi", "Jax"]), (14, ["Vi", "Jax"]), acts=bought, game=game) == ["Vi"]


def test_a_start_picture_without_an_items_icon_gives_way_too(game):
    """v2948143748/game_12 48755: the icon under Olaf's bar is drawn a moment after the round begins."""
    worn, bare = [unit("Vi", 1, ["Red Buff"], hex=[0, 1])], [unit("Vi", 1, [], hex=[0, 1])]
    rows = [row(1, board=worn), row(2, board=worn), *[row(f, board=b, round_num=3) for f, b in ((11, bare), (12, bare), (13, worn), (14, worn))]]
    assert his_rounds(rows, [], game)[1]["start"]["board"] == worn
    off = [act("unequip", 13, item="Red Buff", name="Vi", via="removed")]                      # a picture after his own step says nothing
    rows = [row(1, board=bare), row(2, board=bare), *[row(f, board=b, round_num=3) for f, b in ((11, worn), (12, worn), (13, bare), (14, bare))]]
    assert his_rounds(rows, off, game)[1]["start"]["board"] == worn


def test_a_copy_that_was_never_there_is_not_in_the_start(game):
    """11q1c-qgT18/game_06 26809: Annie merged, and one of the copies is still drawn on the round's first pictures."""
    both, one = [unit("Annie", 2, hex=[3, 5]), unit("Annie", 1, hex=[1, 4])], [unit("Annie", 2, hex=[3, 5])]
    ghost = {"kind": "phantom", "name": "Annie", "star": 1, "from": ["h", 1, 4], "state_frame": 0, "frame": 1, "until": 5, "confirmed": False}
    rows = [row(1, board=both), row(2, board=both), row(3, board=both), row(5, board=one)]
    assert his_rounds(rows, [ghost], game)[0]["start"]["board"] == one
    assert his_rounds(rows, [{**ghost, "until": 1}], game)[0]["start"]["board"] == both


def early(rows, acts, game):
    """The last round, and whether played it gives its last row."""
    got = his_rounds(rows, acts, game)[-1]
    r, missed = replay(got, game)
    c = compare(r.row, got["last"])
    assert missed == [] and c["board"] and c["units"] and c["items"] and c["level"], (missed, c)
    return got


def keys(rnd):
    return [s["key"] for s in rnd["steps"] if "key" in s]


def test_a_purchase_before_his_board_was_seen_is_the_rounds_first_step(game):
    """Hamza, 2026-12-29: the shop shows it, so the round starts before it."""
    empty = {"shop_slots": [None, "Jax", None, None, None], "shop_prices": [None, 2, None, None, None]}
    got = early([row(1, planning=False), row(2, planning=False, gold=15, **empty), row(3, gold=15, bench=[unit("Vi", slot=0)], **empty),
                 row(4, gold=15, bench=[unit("Vi", slot=0)], **empty)], [act("buy", 2, name="Vi", cost=5)], game)
    assert keys(got) == [("buy", "Vi")] and got["start"]["bench"] == [] and got["start"]["gold"] == 20 and got["start"]["shop_slots"][:2] == ["Vi", "Jax"]
    assert got["start"]["frame"] < 2


def test_an_early_purchase_that_made_two_stars_leaves_three_copies(game):
    both = [unit("Vi", 2, ["Red Buff"], hex=[0, 1])]
    got = early([row(1, planning=False), row(3, gold=15, board=both), row(4, gold=15, board=both)], [act("buy", 2, name="Vi", cost=5), act("star_up", 2, name="Vi", star=2)], game)
    assert [(u["name"], u["star"], u["items"]) for u in got["start"]["board"]] == [("Vi", 1, ["Red Buff"])] and [u["star"] for u in got["start"]["bench"]] == [1]


def test_early_moves_sales_xp_items_and_rerolls_are_steps_too(game):
    now = dict(gold=20, level=5, xp_current=2, xp_needed=20, board=[unit("Jax", items=["Red Buff"], hex=[0, 1])], shop_slots=["Zac"] + [None] * 4, shop_prices=[1] + [None] * 4)
    acts = [act("sell", 2, name="Vi", star=1, value=5, **{"from": ["s", 0]}), act("to_board", 3, name="Jax", star=1), act("equip", 3, item="Red Buff", name="Jax"),
            act("buy_xp", 4), act("reroll", 5)]
    got = early([row(1, planning=False, gold=21), row(5, planning=False, **now), row(6, **now), row(7, **now)], acts, game)
    s = got["start"]
    assert keys(got) == [("sell", "Vi", 1), ("to_board", "Jax", 1), ("equip", "Red Buff", "Jax"), ("buy_xp",), ("reroll",)]
    assert (s["level"], s["xp_current"], s["gold"]) == (4, 8, 21) and s["board"] == [] and sorted(u["name"] for u in s["bench"]) == ["Jax", "Vi"] and s["bench_items"] == ["Red Buff"]
    assert got["world"].shops[0][:2] == [("Vi", 5), ("Jax", 2)] and got["world"].shops[1][0] == ("Zac", 1)


def test_an_early_augment_is_a_step(game):
    got = early([row(1, planning=False), row(3, augments=["Magic Roll"]), row(4, augments=["Magic Roll"])], [act("pick_augment", 2, name="Magic Roll", options=["Magic Roll", "Pilfer"])], game)
    assert keys(got) == [("pick", "Magic Roll")] and got["start"]["augments"] == [] and got["world"].choices == [["Magic Roll", "Pilfer"]]


def test_an_early_step_the_first_look_does_not_bear_out_stays_out(game):
    # the unit he is said to have bought isn't there: the round starts with what was seen
    got = early([row(1, planning=False), row(3), row(4)], [act("buy", 2, name="Vi", cost=5)], game)
    assert keys(got) == [] and got["start"]["frame"] == 3
    # only the later of two fits: the round starts between them
    seen = [unit("Jax", slot=0)]
    got = early([row(1, planning=False), row(4, bench=seen), row(5, bench=seen)], [act("buy", 2, name="Vi", cost=5), act("buy", 3, name="Jax", cost=2)], game)
    assert keys(got) == [("buy", "Jax")]


def test_what_came_in_by_itself_before_his_first_look_is_handed_out_once(game):
    seen = [unit("Bard", slot=0), unit("Vi", slot=1)]
    got = early([row(1, planning=False), row(4, bench=seen), row(5, bench=seen)], [act("buy", 2, name="Vi", cost=5), act("gain", 3, name="Bard")], game)
    assert keys(got) == [("buy", "Vi")] and got["start"]["bench"] == [] and got["world"].outside == {0: [{"unit": ("Bard", 1)}]}


def test_the_round_before_leads_to_the_start_before_his_early_steps(game):
    from src.models.next_action.replay import leads_on
    acts = [act("buy", 11, name="Jax", cost=2), act("to_board", 11.5, name="Jax", star=1)]
    a, b = his_rounds(two_rounds([unit("Vi", hex=[0, 1]), unit("Jax", hex=[0, 2])]), acts, game)
    assert keys(b) == [("buy", "Jax"), ("to_board", "Jax", 1)] and a["between"] == []
    assert [u["name"] for u in a["next"]["board"]] == ["Vi"] and a["next"]["bench"] == []


def test_the_copies_an_early_purchase_merged_stand_where_they_stood(game):
    """9UQXNhcp0Xc/game_13 58637: the two star Kai'Sa on the board was there before; the new one came from the bench."""
    old = unit("Vi", 2, ["Red Buff"], hex=[0, 1])
    rows = [row(1, planning=False), row(3, gold=15, board=[old], bench=[unit("Vi", 2, slot=1)]), row(4, gold=15, board=[old], bench=[unit("Vi", 2, slot=1)])]
    acts = [act("buy", 2, name="Vi", cost=5), act("star_up", 2, name="Vi", star=2, to=["s", 1], **{"from": [["s", 1], ["s", 3]]})]
    s = early(rows, acts, game)["start"]
    assert [(u["star"], u["items"]) for u in s["board"]] == [(2, ["Red Buff"])] and [u["star"] for u in s["bench"]] == [1, 1]
    # v2968286197/game_00 3870: both others stood on the board
    rows = [row(1, planning=False), row(3, gold=15, board=[unit("Vi", 2, hex=[0, 3])]), row(4, gold=15, board=[unit("Vi", 2, hex=[0, 3])])]
    acts = [act("buy", 2, name="Vi", cost=5), act("star_up", 2, name="Vi", star=2, to=["h", 0, 3], **{"from": [["h", 0, 3], ["h", 1, 2]]})]
    s = early(rows, acts, game)["start"]
    assert [u["star"] for u in s["board"]] == [1, 1] and s["bench"] == []


def test_where_the_picture_leaves_it_open_the_round_before_says_how_his_early_steps_began(game):
    # a unit sold early took its item back to the column: only the round before still knows it wore one
    worn = [unit("Vi", 1, ["Red Buff"], hex=[0, 1]), unit("Jax", hex=[0, 2])]
    rows = [row(1, board=worn), row(3, board=worn), row(9, planning=False, board=worn),
            row(10, round_num=3, planning=False, board=worn), *[row(f, round_num=3, gold=25, board=worn[1:], bench_items=["Red Buff"]) for f in (12, 14)]]
    a, b = his_rounds(rows, [act("sell", 11, name="Vi", star=1, value=5, **{"from": ["h", 0, 1]})], game)
    assert [(u["name"], u["items"]) for u in sorted(b["start"]["board"], key=lambda u: u["name"])] == [("Jax", []), ("Vi", ["Red Buff"])]
    assert b["start"]["bench_items"] == [] and keys(b) == [("sell", "Vi", 1)]
    from src.models.next_action.replay import leads_on
    assert leads_on(a, game) == {"board": True, "units": True, "items": True, "level": True}


def test_taking_back_gloves_leaves_what_they_dealt_alone(game):
    now = [unit("Vi", 1, ["Thief's Gloves", "Last Whisper", "Quicksilver"], hex=[0, 1])]
    rows = [row(1, planning=False), row(3, board=now), row(4, board=now)]
    s = early(rows, [act("equip", 2, item="Sparring Gloves", name="Vi")], game)["start"]
    assert s["board"][0]["items"] == ["Sparring Gloves"] and s["bench_items"] == ["Sparring Gloves"]


def test_a_gift_in_the_same_moment_as_an_early_purchase_does_not_keep_it_out(game):
    seen = [unit("Bard", slot=0), unit("Vi", slot=1)]
    got = early([row(1, planning=False), row(4, bench=seen), row(5, bench=seen)], [act("gain", 2, name="Bard"), act("buy", 2, name="Vi", cost=5)], game)
    assert keys(got) == [("buy", "Vi")] and got["start"]["bench"] == []


def test_an_early_pick_the_row_shows_under_another_name_or_not_yet_is_a_step_too(game):
    """11q1c-qgT18/game_00 3-2: "The Trait Tree+" was picked, the row's icon says "The Trait Tree"; v2951624825/game_00 5-1: the item isn't in the column yet."""
    got = early([row(1, planning=False), row(3, augments=["Pilfer", "The Trait Tree"]), row(4, augments=["Pilfer", "The Trait Tree"])],
                [act("pick_augment", 2, name="The Trait Tree+", options=[])], game)
    assert keys(got) == [("pick", "The Trait Tree+")] and got["start"]["augments"] == ["Pilfer"]
    got = early([row(1, planning=False), row(3), row(4)], [act("pick_item", 2, name="Sparring Gloves", options=["Sparring Gloves"])], game)
    assert keys(got) == [("pick", "Sparring Gloves")] and got["start"]["bench_items"] == []


def test_a_move_dated_just_after_the_picture_that_shows_it_is_an_early_step(game):
    """v2949270678/game_05 18821: Samira stands on the board on the first picture, the move there is dated half a second later."""
    seen = [unit("Vi", hex=[3, 1])]
    got = early([row(1, planning=False), row(4, board=seen), row(5, board=seen), row(6, board=seen)],
                [act("buy", 2, name="Vi", cost=5), act("to_board", 4.5, name="Vi", star=1)], game)
    assert keys(got) == [("buy", "Vi"), ("to_board", "Vi", 1)] and got["start"]["bench"] == [] and got["start"]["board"] == []


def test_an_early_pick_already_on_a_unit_with_no_step_for_it_stays_out(game):
    """v2960828999/game_04 6-1: the picked Adaptive Helm is on Illaoi in the first picture, how it got there wasn't read."""
    seen = [unit("Vi", 1, ["Adaptive Helm"], hex=[0, 1])]
    got = early([row(1, planning=False), row(3, board=seen), row(4, board=seen)], [act("pick_item", 2, name="Adaptive Helm", options=[])], game)
    assert keys(got) == [] and got["start"]["bench_items"] == []


def test_the_gold_before_his_early_steps_is_one_the_screen_showed(game):
    """v2948143748/game_04 16595: the unit is seen while the gold hasn't fallen yet; v2949270678/game_05 4-2: the augment paid gold."""
    vi = [unit("Vi", slot=0)]
    rows = [row(1, planning=False, gold=29), row(3, gold=29, bench=vi), row(4, gold=24, bench=vi), row(5, gold=24, bench=vi)]
    assert his_rounds(rows, [act("buy", 3, name="Vi", cost=5, state_frame=2)], game)[0]["start"]["gold"] == 29
    rows = [row(1, planning=False, gold=29), row(2, planning=False, gold=24), row(3, gold=24, bench=vi), row(4, gold=24, bench=vi)]       # it had fallen before the unit was seen
    assert his_rounds(rows, [act("buy", 3, name="Vi", cost=5, state_frame=2)], game)[0]["start"]["gold"] == 29
    rows = [row(1, planning=False, gold=50), row(3, gold=63, augments=["Gain 13 Gold"]), row(4, gold=63, augments=["Gain 13 Gold"])]
    assert his_rounds(rows, [act("pick_augment", 3, name="Gain 13 Gold", options=[], state_frame=1)], game)[0]["start"]["gold"] == 50


def test_a_sale_off_the_board_needs_no_step_to_the_bench_when_he_took_it_there(game):
    # 11q1c-qgT18/game_04 at 5-1: the copy sold stood on the board a moment ago, and he had carried it to the bench himself
    two = {"board": [unit("Jax", hex=[0, 1])], "bench": [unit("Jax", slot=3)]}
    left = {"bench": [unit("Jax", slot=3)], "gold": 22}
    rows = [row(1, **two), row(2, **two), row(4, **left), row(5, **left)]
    acts = [act("to_bench", 3, name="Jax", star=1), act("sell", 4, name="Jax", star=1, value=2, **{"from": ["h", 0, 1]})]
    got, = his_rounds(rows, acts, game)
    r, missed = replay(got, game)
    assert missed == [] and compare(r.row, got["last"])["units"] and compare(r.row, got["last"])["board"]
    assert keys(got) == [("to_bench", "Jax", 1), ("sell", "Jax", 1)]


def test_a_round_starts_from_the_picture_put_right(game):
    from src.models.next_action.replay import leads_on
    # the first look reads his Vi as Jax: neither this round nor the one before is wrong for it
    vi, jax = [unit("Vi", hex=[0, 1])], [unit("Jax", hex=[0, 1])]
    rows = [row(1, board=vi), row(2, board=vi), row(11, round_num=3, board=jax), row(12, round_num=3, board=jax), row(13, round_num=3, board=vi), row(14, round_num=3, board=vi)]
    wrong = {"kind": "misread", "frame": 11, "until": 13, "was": [["Jax", 1, ["h", 0, 1]]], "is": [["Vi", 1, ["h", 0, 1]]], "confirmed": False, "state_frame": 11}
    a, b = his_rounds(rows, [wrong], game)
    assert [u["name"] for u in b["start"]["board"]] == ["Vi"] and leads_on(a, game)["units"] and leads_on(a, game)["board"]


def test_the_picture_as_read_counts_when_the_round_before_leads_to_it(game):
    # v2952394183/game_05 at 4-7: the reader settled on another unit than was there
    from src.models.next_action.replay import leads_on
    vi = [unit("Vi", hex=[0, 1])]
    rows = [row(1, board=vi), row(2, board=vi), *(row(f, round_num=3, board=vi) for f in (11, 12, 13, 14))]
    wrong = {"kind": "misread", "frame": 11, "until": 15, "was": [["Vi", 1, ["h", 0, 1]]], "is": [["Jax", 1, ["h", 0, 1]]], "confirmed": False, "state_frame": 11}
    a, b = his_rounds(rows, [wrong], game)
    assert [u["name"] for u in b["start"]["board"]] == ["Vi"] and leads_on(a, game)["units"]
