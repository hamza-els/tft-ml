"""
Purchases (src/state/events.py), items over time (src/state/items.py) and the
2026-11-24 cleaning rules that use them (src/state/units.py).

Usage:
    python -m pytest tests/test_state/test_events.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state.events import purchases, read_shops
from src.state.game_data import load_game_data
from src.state.units import clean_units

GD = load_game_data()
SHOP = ["Akali", "Camille", "Karma", "Kobuko", "Leona"]       # 1-costs


def _shop_rows(shops, golds):
    return [{"frame": i, "shop_visible": True, "shop_slots": s, "gold": g} for i, (s, g) in enumerate(zip(shops, golds))]


def test_purchase_found_when_a_card_empties_and_gold_drops():
    bought = SHOP[:1] + [None] + SHOP[2:]
    rows = _shop_rows([SHOP, bought, bought], [10, 9, 9])
    p = purchases(rows, GD)
    assert [(x["name"], x["slot"], x["confirmed"]) for x in p] == [("Camille", 1, True)]


def test_reroll_sell_panel_and_flicker_are_not_purchases():
    other = ["Vi", "Lux", "Sett", "Ahri", "Taric"]
    assert purchases(_shop_rows([SHOP, other, other], [10, 8, 8]), GD) == []                 # reroll
    assert purchases(_shop_rows([SHOP, [None] * 5, SHOP], [10, 10, 10]), GD) == []            # sell panel
    flick = SHOP[:1] + [None] + SHOP[2:]
    assert purchases(_shop_rows([SHOP, flick, SHOP], [10, 10, 10]), GD) == []                  # back next frame
    assert purchases(_shop_rows([SHOP, flick, flick], [10, 10, 10]), GD) == []                 # no gold spent


def test_empty_slot_of_a_new_shop_is_no_purchase():
    # 4U1ElMhf6m8/game_00 2479: the last card, unbought, rolled away for free; the new shop has a special
    # card (read as empty) in its slot
    left = [None, None, None, None, "Leona"]
    new = ["Vi", "Lux", "Sett", "Ahri", None]
    assert purchases(_shop_rows([left, new, new], [10, 10, 10]), GD) == []
    assert purchases(_shop_rows([left, new, new], [10, 8, 8]), GD) == []


def test_purchase_and_a_sale_at_the_same_moment():
    # ev6dfSvJuJ8/game_04 21940: Rengar (3) bought as a unit sold for 2: gold down 1, the card gone for good
    shop = ["Azir"] + SHOP[1:]
    gone = [None] + SHOP[1:]
    p = purchases(_shop_rows([shop, gone, gone, gone, gone], [10, 9, 9, 9, 9]), GD)
    assert [(x["name"], x["confirmed"]) for x in p] == [("Azir", False)]
    # back later in the same shop: it was covered
    assert purchases(_shop_rows([shop, gone, gone, gone, shop], [10, 9, 9, 9, 9]), GD) == []


def _u(at, name, p=0.95, star=1, items=(), **kw):
    return {"at": at, "name": name, "p": p, "star": star, "items": list(items), **kw}


def test_bought_unit_placed_on_the_leftmost_empty_bench_slot():
    rows = [{"frame": i * 2, "units_raw": [_u("s0", "Vi")]} for i in range(4)]
    bought = [[], ["Camille"], [], []]
    out, stats = clean_units(rows, [None] * 4, GD, [(2, 2)] * 4, bought=bought)
    assert [u["name"] for u in out[1]["bench"]] == ["Vi", "Camille"] and out[1]["bench"][1]["slot"] == 1
    assert stats["bought_filled"] >= 1


def test_bought_unit_is_not_placed_on_a_slot_under_a_tooltip_or_on_an_anvil():
    """v2953440803/game_02 at 4-3: Annie's slot under the tooltip got the Mordekaiser bought meanwhile, and she was gone."""
    none, vi, lux = ["_none", 0.8], ["Vi", 0.95], ["Lux", 0.95]
    open_ = [vi, lux, ["Component Anvil", 0.94]] + [none] * 6
    hidden = [vi, None, None, None] + [none] * 5
    rows = [{"frame": i * 2, "units_raw": [_u("s0", "Vi"), _u("s1", "Lux")], "bench_slots": open_} for i in range(3)] + [
            {"frame": 6 + i * 2, "units_raw": [_u("s0", "Vi")], "bench_slots": hidden} for i in range(3)]
    out, _ = clean_units(rows, [None] * 6, GD, [(2, 2)] * 6, bought=[[]] * 3 + [["Camille"], [], []])
    assert [(u["name"], u["slot"]) for u in out[4]["bench"]] == [("Vi", 0), ("Lux", 1), ("Camille", 3)]


def test_the_third_copy_bought_under_a_tooltip_is_not_placed():
    """v2949270678/game_09 at 3-1: both other Neekos were under the tooltip on the row before they all merged,
    and the merged one glows (read as someone else)."""
    none, vi, cam = ["_none", 0.8], ["Vi", 0.95], ["Camille", 0.95]
    two = [_u("s0", "Vi"), _u("s1", "Camille"), _u("s2", "Camille")]
    rows = [{"frame": i * 2, "units_raw": two, "bench_slots": [vi, cam, cam] + [none] * 6} for i in range(3)] + [
            {"frame": 6, "units_raw": [_u("s0", "Vi"), {"at": "s1", "covered": True}, {"at": "s2", "covered": True}],
             "bench_slots": [vi, None, None, None] + [none] * 5}] + [
            {"frame": 8 + i * 2, "units_raw": [_u("s0", "Vi"), _u("h02", "Ekko", p=0.3, star=2)], "bench_slots": [vi] + [none] * 8} for i in range(3)]
    _, stats = clean_units(rows, [None] * 7, GD, [(2, 2)] * 7, bought=[[]] * 4 + [["Camille"], [], []])
    assert stats["bought_filled"] == 0


def test_bought_unit_misread_on_the_bench_takes_its_name():
    rows = [{"frame": 0, "units_raw": [_u("s0", "Vi")]},
            {"frame": 2, "units_raw": [_u("s0", "Vi"), _u("s1", "Lux", p=0.6, alt=[["Camille", 0.3]])]}]
    out, stats = clean_units(rows, [None] * 2, GD, [(2, 2)] * 2, bought=[[], ["Camille"]])
    assert [u["name"] for u in out[1]["bench"]] == ["Vi", "Camille"] and stats["bought_renamed"] == 1


def test_standing_loose_unit_kept_without_the_counter_but_not_while_dragging():
    rows = [{"frame": i * 2, "units_raw": [_u("h00", "Vi"), _u("h36", "Sett", loose=True)]} for i in range(3)]
    out, _ = clean_units(rows, [None] * 3, GD, [(2, 2)] * 3)
    assert len(out[1]["board"]) == 2
    for r in rows:
        r.update(shop_visible=True, shop_slots=[None] * 5)          # the sell panel: a unit is held
    out, _ = clean_units(rows, [None] * 3, GD, [(2, 2)] * 3)
    assert [u["name"] for u in out[1]["board"]] == ["Vi"]


def test_stretch_carries_across_combat_when_the_bench_is_unchanged(monkeypatch):
    # off by default (it made held-out crops worse); the rule itself still works when switched on
    import src.state.units as U
    monkeypatch.setattr(U, "ACROSS_COMBAT", True)
    vi, sett = _u("h00", "Vi"), _u("h01", "Sett", p=0.92)
    boards = [[vi, sett]] * 3 + [[vi]] * 3          # Sett's bar hidden after the fight, round 2-3
    rows = [{"frame": i * 2, "units_raw": b + [_u("s0", "Lux")]} for i, b in enumerate(boards)]
    out, _ = clean_units(rows, [None] * 6, GD, [(2, 2)] * 3 + [(2, 3)] * 3, gold=[10] * 3 + [15] * 3)
    assert [len(o["board"]) for o in out] == [2] * 6


def test_item_kept_when_nothing_came_back_to_the_column_and_removal_seen_when_it_did():
    ie = ["Infinity Edge", "Bloodthirster"]
    rows = [{"frame": i * 2, "bench_items": [], "units_raw": [_u("h00", "Vi", items=ie if i < 3 else ie[:1])]}
            for i in range(5)]
    out, stats = clean_units(rows, [None] * 5, GD, [(2, 2)] * 5)
    assert out[3]["board"][0]["items"] == ie and out[3]["board"][0].get("items_kept")
    for r in rows[3:]:
        r["bench_items"] = ["Bloodthirster"]                          # removed: back in the column
    out, stats = clean_units(rows, [None] * 5, GD, [(2, 2)] * 5)
    assert out[3]["board"][0]["items"] == ie[:1]
    assert any(e["kind"] == "removed" for o in out for e in o.get("item_events", []))


def test_two_components_becoming_an_item_is_a_combine():
    rows = [{"frame": i * 2, "bench_items": [], "units_raw": [_u("h00", "Vi", items=["B.F. Sword"] if i < 2 else ["Infinity Edge"])]}
            for i in range(4)]
    out, stats = clean_units(rows, [None] * 4, GD, [(2, 2)] * 4)
    assert stats["item_combine"] == 1 and out[2]["board"][0]["items"] == ["Infinity Edge"]


def test_card_misread_as_it_is_bought_keeps_its_name():
    # 4U1ElMhf6m8/game_04 19787: Maokai's card under the cursor read as Akali on the last frame before it left
    from src.state.events import purchases
    shop = ["Master Yi", "Lux", "Cassiopeia", "Maokai", "Sivir"]
    misread = ["Master Yi", "Lux", "Cassiopeia", "Akali", "Sivir"]
    left = ["Master Yi", "Lux", "Cassiopeia", None, "Sivir"]
    rows = [{"frame": 10 + i, "shop_visible": True, "shop_slots": s, "gold": g} for i, (s, g) in enumerate(
        [(shop, 20), (shop, 20), (misread, 20), (left, 20 - GD.cost("Maokai")), (left, 20 - GD.cost("Maokai"))])]
    assert [(p["name"], p["slot"], p["confirmed"]) for p in purchases(rows, GD)] == [("Maokai", 3, True)]


# --- what each slot holds (src/vision/shop_cards.py: shop_kinds, shop_prices) -------------------

def _kind_rows(shops, kinds, golds, prices=None):
    letter = {"c": "champion", "w": "special", "e": "empty", ".": None}
    rows = _shop_rows(shops, golds)
    for i, r in enumerate(rows):
        r["shop_kinds"] = [letter[x] for x in kinds[i]]
        r["shop_prices"] = list(prices[i]) if prices else [None] * 5
    return rows


def test_last_card_of_a_shop_is_a_purchase_when_the_slots_read_empty():
    # kLX5YxRApcc/game_02 13678: four slots bought out, then the fifth: all five empty is a shop, not the sell panel
    one = [None, None, "Karma", None, None]
    rows = _kind_rows([one, one, [None] * 5, [None] * 5], ["eecee", "eecee", "eeeee", "eeeee"], [10, 10, 9, 9])
    assert [(x["name"], x["slot"], x["confirmed"]) for x in purchases(rows, GD)] == [("Karma", 2, True)]
    # the sell panel shows none of the five
    held = _kind_rows([one, one, [None] * 5, [None] * 5], ["eecee", "eecee", ".....", "....."], [10, 10, 9, 9])
    assert purchases(held, GD) == []


def test_covered_card_is_not_bought_unless_its_slot_reads_empty():
    gone = SHOP[:1] + [None] + SHOP[2:]
    shops, golds = [SHOP, gone, gone, gone, gone, gone], [10, 9, 9, 9, 9, 9]
    assert purchases(_kind_rows(shops, ["ccccc"] + ["c.ccc"] * 5, golds), GD) == []           # under the cursor
    assert purchases(_kind_rows(shops, ["ccccc"] * 6, golds), GD) == []                       # its name unread
    assert [x["name"] for x in purchases(_kind_rows(shops, ["ccccc"] + ["ceccc"] * 5, golds), GD)] == ["Camille"]


def test_wisp_whose_name_reads_as_a_champion_is_no_champion_card():
    # "Tremors" as Teemo, "Resistant" as Tristana
    shop = SHOP[:4] + ["Teemo"]
    rows = _kind_rows([shop] * 3, ["ccccw"] * 3, [10] * 3)
    assert [s[4] for s in read_shops(rows)] == [None] * 3
    assert read_shops(rows)[0][:4] == SHOP[:4]


def test_rows_without_slot_kinds_read_as_before():
    rows = _shop_rows([SHOP, [None] * 5, SHOP], [10, 10, 10])
    assert read_shops(rows) == [SHOP, None, SHOP]


def test_slot_read_empty_is_a_purchase_whatever_the_gold_reads():
    # only a purchase empties a slot (a new shop comes full): a unit sold at the same moment hides the price
    gone = SHOP[:1] + [None] + SHOP[2:]
    p = purchases(_kind_rows([SHOP, gone, gone], ["ccccc", "ceccc", "ceccc"], [10, 12, 12]), GD)
    assert [(x["name"], x["seen"], x["confirmed"]) for x in p] == [("Camille", True, False)]
    # bought, then a new shop on the very next reading that starts with the same name in that slot
    new = ["Vi", "Camille", "Sett", "Ahri", "Taric"]
    p = purchases(_kind_rows([SHOP, gone, new, new], ["ccccc", "ceccc", "ccccc", "ccccc"], [10, 9, 7, 7]), GD)
    assert [(x["name"], x["row"]) for x in p] == [("Camille", 1)]
