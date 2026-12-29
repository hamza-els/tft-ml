"""One round played by rules (src/models/next_action/simulator.py)."""
import pytest

from src.models.next_action.simulator import Round, World
from src.state.game_data import load_game_data


@pytest.fixture(scope="module")
def game():
    return load_game_data("TFTSet19")


def unit(name, star=1, items=(), **at):
    return {"name": name, "star": star, "items": list(items), "p": 0.95, **at}


def row(**kw):
    return {"frame": 1, "stage": 3, "round_num": 2, "gold": 10, "hp": 80, "level": 6, "xp_current": 4, "xp_needed": 36, "streak": 2, "other_hp": [],
            "planning": True, "timer_fill": 0.5, "free_rerolls": 0, "item_in_hand": None, **kw}


def at(game, world=None, **kw):
    base = dict(shop_slots=[None] * 5, shop_prices=[None] * 5, board=[], bench=[], bench_items=[], augments=[], gold=20, level=3, xp_current=0, xp_needed=6)
    return Round(row(**{**base, **kw}), game, world or World())


def names(units):
    return sorted((u["name"], u["star"]) for u in units)


def shop(*cards):
    return dict(shop_slots=[c[0] for c in cards] + [None] * (5 - len(cards)), shop_prices=[c[1] for c in cards] + [None] * (5 - len(cards)))


def test_buying_pays_and_empties_the_slot(game):
    r = at(game, **shop(("Vi", 2), ("Vi", 2)))
    assert r.do(("buy", "Vi"))
    assert r.row["gold"] == 18 and names(r.row["bench"]) == [("Vi", 1)] and r.row["shop_slots"][:2] == [None, "Vi"]
    assert not r.do(("buy", "Jax")) and r.row["gold"] == 18                          # not in the shop: nothing happens


def test_the_row_it_starts_from_stays_as_it_was(game):
    start = row(**shop(("Vi", 2)), board=[unit("Vi", 1, ["B.F. Sword"], hex=[0, 1])], bench=[], bench_items=["Chain Vest"], augments=[])
    r = Round(start, game, World())
    for k in (("buy", "Vi"), ("equip", "Chain Vest", "Vi"), ("sell", "Vi", 1)):
        assert r.do(k)
    assert start["gold"] == 10 and len(start["board"]) == 1 and start["board"][0]["items"] == ["B.F. Sword"] and start["bench_items"] == ["Chain Vest"]


def test_a_two_star_card(game):
    assert game.cost("Vi") == 5
    r = at(game, **shop(("Vi", 15)))
    r.do(("buy", "Vi"))
    assert names(r.row["bench"]) == [("Vi", 2)] and r.row["gold"] == 5


def test_three_alike_become_one_where_the_board_copy_stood_and_keep_their_items(game):
    r = at(game, **shop(("Vi", 2)), board=[unit("Vi", 1, ["Red Buff", "Bloodthirster"], hex=[0, 1])],
           bench=[unit("Vi", 1, ["Jeweled Gauntlet", "Chain Vest"], slot=0)])
    r.do(("buy", "Vi"))
    assert names(r.row["board"]) == [("Vi", 2)] and r.row["bench"] == []
    assert r.row["board"][0]["items"] == ["Red Buff", "Bloodthirster", "Jeweled Gauntlet"] and r.row["bench_items"] == ["Chain Vest"]


def test_star_ups_go_on_to_three_stars(game):
    r = at(game, **shop(("Vi", 2)), bench=[unit("Vi", 2, slot=0), unit("Vi", 2, slot=1), unit("Vi", 1, slot=2), unit("Vi", 1, slot=3)])
    r.do(("buy", "Vi"))
    assert names(r.row["bench"]) == [("Vi", 3)]


def test_a_full_bench_takes_only_what_completes_a_star_up(game):
    full = [unit("Vi", 1, slot=i) for i in range(2)] + [unit("Jax", 2, slot=i) for i in range(2, 9)]
    full = full[:3] + [unit(n, 1, slot=i + 3) for i, n in enumerate(["Zac", "Jinx", "Bard", "Olaf", "Sett", "Zoe"])]
    r = at(game, **shop(("Vi", 2), ("Annie", 2)), bench=full)
    assert ("buy", "Vi") in r.options() and ("buy", "Annie") not in r.options()
    assert not r.do(("buy", "Annie")) and r.do(("buy", "Vi"))
    assert ("Vi", 2) in names(r.row["bench"]) and len(r.row["bench"]) == 8


def test_selling_gives_gold_and_the_items_back(game):
    r = at(game, board=[unit("Vi", 2, ["Red Buff"], hex=[0, 1])], bench=[unit("Vi", 1, slot=0)])
    assert r.do(("sell", "Vi", 2))
    assert r.row["gold"] == 20 + 14 and r.row["board"] == [] and r.row["bench_items"] == ["Red Buff"]


def test_a_sale_takes_the_copy_on_the_bench_first(game):
    r = at(game, board=[unit("Vi", 1, hex=[0, 1])], bench=[unit("Vi", 1, slot=0)])
    r.do(("sell", "Vi", 1))
    assert names(r.row["board"]) == [("Vi", 1)] and r.row["bench"] == []


def test_onto_a_full_board_only_as_a_swap(game):
    r = at(game, level=1, board=[unit("Vi", 1, hex=[0, 1])], bench=[unit("Jax", 1, slot=0)], **shop(("Zac", 1)))
    assert r.do(("to_board", "Jax", 1))
    assert r.over_full and set(r.options()) == {("to_bench", "Vi", 1), ("sell", "Vi", 1), ("sell", "Jax", 1)}         # Jax back off would undo it
    assert r.do(("to_bench", "Vi", 1)) and not r.over_full
    assert names(r.row["board"]) == [("Jax", 1)] and ("buy", "Zac") in r.options()


def test_one_too_many_of_only_new_units_is_no_dead_end(game):
    r = at(game, level=1, **shop(("Vi", 5), ("Jax", 2)))
    for key in (("buy", "Vi"), ("to_board", "Vi", 1), ("buy", "Jax"), ("to_board", "Jax", 1)):
        assert r.do(key)
    assert r.over_full                                                          # everybody came with this shop: each way off undoes something
    assert set(r.options()) == {("to_bench", "Vi", 1), ("to_bench", "Jax", 1), ("sell", "Vi", 1), ("sell", "Jax", 1)}


def test_one_too_many_that_cannot_be_named_can_still_end(game):
    r = at(game, level=1, board=[unit("_unknown", 1, hex=[0, 1]), unit("_unknown", 1, hex=[0, 2])])
    assert r.over_full and r.options() == [("end",)]


def test_what_undoes_a_choice_of_the_same_shop_is_not_offered(game):
    r = at(game, World(shops=[None, [("Zac", 1)]]), bench=[unit("Jax", 1, slot=0)])
    r.do(("to_board", "Jax", 1))
    assert ("to_bench", "Jax", 1) not in r.options()
    r.do(("reroll",))
    assert ("to_bench", "Jax", 1) in r.options()


def test_two_components_become_their_item(game):
    r = at(game, board=[unit("Vi", 1, hex=[0, 1])], bench_items=["B.F. Sword", "Tear Of The Goddess"])
    r.do(("equip", "B.F. Sword", "Vi"))
    r.do(("equip", "Tear Of The Goddess", "Vi"))
    assert r.row["board"][0]["items"] == ["Spear of Shojin"] and r.row["bench_items"] == []


def test_a_fourth_item_only_as_the_second_half(game):
    three = ["Red Buff", "Bloodthirster", "B.F. Sword"]
    r = at(game, board=[unit("Vi", 1, three, hex=[0, 1])], bench_items=["Jeweled Gauntlet", "Tear Of The Goddess", "Item Remover"])
    assert [k for k in r.options() if k[0] == "equip"] == [("equip", "Tear Of The Goddess", "Vi")]                    # a remover is no item to hold
    assert not r.do(("equip", "Jeweled Gauntlet", "Vi")) and r.do(("equip", "Tear Of The Goddess", "Vi"))
    assert r.row["board"][0]["items"] == ["Red Buff", "Bloodthirster", "Spear of Shojin"]


def test_a_reroll_shows_his_next_shop_and_then_an_empty_one(game):
    r = at(game, World(shops=[[("Vi", 2)], [("Jax", 2), ("Zac", 1)]]), **shop(("Vi", 2)))
    r.do(("reroll",))
    assert r.row["gold"] == 18 and r.row["shop_slots"][:2] == ["Jax", "Zac"] and r.beyond == 0
    r.do(("reroll",))
    assert r.row["gold"] == 16 and not any(r.row["shop_slots"]) and r.beyond == 1


def test_free_rerolls_first(game):
    r = at(game, free_rerolls=1, gold=0)
    assert r.do(("reroll",)) and r.row["gold"] == 0 and r.row["free_rerolls"] == 0
    assert not r.do(("reroll",))


def test_xp_and_level(game):
    r = at(game, level=4, xp_current=8, xp_needed=10)
    r.do(("buy_xp",))
    assert (r.row["gold"], r.row["level"], r.row["xp_current"], r.row["xp_needed"]) == (16, 5, 2, 20)


def test_picks(game):
    r = at(game, World(choices=[["Red Buff", "Bloodthirster"], ["Cursed Crown", "Silver Spoon"]]), level=1)
    assert [k for k in r.options() if k[0] == "pick"] == [("pick", "Red Buff"), ("pick", "Bloodthirster")]
    assert not r.do(("pick", "Cursed Crown")) and r.do(("pick", "Red Buff")) and r.row["bench_items"] == ["Red Buff"]
    assert r.do(("pick", "Cursed Crown")) and r.row["augments"] == ["Cursed Crown"] and not any(k[0] == "pick" for k in r.options())
    assert r.room() == 3                                                              # Cursed Crown: +2 team size


def test_end_closes_the_round_and_gives_what_was_still_to_come(game):
    world = World(outside={0: [{"gold": 1}, {"unit": ("Bard", 1)}], 1: [{"item": "Chain Vest"}]})
    r = at(game, world)
    assert r.row["gold"] == 21 and names(r.row["bench"]) == [("Bard", 1)] and r.row["bench_items"] == []               # the first shop's come at once
    r.do(("end",))
    assert r.over and r.row["bench_items"] == ["Chain Vest"] and r.options() == []
    assert not r.do(("reroll",))


def test_what_comes_from_outside(game):
    r = at(game, board=[unit("Vi", 1, ["Red Buff"], hex=[0, 1])], bench_items=["Item Remover"])
    r.give({"take_item": "Item Remover"})
    r.give({"off": ("Red Buff", "Vi")})
    r.give({"gone": ("Vi", 1)})
    r.give({"xp": 6})
    assert r.row["board"] == [] and r.row["bench_items"] == ["Red Buff"] and r.row["level"] == 4
    r.give({"gone": ("Vi", 1)})                                                       # not there: nothing happens


def test_the_clock_is_hidden(game):
    r = at(game, planning=False, timer_fill=0.1, item_in_hand="Chain Vest")
    assert r.row["planning"] is True and r.row["timer_fill"] == 1.0 and r.row["bench_items"] == ["Chain Vest"] and r.row["item_in_hand"] is None


def test_past_his_last_shop_one_seen_at_the_same_level_is_dealt(game):
    more = {3: [[("Jax", 2)] * 5], 7: [[("Zac", 4)] * 5]}
    r = at(game, World(shops=[[("Vi", 2)]], more=more), **shop(("Vi", 2)))
    r.do(("reroll",))
    assert r.row["shop_slots"] == ["Jax"] * 5 and r.row["shop_prices"] == [2] * 5 and r.beyond == 1       # level 3, still counted
    assert r.do(("buy", "Jax")) and more[3] == [[("Jax", 2)] * 5]                                          # the stock isn't touched


def test_a_level_without_a_dealt_shop_takes_the_nearest(game):
    r = at(game, World(more={5: [[("Jax", 2)] * 5], 9: [[("Zac", 4)] * 5]}))
    r.do(("reroll",))
    assert r.row["shop_slots"] == ["Jax"] * 5


def test_the_same_round_deals_the_same_shops_again(game):
    more = {3: [[(n, 2)] * 5 for n in ("Jax", "Vi", "Zac", "Akali", "Sona")]}
    runs = []
    for seed in (1, 1, 2):
        r = at(game, World(more=more, seed=seed), gold=60)
        runs.append([r.do(("reroll",)) and r.row["shop_slots"][0] for _ in range(8)])
    assert runs[0] == runs[1] != runs[2] and len(set(runs[0])) > 1


def test_the_two_items_thiefs_gloves_deal_are_not_his(game):
    # v2948143748/game_12 at 5-6: they stayed on the unit when the gloves came off
    holder = unit("Vi", 1, ["Thief's Gloves", "Red Buff", "Guardbreaker"], hex=[0, 1])
    r = Round(row(**shop(("Jax", 2)), board=[holder], bench=[], bench_items=["Chain Vest"], augments=[]), game, World())
    assert r.row["board"][0]["items"] == ["Thief's Gloves"]
    assert not r.do(("equip", "Chain Vest", "Vi"))                       # the gloves fill all three places
    assert r.give({"off": ("Thief's Gloves", "Vi")}) and r.row["board"][0]["items"] == []
    assert r.do(("equip", "Chain Vest", "Vi"))
    assert holder["items"] == ["Thief's Gloves", "Red Buff", "Guardbreaker"]
