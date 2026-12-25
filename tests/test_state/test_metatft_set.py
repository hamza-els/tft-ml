"""The set data built from MetaTFT's file (Set 19 on; Community Dragon stopped at Set 18)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from scripts.fetch_metatft_set import build_augments, build_items, build_set, carry_over, tint
from src.state.game_data import GameData


def unit(name, api, cost, traits=(), shop=True, **more):
    return {"name": name, "apiName": api, "cost": cost, "traits": list(traits), "shopUnit": shop, "stats": {}, **more}


RAW = {
    "units": [
        unit("Lulu", "DA_Lulu19", 2, ["Hyperpop"], poolCount=22),
        unit("Akali", "DA_AkaliKDA19", 5, ["K/DA"], unlock={"manual_conditions": "12 unique star levels of K/DA"}),
        unit("Akali", "DA_Akali_TrueDamage19", 5, ["True Damage", "Freestyle"]),
        unit("Baron Nashor", "DA_BaronNashor19", 7, ["One Monster Band"]),
        unit("Drum", "DA_BaronNashor19_Drum", 1, shop=False),
        unit("Drum", "TFT19_BaronNashor_Drum", 0, shop=False),
        unit("Elise", "TFT19_Elise", 1, ["Ionic Spark"], shop=False),
        unit("Golem", "TFT_BlueGolem", 1, shop=False),
    ],
    "traits": [
        {"name": "Hyperpop", "apiName": "DA_GlitterBomb19", "desc": "", "effects": [{"minUnits": 2}, {"minUnits": 3}]},
        {"name": "K/DA", "apiName": "DA_KDA19", "desc": "", "effects": [{"minUnits": 3}]},
        {"name": "One Monster Band", "apiName": "x", "effects": [{"minUnits": 1}],
         "desc": "Baron Nashor takes up <b>2</b> team slots and is unstoppable."},
        {"name": "Mystical Instrument", "apiName": "y", "desc": "", "effects": [{"minUnits": 0}]},
    ],
    "items": [
        {"name": "Tacticians Crown", "apiName": "DA_TacticiansCrown", "tags": ["Item.Equippable.Item.Craftable"],
         "composition": ["DA_Component_Spatula", "DA_Component_Spatula"], "icon": "T_TacticiansCrown"},
        {"name": "Spatula", "apiName": "DA_Component_Spatula", "tags": ["Component"], "composition": [], "icon": "T_S"},
        {"name": "Hyperpop Emblem", "apiName": "DA_GlitterBomb19_Emblem", "tags": ["Emblem"], "composition": [], "icon": "T_H"},
        {"name": "Radiant Red Buff", "apiName": "DA_RedBuffRadiant", "tags": ["Radiant"], "composition": [], "icon": "T_R"},
    ],
    "armory_items": [{"name": "Lucky Charm", "apiName": "DA_Charm", "tags": ["Consumable"], "composition": [], "icon": "T_C"}],
    "augments": [
        {"name": "The Drop II", "apiName": "DA_TheDropGold", "rarity": "Gold", "desc": "", "icon": "T_D", "rounds": ["3-2"]},
        {"name": "Cursed Crown", "apiName": "DA_CursedCrown", "rarity": "Prismatic", "icon": "T_CC", "rounds": ["2-1"],
         "desc": "Gain +<TFTCurveTable row=\"MaxArmySizeIncrease\"/> max team size", "curveValues": {"MaxArmySizeIncrease": [[1, 2]]}},
    ],
}


def test_shop_units_keep_cost_traits_unlock_and_pool():
    c = build_set(RAW, "TFTSet19")["champions"]
    assert c["Lulu"]["cost"] == 2 and c["Lulu"]["traits"] == ["Hyperpop"] and c["Lulu"]["pool"] == 22
    assert c["Lulu"]["unlock"] is None
    assert c["Baron Nashor"]["cost"] == 7 and c["Baron Nashor"]["team_slots"] == 2


def test_a_champions_required_level_is_kept():
    """Yasuo can't be unlocked below level 7 (Hamza, 2026-12-25); Rakan's level stands only in the text."""
    raw = {**RAW, "units": [
        unit("Yasuo", "DA_Yasuo19", 4, ["Slayer"], unlock={"levelRequired": 7, "manual_conditions": "6 unique star levels"}),
        unit("Rakan", "DA_Rakan19", 7, ["Boy Band"], unlock={"manual_conditions": "Win 4 combats in a row at Level 8+ / Lose 3 combats in a row at Level 8+"}),
        unit("Ashe", "DA_Ashe19", 2, ["Beach Pop"], unlock={"manual_conditions": "A Beach Pop champion with 2 items."}),
        unit("Lulu", "DA_Lulu19", 2, ["Hyperpop"])]}
    c = build_set(raw, "TFTSet19")["champions"]
    assert {n: x.get("level") for n, x in c.items()} == {"Yasuo": 7, "Rakan": 8, "Ashe": None, "Lulu": None}


def test_two_akalis_are_forms_of_one_name():
    raw = build_set(RAW, "TFTSet19")
    assert set(raw["champions"]) >= {"Akali (K/DA)", "Akali (True Damage)"}
    assert raw["champions"]["Akali (K/DA)"]["unlock"] == "12 unique star levels of K/DA"
    assert GameData(raw).champion_names.count("Akali") == 1


def test_instruments_are_bought_but_never_fielded():
    raw = build_set(RAW, "TFTSet19")
    assert raw["champions"]["Drum"] == {"api_name": "DA_BaronNashor19_Drum", "cost": 1, "traits": [], "bench_only": True,
                                        "pool": None, "unlock": None}
    assert "Elise" not in raw["champions"] and "Golem" not in raw["champions"]     # not sold in the shop


def test_traits_without_a_breakpoint_are_left_out():
    t = build_set(RAW, "TFTSet19")["traits"]
    assert t["Hyperpop"]["breakpoints"] == [2, 3] and "Mystical Instrument" not in t


def test_beach_pop_counts_at_three_five_and_seven():
    """MetaTFT lists it with 0 units ("placeholder"); the panel shows 1 / 3, 2 / 3, then active (2026-12-23)."""
    raw = {**RAW, "traits": RAW["traits"] + [{"apiName": "DA_OceanSong19", "name": "Beach Pop", "effects": [{"minUnits": 0, "maxUnits": 300}]}]}
    assert build_set(raw, "TFTSet19")["traits"]["Beach Pop"]["breakpoints"] == [3, 5, 7]


def test_beach_pops_emblem_is_known_though_the_file_leaves_it_out():
    # 11q1c-qgT18/game_00: three on the board and none counted (2026-12-24)
    raw = {**RAW, "traits": RAW["traits"] + [{"apiName": "DA_OceanSong19", "name": "Beach Pop", "effects": []}]}
    assert build_set(raw, "TFTSet19")["emblems"]["Beach Pop Emblem"] == "Beach Pop"
    assert "Beach Pop Emblem" not in build_set(RAW, "TFTSet20")["emblems"]      # a set without the trait


def test_items_keep_the_names_used_so_far_and_what_no_set_owns():
    old = {"Reforger": {"api_name": "TFT_Consumable_Reforger", "kind": "other", "recipe": []},
           "Coven Emblem": {"api_name": "DA_18_EmblemCoven", "kind": "emblem", "recipe": []},
           "Barter": {"api_name": "DA_Barter18_Upgrade", "kind": "other", "recipe": []},
           "Room for a Shroom": {"api_name": "DA_RoomForAShroomUpgrade", "kind": "other", "recipe": []}}
    items = build_items(RAW, old)
    assert items["Tactician's Crown"] == {"api_name": "DA_TacticiansCrown", "kind": "completed", "recipe": ["Spatula", "Spatula"]}
    assert items["Hyperpop Emblem"]["kind"] == "emblem" and items["Radiant Red Buff"]["kind"] == "radiant"
    assert items["Spatula"]["kind"] == "component_or_special" and items["Lucky Charm"]["kind"] == "other"
    assert "Reforger" in items and not {"Coven Emblem", "Barter", "Room for a Shroom"} & set(items)


def test_team_size_things_and_emblems():
    raw = build_set(RAW, "TFTSet19")
    assert raw["team_size_items"] == {"Tactician's Crown": 1}
    assert raw["team_size_augments"] == {"Cursed Crown": 2}
    assert raw["emblems"] == {"Hyperpop Emblem": "Hyperpop"}


def test_augments_have_tiers_and_pick_rounds():
    a = build_augments(RAW)
    assert a["The Drop II"] == {"api_names": ["DA_TheDropGold"], "tiers": ["gold"], "rounds": ["3-2"]}


def test_augment_masks_get_their_tiers_colour():
    # MetaTFT serves most augment art as the game's uncoloured mask: pink shape, blue glow
    mask = np.zeros((64, 64, 3), np.uint8)
    mask[:] = (255, 0, 0)
    mask[24:40, 24:40] = (255, 0, 255)
    gold = tint(mask, "gold")
    assert gold[32, 32, 2] > 200 and gold[32, 32, 0] < 100      # yellow shape
    assert gold[4, 4].max() < 40                                # dark behind, the glow gone
    done = np.full((64, 64, 3), 120, np.uint8)
    assert tint(done, "gold") is done                           # art that has its colours already


def test_footage_templates_carry_over_by_name_unless_redrawn():
    names = {"a__0": "Glass Cannon I", "b__0": "Bear's Visit", "c__0": "Money Monsoon", "d__0": "Pilfer", "d__0@silver": "Gone",
             "art__e__0": "Pilfer"}
    kept = carry_over(names, {"Glass Cannon": {}, "Money Monsoon": {}, "Pilfer": {}}, redrawn={"Money Monsoon"})
    assert kept == {"a__0": "Glass Cannon", "d__0": "Pilfer"}
