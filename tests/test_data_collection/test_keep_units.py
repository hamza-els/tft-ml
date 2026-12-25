"""Unit pictures kept for labelling when a VOD's frames are deleted (src/data_collection/keep_units.py)."""
from src.data_collection import keep_units as ku


def _row(f, *units, bench=()):
    return {"frame": f, "units_raw": [{"at": at, "name": n, "p": p} for at, n, p in units]}


def _clean(raw, bought=()):
    return [{"frame": r["frame"], **({"bought": list(dict(bought)[r["frame"]])} if r["frame"] in dict(bought) else {})} for r in raw]


def _labels(name, n, games):
    return {f"vod__game_{i % games:02d}__f{i:06d}__{name}.jpg": name for i in range(n)}


def test_champions_with_few_labels_and_those_with_none():
    labels = _labels("Swain", 80, 9) | _labels("Tristana", 1, 1) | _labels("Akali (True Damage)", 1, 1)
    got = ku.few_labels(["Swain", "Tristana", "Teemo", "Akali (True Damage)", "Akali (K/DA)"], labels)
    assert got == {"Tristana": 1, "Teemo": 0, "Akali (True Damage)": 1, "Akali (K/DA)": 0}


def test_many_pictures_of_a_few_games_are_still_few():
    assert ku.few_labels(["Evelynn"], _labels("Evelynn", 90, ku.FEW_GAMES - 1)) == {"Evelynn": 90}
    assert ku.few_labels(["Evelynn"], _labels("Evelynn", 90, ku.FEW_GAMES)) == {}


def test_a_rare_champion_is_kept_all_over_the_game_but_not_every_frame():
    raw = [_row(100 + k, ("h11", "Tristana", .95), ("h12", "Swain", .99)) for k in range(4000)]
    got = ku.choose_units(_clean(raw), raw, {"Tristana": 3})
    assert {g["name"] for g in got} == {"Tristana"} and len(got) == ku.PER_CHAMPION
    assert min(g["frame"] for g in got) < 300 and max(g["frame"] for g in got) > 3900


def test_a_champion_with_some_pictures_gets_fewer_per_game():
    raw = [_row(100 + k, ("h11", "Janna", .95)) for k in range(4000)]
    assert len(ku.choose_units(_clean(raw), raw, {"Janna": 41})) == ku.PER_KNOWN


def test_what_lands_after_a_never_seen_champion_is_bought_is_kept_under_the_bought_name():
    raw = [_row(100 + k, ("s0", "Swain", .99), *([("s1", "Lulu", .97)] if k >= 10 else [])) for k in range(60)]
    got = ku.choose_units(_clean(raw, {110: ["Teemo"]}.items()), raw, {"Teemo": 0})
    assert got and {(g["at"], g["name"], g["how"]) for g in got} == {("s1", "Teemo", "bought")}
    assert len(got) <= ku.PER_PURCHASE


def test_a_champion_the_model_knows_is_not_taken_from_a_surely_different_unit():
    raw = [_row(100 + k, *([("s1", "Lulu", .97)] if k >= 10 else [])) for k in range(60)]
    assert ku.choose_units(_clean(raw, {110: ["Tristana"]}.items()), raw, {"Tristana": 11}) == []


def test_a_bought_champion_with_two_forms_is_queued_as_the_form_without_pictures():
    raw = [_row(100 + k, *([("s1", "Lulu", .6)] if k >= 10 else [])) for k in range(60)]
    got = ku.choose_units(_clean(raw, {110: ["Akali"]}.items()), raw, {"Akali (K/DA)": 0, "Akali (True Damage)": 43})
    assert {g["name"] for g in got if g["how"] == "bought"} == {"Akali (K/DA)"}


def test_a_champion_read_as_one_of_its_forms_is_not_queued_as_the_other():
    raw = [_row(100 + k, *([("s1", "Lulu", .97)] if k >= 14 else [])) for k in range(60)]
    for r in raw[10:]:
        r["units_raw"].append({"at": "s2", "name": "Akali", "form": "Akali (True Damage)", "p": .97})
    got = ku.choose_units(_clean(raw, {110: ["Akali"]}.items()), raw, {"Akali (K/DA)": 0, "Akali (True Damage)": 43})
    assert {(g["at"], g["name"]) for g in got} == {("s2", "Akali (True Damage)")}


def test_only_the_first_place_filled_after_the_purchase_counts():
    raw = [_row(100 + k, *([("s1", "Lulu", .97)] if k >= 12 else []), *([("s2", "Zac", .97)] if k >= 30 else [])) for k in range(60)]
    assert {g["at"] for g in ku.choose_units(_clean(raw, {110: ["Teemo"]}.items()), raw, {"Teemo": 0})} == {"s1"}


def test_buying_a_known_champion_again_and_again_adds_no_pictures():
    raw = [_row(100 + k, *[(f"s{i}", "Janna", .97) for i in range(k // 40)]) for k in range(400)]
    buys = {100 + 40 * i: ["Janna"] for i in range(1, 10)}
    assert len(ku.choose_units(_clean(raw, buys.items()), raw, {"Janna": 41})) == ku.PER_KNOWN


def test_a_flash_over_a_unit_is_not_an_unsure_unit():
    raw = [_row(100 + k, ("h11", "Zac", .1 if k in (20, 21) else .99)) for k in range(60)]
    assert ku.choose_units(_clean(raw), raw, {}) == []


def test_the_least_sure_units_are_kept_one_per_place_and_moment():
    raw = [_row(100 + k, ("h11", "Zac", .3), ("h12", "Swain", .99)) for k in range(40)]
    got = ku.choose_units(_clean(raw), raw, {})
    assert [(g["at"], g["name"]) for g in got] == [("h11", "Zac")]


def test_frames_after_his_game_and_covered_units_give_nothing():
    raw = [_row(100, ("h11", "Teemo", .9)), _row(101, ("h11", "Teemo", .9))]
    raw[0]["units_raw"][0] = {"at": "h11", "covered": True}
    assert ku.choose_units(_clean(raw[:1]), raw, {"Teemo": 0}) == []


def test_a_champion_with_enough_pictures_waiting_is_left_alone():
    waiting = {f"x{i}": {"name": "Teemo"} for i in range(ku.WAITING_MAX)}
    assert "Teemo" not in ku.still_wanted({"Teemo": 0, "Janna": 41}, waiting)
    assert "Janna" in ku.still_wanted({"Teemo": 0, "Janna": 41}, waiting)
