"""Board units checked against the trait panel's counts (Hamza, 2026-12-23), on Set 19's real trait sets."""
import pytest

from src.state.game_data import load_game_data
from src.state.trait_fit import TraitFit
from src.state.units import clean_units


@pytest.fixture(scope="module")
def fit():
    return TraitFit(load_game_data("TFTSet19"))


def u(name, p=0.95, alt=(), star=1, items=()):
    return {"at": f"h{name}", "name": name, "p": p, "alt": [list(a) for a in alt], "star": star, "items": list(items)}


def panel(fit, names, more=0, hide=(), stars=None, **extra):
    """The panel the game would show for these champions."""
    counts = fit.counts([u(n, star=(stars or {}).get(n, 1)) for n in names]) | extra
    return {"traits": {t: n for t, n in counts.items() if t not in hide}, "more": more or len(hide), "unread": 0}


BOARD = ["Lucian", "Bard", "Galio", "Lulu", "Camille", "Vi", "Swain", "Nasus"]


def test_a_board_that_adds_up_is_confirmed(fit):
    got = fit.fit([u(n) for n in BOARD], panel(fit, BOARD))
    assert got.status == "confirmed" and got.names == BOARD and got.missing == []


def test_seven_good_reads_and_one_bad_one(fit):
    """The bad one follows by subtraction, though the model never thought of it."""
    units = [u(n) for n in BOARD[:7]] + [u("Yuumi", 0.4)]
    got = fit.fit(units, panel(fit, BOARD))
    assert got.status == "changed" and got.names == BOARD


def test_an_unknown_unit_gets_its_name(fit):
    got = fit.fit([u(n) for n in BOARD[:7]] + [u("_unknown", 0.9)], panel(fit, BOARD))
    assert got.names == BOARD


def test_two_bad_reads(fit):
    units = [u(n) for n in BOARD[:6]] + [u("Zoe", 0.4, [("Swain", 0.3)]), u("Yuumi", 0.5)]
    assert fit.fit(units, panel(fit, BOARD)).names == BOARD


def test_the_unsure_read_is_changed_not_the_sure_one(fit):
    """Kayn and Sett differ in one trait: the counts alone say which champion set, the sureness which unit."""
    units = [u("Lucian", 0.99), u("Smeech", 0.45, [("Bard", 0.4)])]
    got = fit.fit(units, panel(fit, ["Lucian", "Bard"]))
    assert got.names == ["Lucian", "Bard"]


def test_lookalikes_in_traits_are_told_apart_by_the_picture(fit):
    """Kayn and Yone have the same traits: the panel can't choose, the model's own guess does."""
    units = [u("Lucian"), u("Jhin", 0.4, [("Yone", 0.35)])]
    assert fit.fit(units, panel(fit, ["Lucian", "Yone"])).names == ["Lucian", "Yone"]
    got = fit.fit([u("Lucian"), u("Jhin", 0.4)], panel(fit, ["Lucian", "Yone"]))
    assert got.status == "ambiguous" and got.names == ["Lucian", "Jhin"]


def test_a_unit_without_a_health_bar_is_named(fit):
    got = fit.fit([u(n) for n in BOARD[:7]], panel(fit, BOARD))
    assert got.names == BOARD[:7] and got.missing == ["Nasus"]


def test_a_unit_that_is_only_dragged_over_the_board_is_not_on_it(fit):
    got = fit.fit([u(n) for n in BOARD] + [u("Zoe", 0.6) | {"loose": True}], panel(fit, BOARD))
    assert got.names == BOARD + [None]


def test_a_second_copy_counts_nothing(fit):
    got = fit.fit([u(n) for n in BOARD] + [u("Bard")], panel(fit, BOARD))
    assert got.status == "confirmed" and got.names == BOARD + ["Bard"]


def test_an_emblem_counts_for_its_holder(fit):
    units = [u("Lucian", items=["Rock Emblem"]), u("Camille")]
    assert fit.fit(units, {"traits": {"Jazz": 1, "Hitmaker": 1, "Encore": 1, "Rock": 2, "Slayer": 1}, "more": 0, "unread": 0}).status == "confirmed"


def test_kda_adds_up_stars(fit):
    units = [u("Ahri", star=2), u("Lillia", star=3)]
    shown = {"traits": {"K/DA": 5, "Choreographer": 1, "Bodyguard": 1}, "more": 0, "unread": 0}
    assert fit.fit(units, shown).status == "confirmed"
    assert fit.fit([u("Ahri", star=None), u("Lillia", star=3)], shown).status == "confirmed"


def test_seraphine_at_every_stage(fit):
    for trait in ("Indie", "Rising Star", "Superstar"):
        assert fit.fit([u("Seraphine")], {"traits": {trait: 1}, "more": 0, "unread": 0}).status == "confirmed"


def test_both_akalis(fit):
    for traits in ({"K/DA": 1}, {"True Damage": 1, "Freestyle": 1}):
        assert fit.fit([u("Akali")], {"traits": traits, "more": 0, "unread": 0}).status == "confirmed"


def test_collab_says_nothing(fit):
    """Its champions change every game."""
    p = panel(fit, BOARD)
    p["traits"]["Collab"] = 2
    assert fit.fit([u(n) for n in BOARD], p).status == "confirmed"


def test_traits_not_shown_are_only_counted(fit):
    units = [u(n) for n in BOARD[:7]] + [u("Yuumi", 0.4)]
    assert fit.fit(units, panel(fit, BOARD, hide=("Rock", "Arcanist"))).names == BOARD


def test_a_panel_not_fully_read_changes_nothing(fit):
    units = [u(n) for n in BOARD[:7]] + [u("Yuumi", 0.4)]
    for p in (None, panel(fit, BOARD) | {"unread": 1}, panel(fit, BOARD) | {"more": None}):
        got = fit.fit(units, p)
        assert got.status == "no panel" and got.names == BOARD[:7] + ["Yuumi"]


def test_counts_nothing_explains_change_nothing(fit):
    got = fit.fit([u(n) for n in BOARD], panel(fit, BOARD, Pentakill=6))
    assert got.status == "unexplained" and got.names == BOARD


def test_units_that_are_no_champions_have_no_traits(fit):
    got = fit.fit([u("Lucian"), u("Training Dummy")], panel(fit, ["Lucian"]))
    assert got.status == "confirmed"


# what changed between two panels

def test_one_unit_more_or_less(fit):
    a, b = panel(fit, BOARD[:7]), panel(fit, BOARD)
    assert fit.change(a, b) == {"on": ["Nasus"], "off": []}
    assert fit.change(b, a) == {"on": [], "off": ["Nasus"]}
    assert fit.change(a, a) == {"on": [], "off": []}


def test_one_unit_for_another(fit):
    a, b = panel(fit, BOARD), panel(fit, BOARD[:7] + ["Yuumi"])
    assert fit.change(a, b) == {"on": ["Yuumi"], "off": ["Nasus"]}


def test_a_change_two_champions_could_make_names_neither(fit):
    assert fit.change(panel(fit, BOARD), panel(fit, BOARD + ["Yone"])) is None
    assert fit.change(panel(fit, BOARD), panel(fit, BOARD + ["Yone"]), among={"Yone", "Zoe"}) == {"on": ["Yone"], "off": []}


# a game's rows

def row(fit, frame, units, names, **more):
    return {"frame": frame, "units_raw": units, "traits_raw": panel(fit, names), **more}


def at(units):
    return {x["at"]: x["name"] for x in units}


def test_rows_get_the_names_the_panel_proves(fit):
    good = [u(n) for n in BOARD]
    bad = [u(n) for n in BOARD[:7]] + [{**u("Yuumi", 0.4), "at": "hNasus"}]
    rows, stats = fit.apply([row(fit, 1, good, BOARD), row(fit, 2, bad, BOARD)])
    assert at(rows[1]["units_raw"])["hNasus"] == "Nasus"
    x = next(x for x in rows[1]["units_raw"] if x["at"] == "hNasus")
    assert x["renamed"] == "Yuumi" and x["p"] >= 0.9
    assert bad[7]["name"] == "Yuumi"                    # the stored reading stays as it was
    assert stats["trait_confirmed"] == 1 and stats["trait_changed"] == 1 and stats["trait_renamed"] == 1


def test_a_confirmed_board_makes_unsure_reads_sure(fit):
    rows, _ = fit.apply([row(fit, 1, [u(n, 0.4) for n in BOARD], BOARD)])
    assert min(x["p"] for x in rows[0]["units_raw"]) >= 0.9


def test_but_not_between_two_champions_with_the_same_traits(fit):
    units = [u("Lucian", 0.4), u("Kayn", 0.4, [("Yone", 0.35)])]
    rows, _ = fit.apply([row(fit, 1, units, ["Lucian", "Kayn"])])
    assert {x["name"]: x["p"] for x in rows[0]["units_raw"]} == {"Lucian": pytest.approx(0.97), "Kayn": 0.4}


def test_a_hidden_unit_is_put_where_it_stood(fit):
    good = [u(n) for n in BOARD]
    rows, stats = fit.apply([row(fit, 1, good, BOARD), row(fit, 2, good[:7], BOARD)])
    assert at(rows[1]["units_raw"])["hNasus"] == "Nasus" and stats["trait_placed"] == 1


def test_a_hidden_unit_never_seen_is_only_noted(fit):
    rows, stats = fit.apply([row(fit, 1, [u(n) for n in BOARD[:7]], BOARD)])
    assert len(rows[0]["units_raw"]) == 7 and rows[0]["traits_missing"] == ["Nasus"]


def test_the_bench_and_covered_places_are_left_alone(fit):
    units = [u(n) for n in BOARD] + [{**u("Zoe", 0.4), "at": "s3"}, {"at": "h11", "covered": True}]
    rows, _ = fit.apply([row(fit, 1, units, BOARD)])
    assert rows[0]["units_raw"][8:] == units[8:]


def test_rows_without_a_panel_pass_through(fit):
    r = {"frame": 1, "units_raw": [u("Zoe", 0.4)]}
    assert fit.apply([r, {"frame": 2}])[0] == [r, {"frame": 2}]


# in the cleaning

def test_cleaning_uses_the_panel(fit):
    """A misread that stands still for a while survives smoothing; the panel settles it."""
    bad = [u(n) for n in BOARD[:7]] + [{**u("Yuumi", 0.6), "at": "h31"}]
    good = [{**x, "at": f"h{k // 7}{k % 7}"} for k, x in enumerate(bad[:7])] + [bad[7]]
    rows = [row(fit, i, good, BOARD) for i in range(4)]
    out, stats = clean_units(rows, [8] * 4, fit.game, [(4, 1)] * 4)
    assert all("Nasus" in {x["name"] for x in o["board"]} and "Yuumi" not in {x["name"] for x in o["board"]} for o in out)
    assert stats["trait_renamed"] == 4
    without = [{k: v for k, v in r.items() if k != "traits_raw"} for r in rows]
    out, stats = clean_units(without, [8] * 4, fit.game, [(4, 1)] * 4)
    assert all("Yuumi" in {x["name"] for x in o["board"]} for o in out) and not stats["trait_renamed"]


# an emblem the item reader doesn't know (K'Sante with a Manager emblem, LTMieHzCBSw/game_02 from 5-5 on)

def with_emblem(fit, names, trait):
    p = panel(fit, names)
    p["traits"][trait] = p["traits"].get(trait, 0) + 1
    return p


def test_an_unread_emblem_is_learnt_from_the_boards_it_alone_explains(fit):
    good = [u(n) for n in BOARD]
    bad = good[:7] + [{**u("Yuumi", 0.4), "at": "hNasus"}]
    p = with_emblem(fit, BOARD, "Manager")
    assert fit.fit(good, p).status == "unexplained"
    rows = [{"frame": i, "units_raw": good, "traits_raw": p} for i in range(3)] + [{"frame": 3, "units_raw": bad, "traits_raw": p}]
    out, stats = fit.apply(rows)
    assert stats["trait_confirmed"] == 3 and stats["trait_changed"] == 1 and not stats["trait_unexplained"]
    assert at(out[3]["units_raw"])["hNasus"] == "Nasus" and out[0]["traits_extra"] == ["Manager"]


def test_two_frames_are_not_enough_for_an_emblem(fit):
    p = with_emblem(fit, BOARD, "Manager")
    out, stats = fit.apply([{"frame": i, "units_raw": [u(n) for n in BOARD], "traits_raw": p} for i in range(2)])
    assert stats["trait_unexplained"] == 2 and "traits_extra" not in out[0]


def test_an_emblem_counts_from_where_it_was_first_seen(fit):
    good, p = [u(n) for n in BOARD], with_emblem(fit, BOARD, "Manager")
    before = {"frame": 0, "units_raw": good, "traits_raw": panel(fit, BOARD)}
    out, _ = fit.apply([before] + [{"frame": i, "units_raw": good, "traits_raw": p} for i in range(1, 4)])
    assert "traits_extra" not in out[0] and out[1]["traits_extra"] == ["Manager"]


def test_several_emblems_at_once(fit):
    """Leona, Garen and Ahri with Heartsteel, Malzahar with Manager (y9MEXIgsZhw/game_02 12890)."""
    good = [u(n) for n in BOARD]
    p = panel(fit, BOARD)
    for t, n in (("Heartsteel", 3), ("Manager", 1)):
        p["traits"][t] = p["traits"].get(t, 0) + n
    less = {**p, "traits": {**p["traits"], "Heartsteel": p["traits"]["Heartsteel"] - 1}}      # one holder in the hand
    rows = [{"frame": i, "units_raw": good, "traits_raw": p, "level": 8} for i in range(5)]      # level 8, 8 units: nobody hidden
    rows += [{"frame": 5, "units_raw": good, "traits_raw": less}]
    out, stats = fit.apply(rows)
    assert stats["trait_confirmed"] == 6
    assert out[0]["traits_extra"] == ["Heartsteel"] * 3 + ["Manager"] and out[5]["traits_extra"] == ["Heartsteel"] * 2 + ["Manager"]


def test_a_sure_reading_is_never_renamed_to_what_the_model_never_thought_of(fit):
    """K9afoFFDdHk/game_02 13184: Lucian, 0.94 and right, became Zoe while units were being moved."""
    units = [u(n) for n in BOARD[:7]] + [u("Yuumi", 0.94)]
    got = fit.fit(units, panel(fit, BOARD))
    assert got.names[7] != "Nasus"
    assert fit.fit(units[:7] + [u("Yuumi", 0.94, [("Nasus", 0.03)])], panel(fit, BOARD)).names[7] == "Nasus"


def test_cleaned_rows_say_which_emblems_were_found(fit):
    units = [{**u(n), "at": f"h{k // 7}{k % 7}"} for k, n in enumerate(BOARD)]
    rows = [{"frame": i, "units_raw": units, "traits_raw": with_emblem(fit, BOARD, "Manager")} for i in range(4)]
    out, _ = clean_units(rows, [8] * 4, fit.game, [(4, 1)] * 4)
    assert [o["traits_extra"] for o in out] == [["Manager"]] * 4


def test_a_hidden_champion_is_no_set_of_emblems(fit):
    """Samira under a tooltip for some frames: her three traits aren't three emblems (y9MEXIgsZhw/game_02 11238.5)."""
    board = BOARD[:6] + ["Samira"]
    seen, p = [u(n) for n in board], with_emblem(fit, board, "Manager")
    rows = [{"frame": i, "units_raw": seen, "traits_raw": p} for i in range(3)]
    rows += [{"frame": i, "units_raw": seen[:6], "traits_raw": p} for i in range(3, 10)]
    out, _ = fit.apply(rows)
    assert out[9]["traits_extra"] == ["Manager"] and at(out[9]["units_raw"])["hSamira"] == "Samira"


def test_unless_the_games_counter_says_nobody_is_missing(fit):
    good, traits = [u(n) for n in BOARD], [*fit.game.trait_sets["Samira"][0], "Manager"]
    p = panel(fit, BOARD)
    for t in traits:
        p["traits"][t] = p["traits"].get(t, 0) + 1
    rows = [{"frame": i, "units_raw": good, "traits_raw": p, "board_counter": [8, 8]} for i in range(5)]
    out, _ = fit.apply(rows)
    assert sorted(out[4]["traits_extra"]) == sorted(traits)


def test_of_two_answers_the_one_that_stood_there(fit):
    """Kayn and Yone have the same traits: a covered one is whoever stood there before."""
    names = BOARD[:5] + ["Yone"]
    good = [u(n) for n in names]
    bad = good[:5] + [{**u("_unknown", 0.5), "at": "hYone"}]
    assert fit.fit(bad, panel(fit, names)).status == "ambiguous"
    out, stats = fit.apply([row(fit, 0, good, names), row(fit, 1, bad, names)])
    assert at(out[1]["units_raw"])["hYone"] == "Yone" and not stats["trait_ambiguous"]


def _left(fit, showing):
    """A unit seen on the board for 3 frames, then gone for 5; the panel shows `showing` after that. Level 9."""
    rows = [{"frame": i, "units_raw": [u(n) for n in BOARD], "traits_raw": panel(fit, BOARD)} for i in range(3)]
    rows += [{"frame": i, "units_raw": [u(n) for n in BOARD[:-1]], "traits_raw": panel(fit, showing)} for i in range(3, 8)]
    for r in rows:
        r["units_raw"] = [dict(x, at=f"h{k // 7}{k % 7}") for k, x in enumerate(r["units_raw"])]
    out, _ = clean_units(rows, [9] * 8, load_game_data("TFTSet19"), [(4, 2)] * 8)
    return [x["name"] for x in out[-1]["board"]]


def test_nothing_is_carried_onto_a_board_that_adds_up_to_the_panel(fit):
    # LTMieHzCBSw/game_04: 7 units at level 8 for five rounds; an Olaf sold long before was put back every frame
    assert BOARD[-1] not in _left(fit, BOARD[:-1])


def test_a_hidden_unit_the_panel_still_counts_is_carried(fit):
    assert BOARD[-1] in _left(fit, BOARD)


def test_a_clones_emblem_counts_once(fit):
    # y9MEXIgsZhw/game_03: three Rakans on the board, each showing his Ionic Spark Emblem; the panel counts one
    clones = [u("Rakan", items=("Ionic Spark Emblem",)) for _ in range(3)]
    assert fit.counts([u("Annie"), *clones])["Ionic Spark"] == 2


def test_a_clone_read_wrong_is_named_and_its_emblem_not_counted_again(fit):
    names = ["Annie", "Nasus", "Swain", "Rakan"]
    held = {"items": ("Ionic Spark Emblem",)}
    p = panel(fit, names); p["traits"]["Ionic Spark"] += 1
    clones = [{**u("Rakan", **held), "at": "h11"}, {**u("Rakan", **held), "at": "h12"},
              {**u("Vi", 0.23, [("Rakan", 0.11)], **held), "at": "h14"}]
    got = fit.fit([u(n) for n in names[:3]] + clones, p)
    assert got.status == "changed" and got.names[-1] == "Rakan"


def test_a_unit_misread_for_most_of_a_stretch_stays_when_the_panel_shows_it(fit):
    """v2947479150/game_02 at 4-6: Aphelios read as Alune, Ekko and Samira in turn, then by his name, panel and all;
    nothing bought, sold or benched meanwhile. The misreads outvoted him."""
    board = ["Lucian", "Bard", "Galio", "Aphelios"]
    rows = []
    for k in range(16):
        right = k >= 12
        last = u("Aphelios", 0.86) if right else dict(u(["Ekko", "Samira", "Mel"][k % 3], 0.3), at="hAphelios")
        units = [dict(x, at=at) for x, at in zip([u(n) for n in board[:3]] + [last], ("h31", "h32", "h33", "h04"))]
        rows.append({"frame": 2 * k, "units_raw": units, **({"traits_raw": panel(fit, board)} if right else {})})
    out, _ = clean_units(rows, [4] * 16, fit.game, [(4, 6)] * 16, [1] * 16)
    assert sorted(x["name"] for x in out[-1]["board"]) == sorted(board)
    assert sorted(x["name"] for x in out[2]["board"]) == sorted(board)


def test_two_misread_counters_do_not_take_off_a_unit_the_panel_shows_throughout(fit):
    """The same place, as it was: the counter read as 7 on two frames of a stretch with 8 units."""
    board = ["Lucian", "Bard", "Galio", "Aphelios"]
    rows = [{"frame": 2 * k, "traits_raw": panel(fit, board), "units_raw": [
        dict(u(n, 0.95 if n != "Aphelios" else 0.85), at=at) for n, at in zip(board, ("h31", "h32", "h33", "h04"))],
        **({"board_counter": [3, None]} if k in (5, 6) else {})} for k in range(16)]
    out, _ = clean_units(rows, [4] * 16, fit.game, [(4, 6)] * 16, [1] * 16)
    assert sorted(x["name"] for x in out[-1]["board"]) == sorted(board)
