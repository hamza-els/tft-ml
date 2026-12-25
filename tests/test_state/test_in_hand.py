"""Which unit he holds while the sell panel is up: what stood on the slot he picked it up from (hand-made rows)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state.in_hand import in_hand  # noqa: E402

NONE = ["_none", 1.0]


def row(frame, slots=None, price=None, grab=None, units=None):
    r = {"frame": frame, "sell_price": price, "bench_slots": slots}
    if grab is not None:
        r["grab_slot"] = grab
    if units is not None:
        r["units_raw"] = units
    return r


def test_what_stood_on_the_slot_before():
    rows = [row(10, [["Zoe", .9], NONE]), row(10.5, [["Zoe", .95], ["Yunara", .97]]), row(11, [["Zoe", .9], NONE], price=2, grab=1), row(11.5, [["Zoe", .9], NONE], price=2)]
    assert in_hand(rows) == {2: {"slot": 1, "name": "Yunara", "p": .97}, 3: {"slot": 1, "name": "Yunara", "p": .97}}


def test_the_unit_still_standing_there_as_the_panel_opens():
    rows = [row(10, [NONE, NONE]), row(11, [NONE, ["Lux", .8]], price=2, grab=1)]
    assert in_hand(rows)[1]["name"] == "Lux"


def test_a_unit_with_a_bar_brings_its_star():
    rows = [row(10, [["Lux", .6]], units=[{"at": "s0", "name": "Lux", "p": .99, "star": 2}, {"at": "h00", "name": "Zoe", "p": .99, "star": 1}]), row(11, [NONE], price=5, grab=0)]
    assert in_hand(rows) == {1: {"slot": 0, "name": "Lux", "p": .99, "star": 2}}


def test_a_frame_that_lights_up_later_is_only_the_cursor_passing():
    """The slot counts on the first two frames of the panel; after that he may carry the unit over any slot."""
    rows = [row(10, [["Zoe", .9]])] + [row(11 + k / 2, [["Zoe", .9]], price=1, grab=0 if k == 3 else None) for k in range(4)]
    assert in_hand(rows) == {}


def test_nothing_known_about_the_slot():
    long_ago = [row(10, [["Zoe", .9]]), row(30, None, price=1, grab=0)]
    unsure = [row(10, [["Zoe", .3]]), row(10.5, [["_unknown", .9]]), row(11, [["Component Anvil", .9]], price=1, grab=0)]
    assert in_hand(long_ago) == {} == in_hand(unsure)


def test_two_units_sold_one_after_the_other():
    """Another price, or a frame with the shop back, is another unit in the hand."""
    rows = [row(10, [["Zoe", .9], ["Lux", .9]]), row(11, [NONE, ["Lux", .9]], price=1, grab=0), row(11.5, [NONE, NONE], price=2, grab=1)]
    got = in_hand(rows)
    assert got[1]["name"] == "Zoe" and got[2]["name"] == "Lux"


def bar(at, name, star=1):
    return {"at": at, "name": name, "p": .97, "star": star, "items": []}


def test_the_price_tells_when_the_slot_is_where_he_carries_it():
    """9UQXNhcp0Xc/game_00 3738: K'Sante (3 gold) lifted from slot 4; the first slot lit is the one under the cursor, where Jhin (4) stood."""
    from src.state.game_data import load_game_data
    game = load_game_data("TFTSet19")
    rows = [row(10, units=[bar("s3", "Jhin"), bar("s4", "K'Sante")]), row(10.5, units=[bar("s1", "Jhin"), bar("s4", "K'Sante")]),
            row(11, price=3, units=[bar("s1", "Jhin"), bar("s4", "K'Sante")]), row(11.5, price=3, grab=3, units=[bar("s1", "Jhin")])]
    got = in_hand(rows, game)
    assert {k: (v["name"], v["slot"]) for k, v in got.items()} == {2: ("K'Sante", 4), 3: ("K'Sante", 4)}


def test_a_doubled_price_does_not_change_the_unit():
    """Barter: the price fits nobody, so the slot decides as before."""
    from src.state.game_data import load_game_data
    game = load_game_data("TFTSet19")
    rows = [row(10, units=[bar("s0", "Jhin"), bar("s1", "K'Sante")]), row(11, price=8, grab=0, units=[bar("s1", "K'Sante")])]
    assert in_hand(rows, game)[1]["name"] == "Jhin"


def test_the_unit_in_his_hand_is_still_on_his_bench():
    from src.state.in_hand import keep_held
    before = {"bench": [{"name": "Jhin", "star": 1, "items": [], "slot": 1, "p": .9}, {"name": "K'Sante", "star": 1, "items": ["Bramble Vest"], "slot": 4, "p": .9}], "board": [], "read": True}
    lifted = {"bench": before["bench"][:1], "board": [], "read": True}
    units = [before, lifted, {**lifted, "bench": list(lifted["bench"])}]
    keep_held(units, {1: {"slot": 4, "name": "K'Sante", "p": .9}})
    assert [(u["name"], u["slot"], u.get("held")) for u in units[1]["bench"]] == [("Jhin", 1, None), ("K'Sante", 4, True)]
    assert units[1]["bench"][1]["items"] == ["Bramble Vest"] and len(units[2]["bench"]) == 1


def test_a_held_unit_is_not_counted_twice():
    """Read somewhere already (over another slot, put on the board): nothing to add."""
    from src.state.in_hand import keep_held
    unit = {"name": "Jhin", "star": 1, "items": [], "slot": 1, "p": .9}
    units = [{"bench": [unit], "board": [], "read": True}, {"bench": [], "board": [{**unit, "hex": [3, 3]}], "read": True}]
    keep_held(units, {1: {"slot": 1, "name": "Jhin", "p": .9}})
    assert units[1]["bench"] == []
