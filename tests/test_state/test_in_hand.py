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
