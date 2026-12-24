"""Names for units nobody has labelled yet, from what was bought (src/state/unit_names.py)."""
import numpy as np

from src.state.unit_names import Scan, follow, landings, name_tracks

LOOKS = {n: v for n, v in zip("ABCDE", np.eye(5, dtype=np.float32))}


def scan(frame, units, covered=()):
    """units: {place: look} or {place: (look, star)}"""
    got = {at: (u if isinstance(u, tuple) else (u, 1)) for at, u in units.items()}
    return Scan(frame, {at: (LOOKS[k], star) for at, (k, star) in got.items()}, set(covered))


def buy(frame, name, before):
    return {"frame": frame, "name": name, "before": before}


def test_the_one_new_bench_unit_is_the_bought_one():
    scans = [scan(10, {"s0": "A"}), scan(12, {"s0": "A", "s1": "B"})]
    assert landings(scans, [buy(12, "Lulu", 11)]) == {(1, "s1"): "Lulu"}


def test_two_buys_at_once_name_nothing():
    """16 Set 19 games: which of the two stands left isn't known; such names agreed with the looks half the time."""
    scans = [scan(10, {"s0": "A", "s2": "A"}), scan(13, {"s0": "A", "s1": "B", "s2": "A", "s3": "C"})]
    assert landings(scans, [buy(12, "Lulu", 11), buy(13, "Jax", 12)]) == {}


def test_two_buys_one_after_the_other_are_told_apart():
    scans = [scan(10, {"s0": "A"}), scan(12, {"s0": "A", "s1": "B"}), scan(14, {"s0": "A", "s1": "B", "s2": "C"})]
    assert landings(scans, [buy(12, "Lulu", 11), buy(14, "Jax", 13)]) == {(1, "s1"): "Lulu", (2, "s2"): "Jax"}


def test_nothing_is_said_when_it_is_unclear():
    # a merge (no new unit), a unit moved in at the same moment, a slot a tooltip covered before
    assert landings([scan(10, {"s0": "A"}), scan(12, {"s0": ("A", 2)})], [buy(12, "Lulu", 11)]) == {}
    assert landings([scan(10, {}), scan(12, {"s0": "A", "s1": "B"})], [buy(12, "Lulu", 11)]) == {}
    assert landings([scan(10, {}, covered=["s0"]), scan(12, {"s0": "A"})], [buy(12, "Lulu", 11)]) == {}
    assert landings([scan(10, {}), scan(400, {"s0": "A"})], [buy(12, "Lulu", 11)]) == {}     # seen far too late


def test_a_unit_that_shows_up_a_moment_late_still_counts():
    scans = [scan(10, {}), scan(12, {}, covered=["s0"]), scan(14, {"s0": "B"})]
    assert landings(scans, [buy(12, "Lulu", 11)]) == {(2, "s0"): "Lulu"}


def test_a_bench_bar_that_blinks_out_is_not_a_new_unit():
    """Set 19, y9MEXIgsZhw 1425: the bars of s2 and s4 were gone for two frames just before the purchase."""
    scans = [scan(8, {"s2": "A", "s4": "B"}), scan(10, {}), scan(12, {"s0": "C", "s2": "A", "s4": "B"})]
    assert landings(scans, [buy(12, "Katarina", 11)]) == {(2, "s0"): "Katarina"}


def test_a_unit_bought_into_a_slot_just_emptied():
    scans = [scan(8, {"s0": "A"}), scan(10, {"h33": "A"}), scan(12, {"s0": "B", "h33": "A"})]
    assert landings(scans, [buy(12, "Lulu", 11)]) == {(2, "s0"): "Lulu"}


def test_a_unit_bought_during_a_fight_is_not_named():
    """After a fight too much has moved: right about half the time."""
    scans = [scan(10, {"s0": "A"}), scan(90, {"s0": "A", "s1": "B"})]
    assert landings(scans, [buy(40, "Lulu", 39)]) == {}


def test_a_unit_moved_from_the_board_is_not_the_bought_one():
    scans = [scan(10, {"h33": "A"}), scan(12, {"s0": "A", "s1": "B"})]
    assert landings(scans, [buy(12, "Lulu", 11)]) == {(1, "s1"): "Lulu"}


def test_units_are_followed_where_they_stand_and_where_they_go():
    scans = [scan(10, {"s0": "A", "s1": "B"}), scan(11, {"s1": "B", "h33": "A"}), scan(12, {"s1": "C", "h33": "A"})]
    t = follow(scans)
    assert t[(0, "s0")] == t[(1, "h33")] == t[(2, "h33")]
    assert t[(0, "s1")] == t[(1, "s1")] != t[(2, "s1")]               # another look: another unit


def test_a_hidden_unit_is_picked_up_again():
    scans = [scan(10, {"s0": "A"}), scan(11, {}, covered=["s0"]), scan(12, {"s0": "A"})]
    t = follow(scans)
    assert t[(0, "s0")] == t[(2, "s0")]


def test_one_odd_frame_does_not_end_a_unit():
    """An effect over the unit for a frame: the odd picture is its own, the unit goes on after it."""
    t = follow([scan(10, {"s0": "A"}), scan(11, {"s0": "A"}), scan(12, {"s0": "C"}), scan(13, {"s0": "A"})])
    assert t[(0, "s0")] == t[(1, "s0")] == t[(3, "s0")] != t[(2, "s0")]


def test_a_track_takes_its_commonest_name_and_reports_doubt():
    tracks = {(0, "s0"): 0, (1, "s0"): 0, (2, "s0"): 0, (0, "s1"): 1}
    names = name_tracks(tracks, {(0, "s0"): "Lulu", (1, "s0"): "Lulu", (2, "s0"): "Jax"})
    assert names == {0: ("Lulu", 2, 3)}
