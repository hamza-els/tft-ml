from src.models.next_action.windows import decisions


def _rows(frames_rounds):
    return [{"frame": f, "stage": s, "round_num": r} for f, (s, r) in frames_rounds]


ROWS = _rows([(f, (2, 1)) for f in range(1, 21)] + [(f, (2, 2)) for f in range(21, 31)])


def act(kind, frame, **kw):
    return {"kind": kind, "state_frame": frame, "frame": frame + 1, "confirmed": True, **kw}


def at(out, frame):
    return [d["targets"] for d in out if d["frame"] == frame][0]


BUY, SELL, XP, ROLL, END = ("buy", "Zac"), ("sell", "Yorick", 1), ("buy_xp",), ("reroll",), ("end",)
EQUIP = ("equip", "B.F. Sword", "Zac")

ACTIONS = [act("buy", 2, name="Zac"), act("sell", 4, name="Yorick", star=1), act("reroll", 6), act("buy_xp", 8),
           act("equip", 10, item="B.F. Sword", name="Zac", star=1)]


def test_everything_before_the_next_reroll_is_right_in_any_order():
    out = decisions(ROWS, ACTIONS, "shared")
    assert at(out, 2) == {BUY, SELL}
    assert at(out, 4) == {SELL}
    assert at(out, 6) == {ROLL}             # only once the shop is done with
    assert at(out, 8) == {XP, EQUIP}
    assert at(out, 10) == {EQUIP}


def test_with_own_windows_an_equip_may_come_before_the_reroll():
    out = decisions(ROWS, ACTIONS, "own")
    assert at(out, 2) == {BUY, SELL, EQUIP}
    assert at(out, 6) == {ROLL, EQUIP}
    assert at(out, 8) == {XP, EQUIP}


def test_each_round_ends_with_nothing_left_to_do():
    out = decisions(ROWS, ACTIONS, "shared")
    assert at(out, 20) == {END} and at(out, 30) == {END}


def test_what_is_undone_in_its_window_never_happened():
    there_and_back = [act("to_board", 2, name="Vi", star=1), act("to_bench", 3, name="Vi", star=1), act("buy", 4, name="Zac"),
                      act("sell", 5, name="Zac", star=1), act("buy_xp", 7)]
    out = decisions(ROWS, there_and_back, "shared")
    assert [d["frame"] for d in out] == [7, 20, 30] and at(out, 7) == {XP}
    # across a reroll the shop was another one: both count
    out = decisions(ROWS, [act("buy", 2, name="Zac"), act("reroll", 3), act("sell", 5, name="Zac", star=1)], "shared")
    assert at(out, 2) == {BUY} and at(out, 5) == {("sell", "Zac", 1)}


def test_a_choice_closes_the_window():
    pick = act("pick_augment", 5, name="Silver Spoon", options=["Silver Spoon", "Max Build"])
    out = decisions(ROWS, [act("buy", 2, name="Zac"), pick, act("buy_xp", 9)], "shared")
    assert at(out, 2) == {BUY} and at(out, 5) == {("pick", "Silver Spoon")} and at(out, 9) == {XP}


def test_what_is_no_decision_or_not_sure_is_left_out():
    out = decisions(ROWS, [act("income", 2, gold=3), act("move_bench", 3, name="Vi"), dict(act("buy", 4, name="Zac"), confirmed=False)], "shared")
    assert [d["frame"] for d in out] == [20, 30]


def test_what_was_done_before_in_the_round_is_told():
    out = decisions(ROWS, ACTIONS, "shared")
    assert [d["before"] for d in out if d["frame"] == 8] == [[BUY, SELL, ROLL]]
    assert [d["before"] for d in out if d["frame"] == 30] == [[]]


def test_a_buy_belongs_to_the_last_state_that_still_shows_its_card():
    # v2954337946/game_00 at 1650: the card leaves the shop a quarter second before the gold falls
    rows = _rows([(f, (2, 1)) for f in range(1, 11)])
    for r in rows:
        r["shop_slots"] = ["Zac", "Vi"] if r["frame"] <= 4 else [None, "Vi"]
    out = decisions(rows, [act("buy", 6, name="Zac"), act("buy_xp", 5)], "shared")
    assert at(out, 4) == {BUY, XP} and at(out, 5) == {XP}
    # never across a reroll: that was another shop's card
    out = decisions(rows, [act("reroll", 5), act("buy", 6, name="Zac")], "shared")
    assert at(out, 6) == {BUY}


def test_for_playing_a_round_is_over_right_after_its_last_action():
    out = decisions(ROWS, ACTIONS, "play")
    assert at(out, 2) == {BUY, SELL} and at(out, 10) == {EQUIP}              # else as "shared"
    ends = [d for d in out if d["targets"] == {END}]
    assert [(d["frame"], d["round"]) for d in ends] == [(11, (2, 1)), (21, (2, 2))]          # what the last action left; nothing done: the round's first state
    assert len(ends[0]["before"]) == 5


def test_a_round_nothing_was_done_in_ends_where_he_first_sees_his_board():
    rows = [{**r, "planning": r["frame"] >= 24, "home_board": r["frame"] >= 25} for r in ROWS]
    assert [d["frame"] for d in decisions(rows, [], "play")] == [1, 25]
