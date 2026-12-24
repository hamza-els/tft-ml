"""Bench read by slot, bar or no bar (UnitReader.read_slots, unit_reader.align_slots)."""

import numpy as np

from src.vision.bench import BenchSlots
from src.vision.unit_reader import UnitReader, align_slots

CLASSES = ["Ashe", "Vi", "Component Anvil", "Artifact Anvil", "_none", "_unknown"]


class ColourModel:
    """Stands in for the network: reads the class from the crop's middle pixel (blue = class index x 20 + 20)."""
    classes = CLASSES

    def probabilities(self, crops):
        out = np.full((len(crops), len(CLASSES)), 0.02)
        for row, c in zip(out, crops):
            row[int(round(int(c[c.shape[0] // 2, c.shape[1] // 2, 0]) / 20)) - 1] = 0.9
        return out


def _frame(slots, dx=0, bench=None):
    frame = np.full((1080, 1920, 3), 100, np.uint8)
    bench = bench or BenchSlots()
    for i, name in enumerate(slots):
        x, y, w, h = bench.window(i)
        cx = x + dx + w // 2
        frame[y:y + h, cx - 40:cx + 40] = 20 * (CLASSES.index(name) + 1)
    return frame


def _reader():
    r = UnitReader.__new__(UnitReader)
    r.bench, r.classifier, r.slot_classifier = BenchSlots(), None, ColourModel()    # the unit model has no say here
    return r


SLOTS = ["Ashe", "_none", "Vi", "Component Anvil", "_none", "_none", "_unknown", "_none", "Vi"]


def test_every_slot_read_without_a_bar():
    got = _reader().read_slots(_frame(SLOTS))
    assert [g[0] for g in got] == SLOTS
    assert all(g[1] == 0.9 for g in got)


def test_slot_under_a_dark_panel_is_not_read():
    frame = _frame(SLOTS)
    x, y, w, h = BenchSlots().window(2)
    frame[y - 20:y + h + 20, x - 5:x + w + 5] = 8
    got = _reader().read_slots(frame)
    assert got[2] is None and got[0][0] == "Ashe" and got[8][0] == "Vi"


def test_shifted_bench_of_another_arena_is_found():
    known = {0: "Ashe", 2: "Vi", 8: "Vi"}
    frames = [_frame(SLOTS, dx=70)] * 2
    dx, share = align_slots(frames, known, BenchSlots(), ColourModel(), range(-100, 101, 10))
    assert abs(dx - 70) <= 30 and share == 1.0
    assert [g[0] for g in _reader().read_slots(frames[0], dx)][:3] == SLOTS[:3]


def test_someone_elses_bench_agrees_with_none_of_his():
    dx, share = align_slots([_frame(["_none"] * 9)], {0: "Ashe", 2: "Vi"}, BenchSlots(), ColourModel(), [0])
    assert share == 0.0


def test_bench_slots_stored_per_row_and_someone_elses_bench_left_out(tmp_path):
    import json
    import cv2
    from scripts.read_units import read_slots_pass
    bar = {"name": "Ashe", "p": 0.95, "star": 1, "items": []}
    plan = [dict(bar, at="s0"), dict(bar, at="s2", name="Vi"), dict(bar, at="h30", name="Vi")]
    his, other = SLOTS, ["Vi", "Vi", "_none", "Ashe"] + ["_none"] * 5
    rows = [{"frame": 1, "units_raw": plan}, {"frame": 2, "bench_raw": []},
            {"frame": 3, "bench_raw": [], "bench_away": True}, {"frame": 4, "bench_raw": [], "bench_away": True},
            {"frame": 5, "units_raw": plan}, {"frame": 6, "bench_raw": [], "bench_away": True}, {"frame": 7}]
    for f, slots, dx in ((1, his, 0), (2, his, 0), (3, his, 70), (4, his, 70), (5, his, 0), (6, other, 0), (7, his, 0)):
        cv2.imwrite(str(tmp_path / f"frame_{f:06d}.png"), _frame(slots, dx))
    n = read_slots_pass(rows, lambda f: cv2.imread(str(tmp_path / f"frame_{f:06d}.png")), _reader())
    assert n == 5
    assert [r.get("bench_slots") is not None for r in rows] == [True] * 5 + [False] * 2
    assert all([s[0] for s in r["bench_slots"]] == his for r in rows[:5])
    json.dumps(rows)


def test_away_bench_read_where_its_arena_shows(tmp_path):
    # an away fight starts on his own arena with the bench already gone, may show others' arenas in between and
    # ends in the carousel: averaged over the fight his bench matched on a third of the frames and was thrown
    # out (4U1ElMhf6m8/game_04 19970-20028)
    from scripts.read_units import read_slots_pass
    bar = {"name": "Ashe", "p": 0.95, "star": 1, "items": []}
    plan = [dict(bar, at="s0"), dict(bar, at="s2", name="Vi"), dict(bar, at="s8", name="Vi")]
    sold, empty = SLOTS[:8] + ["_none"], ["_none"] * 9

    def look(slots, dx, ground):
        f = _frame(slots, dx)
        f[(f == 100).all(axis=2)] = (100, ground, ground)          # blue 100 reads as an empty slot
        return f
    shown = {1: look(SLOTS, 0, 100), 2: look(empty, 0, 100), 3: look(empty, 0, 100), 4: look(SLOTS, 70, 180),
             5: look(sold, 70, 180), 6: look(empty, 70, 180), 7: look(["Vi"] * 9, 0, 230), 8: look(sold, 70, 180), 9: look(empty, 0, 30)}
    rows = [{"frame": 1, "units_raw": plan}] + [{"frame": f, "bench_raw": [], "bench_away": True} for f in range(2, 10)]
    read_slots_pass(rows, shown.get, _reader())
    got = {r["frame"]: [s[0] for s in r["bench_slots"]] for r in rows if r.get("bench_slots")}
    assert got == {1: SLOTS, 4: SLOTS, 5: sold, 6: empty, 8: sold}


def test_away_bench_read_on_every_look_of_the_arena_that_shows_it():
    # the "Combat" banner darkens the arena for a moment: matched there only, the rest of the fight looked like
    # another arena and was left out (Cu-Mg0jpCSs/game_02 13063-13128)
    from scripts.read_units import read_slots_pass
    bar = {"name": "Ashe", "p": 0.95, "star": 1, "items": []}
    plan = [dict(bar, at="s0"), dict(bar, at="s2", name="Vi"), dict(bar, at="s8", name="Vi")]

    def look(slots, ground):
        f = _frame(slots, 70)
        f[(f == 100).all(axis=2)] = (100, ground, ground)
        return f
    shown = {1: _frame(SLOTS, 0), 2: look(SLOTS, 130), **{f: look(SLOTS, 180) for f in (3, 4, 5)}, 6: look(["_none"] * 9, 230)}
    rows = [{"frame": 1, "units_raw": plan}] + [{"frame": f, "bench_raw": [], "bench_away": True} for f in range(2, 7)]
    assert read_slots_pass(rows, shown.get, _reader()) == 5
    assert [r["frame"] for r in rows if r.get("bench_slots")] == [1, 2, 3, 4, 5]


def _game(tmp_path, monkeypatch, reader, rows):
    """One stored game on disk whose frames all count as own-board planning, read by `reader`."""
    import json

    import cv2
    from scripts import read_units
    (tmp_path / "game_00").mkdir()
    for r in rows:
        cv2.imwrite(str(tmp_path / "game_00" / f"frame_{r['frame']:06d}.jpg"), _frame(SLOTS), [cv2.IMWRITE_JPEG_QUALITY, 100])
    states = tmp_path / "game_00.jsonl"
    states.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    read_units.fit_path(states).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(read_units, "_READER", reader)
    monkeypatch.setattr(read_units, "game_bench", lambda _: BenchSlots())
    monkeypatch.setattr(read_units, "home_board_rows", lambda rows: [True] * len(rows))
    monkeypatch.setattr(read_units, "planning_rows", lambda rows, **_: [True] * len(rows))
    monkeypatch.setattr(read_units, "is_planning", lambda frame, **_: True)
    monkeypatch.setattr(read_units, "_frame_clf", lambda: None)
    reader.read = lambda frame, bench_only=False: [{"at": "s0", "name": "Ashe", "p": 0.95, "star": 1, "items": []}]
    reader.read_counter = lambda frame: [1, 1]

    def run(**kw):
        msg = read_units.process_game(str(states), str(tmp_path), False, progress=False, **kw)
        return msg, [json.loads(line) for line in states.read_text(encoding="utf-8").splitlines()]
    return run


ROWS = [{"frame": f, "in_game": True, "timer_fill": 0.5, "stage": 2, "round_num": 1} for f in (1, 2)]


def test_a_normal_read_also_reads_the_bench_by_slot(tmp_path, monkeypatch):
    _, rows = _game(tmp_path, monkeypatch, _reader(), ROWS)()
    assert [[s[0] for s in r["bench_slots"]] for r in rows] == [SLOTS, SLOTS]


def test_reading_the_missing_frames_leaves_no_row_without_its_slots(tmp_path, monkeypatch):
    read = dict(ROWS[0], units_raw=[])
    _, rows = _game(tmp_path, monkeypatch, _reader(), [read, ROWS[1]])(only_missing=True)
    assert rows[0]["units_raw"] == [] and all(r["bench_slots"] for r in rows)


def test_each_own_frame_is_opened_once(tmp_path, monkeypatch):
    # opening a picture takes 12 ms: the units and the bench by slot are read off the same one (2026-12-24)
    from collections import Counter
    from scripts import read_units
    rows = [dict(ROWS[0]), dict(ROWS[1], sell_price=2)]
    run, opened, real = _game(tmp_path, monkeypatch, _reader(), rows), Counter(), read_units.cv2.imread
    monkeypatch.setattr(read_units.cv2, "imread", lambda p, *a: opened.update([p[-10:]]) or real(p, *a))
    monkeypatch.setattr("src.vision.grab.grab_slot", lambda frame, offset: 4)
    msg, got = run()
    assert set(opened.values()) == {1} and len(opened) == 2
    assert [[s[0] for s in r["bench_slots"]] for r in got] == [SLOTS, SLOTS] and "bench by slot on 2" in msg
    assert [r.get("grab_slot") for r in got] == [None, 4]


def test_without_a_slot_model_the_units_are_read_as_before(tmp_path, monkeypatch):
    reader = _reader()
    reader.slot_classifier = None
    run = _game(tmp_path, monkeypatch, reader, ROWS)
    msg, rows = run()
    assert all(r["units_raw"] and "bench_slots" not in r for r in rows)
    msg, _ = run(slots_only=True)
    assert "no bench-slot model" in msg


def test_the_reader_loads_the_slot_model_only_when_there_is_one(tmp_path, monkeypatch):
    from src.vision import unit_reader
    made = []
    monkeypatch.setattr(unit_reader, "UnitClassifier", lambda *a: made.append(a) or ColourModel())
    monkeypatch.setattr(unit_reader, "SLOT_WEIGHTS", tmp_path / "none.pt")
    assert UnitReader().slot_classifier is None and made == [()]
    (tmp_path / "slots.pt").write_bytes(b"")
    monkeypatch.setattr(unit_reader, "SLOT_WEIGHTS", tmp_path / "slots.pt")
    assert UnitReader().slot_classifier is not None and made[-1] == (tmp_path / "slots.pt",)


class Tolerant(ColourModel):
    """The white frame crosses some shifted crops: those read as _unknown."""
    def probabilities(self, crops):
        return super().probabilities([np.full_like(c, 120) if c[c.shape[0] // 2, c.shape[1] // 2, 0] > 130 else c for c in crops])


def test_framed_slot_stored_while_the_sell_panel_is_up():
    import cv2
    from scripts.read_units import read_slots_pass
    from src.vision.grab import BOTTOM, LEFT, PITCH, WIDTH

    def framed(slot, dx=0):
        f = _frame(SLOTS, dx)
        x = LEFT + dx + PITCH * slot
        cv2.rectangle(f, (x, 730), (x + WIDTH, BOTTOM[0] + 10), (255, 255, 255), 5)
        return f
    bar = {"name": "Ashe", "p": 0.95, "star": 1, "items": []}
    plan = [dict(bar, at="s0"), dict(bar, at="s2", name="Vi"), dict(bar, at="s8", name="Vi")]
    shown = {1: framed(4), 2: framed(4), 3: _frame(SLOTS), 4: _frame(SLOTS, 70), 5: framed(6, 70)}
    rows = [{"frame": 1, "units_raw": plan}, {"frame": 2, "bench_raw": [], "sell_price": 3},
            {"frame": 3, "bench_raw": [], "sell_price": 3},
            {"frame": 4, "bench_raw": [], "bench_away": True}, {"frame": 5, "bench_raw": [], "bench_away": True, "sell_price": 1}]
    reader = _reader()
    reader.slot_classifier = Tolerant()
    read_slots_pass(rows, shown.get, reader)
    # only with the panel up; nothing framed = not stored; on another arena where its bench is
    assert {r["frame"]: r["grab_slot"] for r in rows if "grab_slot" in r} == {2: 4, 5: 6}
