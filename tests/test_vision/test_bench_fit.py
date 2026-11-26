"""Per-game bench geometry (src/vision/bench.py): fit_bench and the bar-less window."""

import src.vision.bench as bench_mod
from src.vision.bench import BenchSlots, fit_bench
from src.vision.board import BAR_WIDTH, BADGE_ABOVE, WINDOW_MARGIN
from src.vision.unit_bar import Bar, expected_left


def test_fitted_bench_moves_the_slots():
    base, moved = BenchSlots(), BenchSlots.fitted({"offset": 35.0, "pitch_adjust": -1.0, "bar_top": 700})
    assert moved.center_x(0) == base.center_x(0) + 35.0
    assert moved.center_x(8) == base.center_x(8) + 35.0 - 8.0
    assert BenchSlots.fitted(None).center_x(4) == base.center_x(4)


def test_barless_window_is_the_window_of_the_bar_the_slot_would_have():
    bench = BenchSlots.fitted({"offset": 10.0, "pitch_adjust": 0.0, "bar_top": 690})
    left = int(round(expected_left(bench.center_x(3))))
    assert bench.window(3) == bench.window(3, Bar(left, left + BAR_WIDTH, 690))
    x, y, w, h = bench.window(3)
    assert y == 690 - BADGE_ABOVE - WINDOW_MARGIN
    assert abs((x + w / 2) - (left + BAR_WIDTH / 2)) <= 1


def _fake_offsets(per_frame):
    def offsets(frame, bench=None, tops=None):
        out = per_frame[frame]
        if tops is not None:
            tops.extend(700 for _ in out)
        return out
    return offsets


def test_fit_finds_offset_and_spacing(monkeypatch):
    # bars 20 px right at slot 0, 4 px right at slot 8: offset 20, spacing 2 px narrower
    frames = list(range(6))
    data = {f: [(k, 20.0 - 2.0 * k) for k in range(9)] for f in frames}
    monkeypatch.setattr(bench_mod, "bench_bar_offsets", _fake_offsets(data))
    fit = fit_bench(frames)
    assert abs(fit["offset"] - 20.0) < 0.2 and abs(fit["pitch_adjust"] + 2.0) < 0.05
    assert fit["bar_top"] == 700 and fit["bars"] == 54


def test_fit_needs_enough_bars(monkeypatch):
    monkeypatch.setattr(bench_mod, "bench_bar_offsets", _fake_offsets({0: [(0, 30.0)] * 5}))
    assert fit_bench([0]) == {"offset": 0.0, "pitch_adjust": 0.0, "bar_top": None, "bars": 5}


def test_fit_with_bars_in_few_slots_moves_only(monkeypatch):
    monkeypatch.setattr(bench_mod, "bench_bar_offsets", _fake_offsets({0: [(0, 30.0)] * 10 + [(1, 34.0)] * 10}))
    fit = fit_bench([0])
    assert fit["pitch_adjust"] == 0.0 and 30.0 <= fit["offset"] <= 34.0


def test_spread_order_covers_the_game_in_every_prefix():
    from src.vision.bench import spread_order
    order = spread_order(list(range(100)), 40)
    assert len(order) == len(set(order)) == 40
    assert order[0] == 50 and set(order[:3]) == {50, 25, 75}
    assert spread_order([], 40) == [] and spread_order([7], 40) == [7]


def test_fit_stops_decoding_once_it_has_enough(monkeypatch):
    from src.vision.bench import FIT_ENOUGH
    data = {f: [(k, 10.0) for k in range(9)] for f in range(40)}
    monkeypatch.setattr(bench_mod, "bench_bar_offsets", _fake_offsets(data))
    used = []
    def frames():
        for f in range(40):
            used.append(f)
            yield f
    fit = fit_bench(frames())
    assert len(used) == -(-FIT_ENOUGH // 9) and abs(fit["offset"] - 10.0) < 0.1
