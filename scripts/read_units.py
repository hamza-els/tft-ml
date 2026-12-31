"""
Read the player's board and bench units into existing state files.

Usage:
    python scripts/read_units.py --frames ~/tft_frames_temp/VOD_ID \
        --states data/processed/state_vectors/VOD_ID

For every own-board planning frame (the only frames where the units on
screen are the player's own and standing on their hexes), adds

    units_raw: [{"at": "h25", "name": "Ashe", "p": 0.97, "star": 2, "items": [...]}, ...]
    board_counter: [units, team size]   the game's own counter (src/vision/board_counter.py)
    traits_raw: {"traits": {"Jazz": 3, ...}, "more": 2, "unread": 0}   the trait panel (src/vision/trait_panel.py;
                                        only for sets with templates; null = no panel seen)

to the row in game_XX.jsonl (see src/vision/unit_reader.py). Rows that were
not read have no units_raw; units_raw = [] means read and empty. Own-board frames
that are not planning (combat, a round's first instant) get the bench only:

    bench_raw: [{"at": "s3", ...}, ...]   (Hamza, 2026-11-25: the bench still changes in combat)

and so do fights on someone else's board (the player's own bench is still at the bottom
when he is the visitor), marked `bench_away: true`; cleaning uses those only where they
agree with his own bench (a fight he is only watching shows someone else's).
--bench-only redoes just the bench readings of frames without units_raw (no board re-read).
--missing reads only own-board planning frames that have no units_raw yet (frames freed by a
change to the planning rules); the other rows keep their units.

Every row with a unit reading then also gets the bench read by slot, health bar or not (the
game hides most bench bars mid-fight), by its own model (assets/bench_slot_classifier.pt;
train_unit_classifier.py --auto-bench; without the file this step is skipped):

    bench_slots: [["Ashe", 0.98], ["_none", 1.0], null, ...]   one per slot, null = under a tooltip

--slots-only does just that.

These are single-frame readings. scripts/clean_states.py turns them into the
cleaned `board` / `bench` of every frame (noise smoothed out over time,
checked against the player's level, carried through combat).

Re-run after retraining the classifier or rebuilding the item templates.
Each game's bench geometry (src/vision/bench.py fit_bench; some arenas move the bench) is
measured once, on the first read, into game_XX.bench.json, and reused after (~0.5 s a game:
it decodes planning frames only until it has enough bars). --fit-only (re)measures it and
reads nothing; --refit-bench measures it again before reading.
--jobs N reads N games at once (one worker process each; games are independent).
Don't run it on a VOD that another job is still writing.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
from tqdm import tqdm

from src.utils.config import vision_cfg
from src.utils.fast_cores import use_fast_cores
from src.vision.bench import BenchSlots, fit_bench, fit_path, game_bench, spread_order
from src.vision.arena import combat_vetoed, home_board_rows, is_planning, planning_rows, pve_round
from src.utils.frames import frame_name


_READER = None


def _reader():
    """
    One UnitReader per process (models load once per worker). Imported here so that with
    --jobs the parent, which only hands out games, doesn't load torch (~1.5 GB of commit).
    """
    global _READER
    if _READER is None:
        from src.vision.unit_reader import UnitReader
        _READER = UnitReader()
    return _READER


_FRAME_CLF = None


def _frame_clf():
    """The planning-or-combat frame classifier, if trained (one per process)."""
    global _FRAME_CLF
    if _FRAME_CLF is None:
        from src.vision.frame_classifier import FrameClassifier
        _FRAME_CLF = FrameClassifier() if FrameClassifier.available() else False
    return _FRAME_CLF or None


_PANEL = None


def _traits(frame) -> dict:
    """{"traits_raw": what the trait panel shows}, or {} for a set without panel templates."""
    global _PANEL
    if _PANEL is None:
        from src.vision.trait_panel import TraitPanel
        _PANEL = TraitPanel() if TraitPanel.available() else False
    return {"traits_raw": _PANEL.read(frame)} if _PANEL else {}


THREADS = 4               # frames of a game read at once (units)
AWAY_PICKS = 6            # frames of an away fight looked through for the one showing his bench
SLOT_AGREE = 0.6          # share of his known bench units an away fight's bench must show to be taken as his
                          # (half is not enough: with two units a neighbour's slot fits one by chance)


def read_row_slots(row: dict, frame, reader, dx: int = 0) -> None:
    """The bench by slot off one frame, into the row; while the sell panel is up also the slot framed under
    the cursor (src/vision/grab.py)."""
    from src.vision.grab import grab_slot
    row.pop("grab_slot", None), row.pop("bench_dx", None)
    if dx:
        row["bench_dx"] = dx                             # where the bench is on this arena (check_states.py draws it there)
    row["bench_slots"] = reader.read_slots(frame, dx) if dx else reader.read_slots(frame)
    slot = grab_slot(frame, reader.bench.offset + dx) if row.get("sell_price") is not None else None
    if slot is not None:
        row["grab_slot"] = slot


def read_slots_pass(rows: list[dict], load, reader, fresh: set = frozenset()) -> int:
    """
    `bench_slots` for every row with a unit reading (UnitReader.read_slots: the bench by slot, no
    health bar needed). load(frame number) -> image or None. On another player's arena the bench can
    sit sideways off: each run of away frames is lined up with his last known bench (unit_reader.align_slots)
    on the frame that shows it best, and read on the frames of that arena; left out when none matches it (a
    fight he only watches).
    Rows with the sell panel up also get `grab_slot`, the slot framed under the cursor, when one is.
    fresh: own-board frames whose bench was read just before (process_game), not opened again.
    Returns the number of rows read, those included.
    """
    from src.vision.bench import BENCH_OBJECTS
    from src.vision.unit_reader import SAME_ARENA, align_slots, scenery, scenery_change
    for r in rows:
        if r["frame"] not in fresh:
            r.pop("bench_slots", None), r.pop("grab_slot", None), r.pop("bench_dx", None)
    todo = [r for r in rows if r.get("units_raw") is not None or r.get("bench_raw") is not None]
    known, n, k = {}, 0, 0
    while k < len(todo):
        r = todo[k]
        if not r.get("bench_away"):
            if r.get("units_raw") is not None:
                known = {int(u["at"][1:]): u["name"] for u in r["units_raw"]
                         if u["at"][0] == "s" and u.get("name") and u["name"] != "_unknown"}
            frame = None if r["frame"] in fresh else load(r["frame"])
            if frame is not None:
                read_row_slots(r, frame, reader)
            n += frame is not None or r["frame"] in fresh
            k += 1
            continue
        end = k
        while end < len(todo) and todo[end].get("bench_away"):
            end += 1
        run, k = todo[k:end], end
        if not known:
            continue
        # the fight starts on his own arena, its bench already gone, may show other arenas in between and ends
        # in the carousel: one frame that shows his bench is enough, and tells the arena to read it on
        anchors = []                                    # (share, index in run, shift)
        for q in sorted({round(i * (len(run) - 1) / (AWAY_PICKS - 1)) for i in range(AWAY_PICKS)}):
            frame = load(run[q]["frame"])
            if frame is not None:
                dx, share = align_slots([frame], known, reader.bench, reader.slot_classifier)
                if share >= SLOT_AGREE:
                    anchors.append((share, q, dx))
        # best first; the others for the looks of the arena it doesn't cover (the "Combat" banner darkens it)
        for _, q, dx in sorted(anchors, key=lambda a: (-a[0], a[1])):
            if run[q].get("bench_slots"):
                continue
            for part in (run[q:], run[:q][::-1]):       # from that frame on, then back
                arena = scenery(load(run[q]["frame"]))
                for x in part:
                    frame = None if x.get("bench_slots") else load(x["frame"])
                    here = None if frame is None else scenery(frame)
                    if here is None or scenery_change(arena, here) >= SAME_ARENA:
                        continue
                    read_row_slots(x, frame, reader, dx)
                    arena = here
                    n += 1
        last = next((x["bench_slots"] for x in reversed(run) if x.get("bench_slots")), [])
        known = {i: s[0] for i, s in enumerate(last) if s and s[0] not in ("_none", "_unknown", *BENCH_OBJECTS)} or known
    return n


def read_row_units(row: dict, frame, reader, planned: bool, away: bool = False) -> str:
    """
    The units and what goes with them, off one opened frame into its row: "read" (board and bench) or "bench".
    planned: the rows say it is his own board in planning; away: a fight on another board.
    """
    if not planned:
        row["bench_raw"] = reader.read(frame, bench_only=True)
        if away:
            row["bench_away"] = True
        return "bench"
    # Re-checked on the frame: states extracted before the "Combat"
    # banner check existed still count those frames as planning.
    pve = pve_round(row.get("stage"), row.get("round_num"))
    far_half_clear = is_planning(frame)                  # the usual rule (no bars on the far half)
    if not (far_half_clear or (pve and is_planning(frame, pve=True))):
        row["planning"] = False
        row["bench_raw"] = reader.read(frame, bench_only=True)
        return "bench"
    row["planning"] = far_half_clear
    counter = reader.read_counter(frame)
    if pve and not far_half_clear and not (counter and counter[1] is not None):
        # PvE round: only frames showing the planning-only "units / team size" counter
        # (arena.planning_rows); in a fight the monsters' bars don't tell it apart
        row["board_counter"] = counter
        row["bench_raw"] = reader.read(frame, bench_only=True)
        return "bench"
    # The frame classifier vetoes a fight that passed the rules for an instant, unless the
    # planning-only "units / team size" counter is up (arena.combat_vetoed, also read by
    # arena.planning_rows); a vetoed frame's units are not read.
    clf = _frame_clf()
    if clf is not None:
        row["combat_p"] = round(clf.combat_p([frame])[0], 3)
        if combat_vetoed(row["combat_p"], counter):
            row["board_counter"] = counter
            row["bench_raw"] = reader.read(frame, bench_only=True)
            return "bench"
    row["units_raw"] = reader.read(frame)
    row.update(_traits(frame))
    row["board_counter"] = counter
    return "read"


def read_freed_units(row: dict, frame, reader) -> None:
    """The units of a frame read_row_units left out for its picture, but that is planning by its round (arena.planning_rows)."""
    row.pop("bench_raw", None)
    row.pop("bench_away", None)
    row["units_raw"] = reader.read(frame)
    row.update(_traits(frame))
    if row.get("board_counter") is None:       # not read on a frame that failed the far-half rule
        row["board_counter"] = reader.read_counter(frame)


def process_game(states_path: str, vod_dir_path: str, light: bool, progress: bool = True,
                 bench_pass: bool = False, fit_only: bool = False, refit_bench: bool = False,
                 only_missing: bool = False, slots_only: bool = False) -> str:
    """Read (or with light, refresh) the units of one game's state file; returns a summary line."""
    states, vod_dir = Path(states_path), Path(vod_dir_path)
    reader = _reader() if not fit_only else None
    rows = [json.loads(line) for line in states.read_text(encoding="utf-8").splitlines() if line]
    in_game = sorted((r for r in rows if r.get("in_game")), key=lambda r: r["frame"])
    if not any(r.get("timer_fill") is not None for r in in_game):
        return f"  {states.name}: no timer readings - run scripts/backfill_states.py first"
    homes, plans = home_board_rows(in_game), planning_rows(in_game, pve_candidates=True)
    stage2 = {r["frame"] for r in in_game if (r.get("stage") or 0) >= 2}
    wanted = {r["frame"] for r, home, plan in zip(in_game, homes, plans) if home and plan}
    # the rest of the own-board frames: the bench only (combat)
    bench_wanted = {r["frame"] for r, home, plan in zip(in_game, homes, plans)
                    if home and not plan and r.get("stage") is not None}
    # fights on another board: his bench when he is the visitor (stage 1 has no away fights)
    away_wanted = {r["frame"] for r, home, plan in zip(in_game, homes, plans)
                   if not home and not plan and r.get("stage") not in (None, 1)}
    if not light:
        # this game's bench geometry (some arenas move the bench: src/vision/bench.py)
        fit_file = fit_path(states)
        # measured once per game: the arena doesn't change with a retrained model
        if fit_file.exists() and not (fit_only or refit_bench):
            reader.bench = game_bench(states)
        else:
            # own-board planning frames from stage 2 on (more units on the bench), spread over
            # the game, decoded only until the fit has enough bars (fit_bench, ~15-25 frames)
            later = sorted(f for f in wanted if f in stage2) or sorted(wanted)
            fit = fit_bench(cv2.imread(str(vod_dir / states.stem / frame_name(f)))
                            for f in spread_order(later))
            fit_file.write_text(json.dumps(fit), encoding="utf-8")
            if fit_only:
                return f"  {states.name}: bench fit {fit}"
            reader.bench = BenchSlots.fitted(fit)
    def load(f):
        return cv2.imread(str(vod_dir / states.stem / frame_name(f)))

    if slots_only:
        if reader.slot_classifier is None:
            return f"  {states.name}: no bench-slot model (assets/bench_slot_classifier.pt), nothing read"
        n = read_slots_pass(rows, load, reader)
        states.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return f"  {states.name}: bench read by slot on {n} frames"
    bar = tqdm(rows, desc=states.stem, unit="row", dynamic_ncols=True, smoothing=0, mininterval=1.0,
               disable=not progress)
    read = missing = 0
    if light:
        covered_n = 0
        for row in bar:
            if row.get("units_raw") is None:
                continue
            frame = cv2.imread(str(vod_dir / states.stem / frame_name(row['frame'])))
            if frame is None:
                missing += 1
                continue
            row["board_counter"] = reader.read_counter(frame)
            row.update(_traits(frame))
            covered = set(reader.covered(frame))
            kept = [u for u in row["units_raw"] if u["at"] not in covered and not u.get("covered")]
            row["units_raw"] = kept + [{"at": at, "covered": True} for at in sorted(covered)]
            covered_n += len(covered)
            read += 1
        states.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return (f"  {states.name}: counter and tooltips read on {read} frames "
                f"({covered_n} positions under a tooltip), {missing} frames missing")
    benched = 0
    if bench_pass:
        for row in bar:
            if row.get("units_raw") is not None:
                continue
            row.pop("bench_raw", None)
            row.pop("bench_away", None)
            f = row["frame"]
            if f not in wanted | bench_wanted | away_wanted:
                continue
            frame = cv2.imread(str(vod_dir / states.stem / frame_name(f)))
            if frame is None:
                missing += 1
                continue
            row["bench_raw"] = reader.read(frame, bench_only=True)
            if f in away_wanted:
                row["bench_away"] = True
            benched += 1
        states.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return f"  {states.name}: bench only on {benched} frames ({missing} missing)"

    def look(row) -> str | None:
        """Read one row's frame into the row: "read", "bench" (bench only), "missing" (no frame), None (not wanted)."""
        f = row["frame"]
        if only_missing and (row.get("units_raw") is not None or f not in wanted):
            return None
        for k in ("units_raw", "board_counter", "bench_raw", "bench_away", "traits_raw"):
            row.pop(k, None)
        if f not in wanted and f not in bench_wanted and f not in away_wanted:
            return None
        frame = load(f)
        if frame is None:
            return "missing"
        came_to = read_row_units(row, frame, reader, f in wanted, f in away_wanted)
        if reader.slot_classifier is not None and not row.get("bench_away"):
            read_row_slots(row, frame, reader)               # here, while the frame is open
            fresh.add(f)
        return came_to

    def look_again(row) -> bool:
        """Read the units of a frame freed below."""
        frame = load(row["frame"])
        if frame is None:
            return False
        read_freed_units(row, frame, reader)
        return True

    # Frames don't depend on each other: THREADS are read at once (decoding, OpenCV and the GPU leave Python's lock)
    fresh: set = set()                                                  # frames whose bench was read by slot too
    _traits(np.zeros((1080, 1920, 3), np.uint8)), _frame_clf()          # loaded before the threads share them
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        done: Counter = Counter()
        for came_to in pool.map(look, rows):
            done[came_to] += 1
            bar.update()
        # frames that failed on the picture (far-half bars, banner, veto) between two planning frames
        # of their round are planning after all (arena._lift_bracketed); the frame model's veto and
        # the counter are only known once read above, so frames freed by them are read now
        lifted = {r["frame"] for r, home, plan in zip(in_game, homes, planning_rows(in_game))
                  if home and plan and r.get("units_raw") is None}
        read = done["read"] + sum(pool.map(look_again, [r for r in rows if r["frame"] in lifted]))
    bar.close()
    benched, missing = done["bench"], done["missing"]
    # the whole game, also after --missing: an away fight is lined up with the bench read before it
    slots = read_slots_pass(rows, load, reader, fresh) if reader.slot_classifier is not None else 0
    states.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return (f"  {states.name}: {len(rows)} rows, units read on {read}, bench only on {benched}, "
            f"bench by slot on {slots}, {missing} frames missing")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, help="VOD frame folder containing game_XX/")
    parser.add_argument("--states", required=True, help="Folder of game_XX.jsonl files")
    parser.add_argument("--light", "--counter-only", dest="light", action="store_true",
                        help="On frames whose units were already read, only (re)read the board counter "
                             "and which positions are under a tooltip (no re-classifying)")
    parser.add_argument("--bench-only", action="store_true",
                        help="Only (re)read the bench on frames without units_raw (combat, away fights)")
    parser.add_argument("--fit-only", action="store_true",
                        help="Only fit each game's bench geometry (game_XX.bench.json), no reading")
    parser.add_argument("--refit-bench", action="store_true",
                        help="Measure each game's bench geometry again instead of reusing game_XX.bench.json")
    parser.add_argument("--missing", action="store_true",
                        help="Only read own-board planning frames that have no units_raw yet")
    parser.add_argument("--slots-only", action="store_true",
                        help="Only (re)read the bench by slot (bench_slots) on frames that have a unit reading")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Games read in parallel, one worker process each (models load per worker)")
    args = parser.parse_args()
    use_fast_cores()

    vod_dir = str(Path(args.frames).expanduser())
    games = [str(p) for p in sorted(Path(args.states).glob("game_??.jsonl"))]
    if args.jobs <= 1:
        for g in games:
            print(process_game(g, vod_dir, args.light, bench_pass=args.bench_only, fit_only=args.fit_only,
                               refit_bench=args.refit_bench, only_missing=args.missing, slots_only=args.slots_only))
        return
    # Whole games per worker: each file is read and written by one process only.
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=use_fast_cores) as pool:
        futures = [pool.submit(process_game, g, vod_dir, args.light, False, args.bench_only, args.fit_only,
                               args.refit_bench, args.missing, args.slots_only) for g in games]
        for f in futures:
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
