"""
Clean extracted state sequences and print a quality report per game.

Usage:
    python scripts/clean_states.py --states data/processed/state_vectors/VOD_ID

Input:   <states>/game_XX.jsonl          (from scripts/extract_states.py)
Output:  <states>/game_XX.clean.jsonl    (misreads fixed, gaps forward-filled,
                                          board/bench filled from units_raw; only his own
                                          game: sequence.own_span drops the previous game's
                                          tail and another player's HUD after he is out)

Games of another mode (sequence.special_mode: Choncc's Treasure) get no
cleaned file but <states>/game_XX.excluded.json saying why, so they never
reach the dataset.

The report shows how often each value was read and how many readings broke
the game's rules — a quick check that the OCR regions are still calibrated.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from src.state.sequence import clean_game, own_span, quality_report, special_mode
from src.utils import paths
from src.utils.fast_cores import use_fast_cores


def clean_file(path: Path, augment_labels: dict, overlay: dict) -> str:
    """Clean one game's state file into game_XX.clean.jsonl; returns what there is to say about it."""
    lines: list[str] = []
    say = lines.append
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    rows = sorted((r for r in rows if r.get("in_game")), key=lambda r: r["frame"])
    if not rows:
        say(f"{path.name}: no in-game frames")
        return "\n".join(lines)
    # only his own game: not the previous game's tail, not another player's HUD after he is out
    start, end, reason = own_span(rows)
    if start or end < len(rows):
        say(f"{path.name}: own game = rows {start}-{end} of {len(rows)}"
              + (f" (frames {rows[start]['frame']}-{rows[end - 1]['frame']})" if end > start else "")
              + (f"; cut at {reason}" if reason else ""))
    rows = rows[start:end]
    if not rows:
        return "\n".join(lines)
    # Not a normal game (Choncc's Treasure: other rules): no cleaned file, so no dataset entry;
    # a note says why (Hamza, 2026-11-24: never to be included).
    out = path.with_name(path.stem + ".clean.jsonl")
    note = path.with_name(path.stem + ".excluded.json")
    mode, why = special_mode(rows)
    if mode:
        out.unlink(missing_ok=True)
        note.write_text(json.dumps({"mode": mode, "evidence": why}) + "\n", encoding="utf-8")
        say(f"{path.name}: EXCLUDED, {mode} game ({why})")
        return "\n".join(lines)
    note.unlink(missing_ok=True)
    label = augment_labels.get(f"{path.parent.name}/{path.stem}")
    seen = overlay.get(path.stem) or {}
    if label is None and seen.get("augments"):
        label = {"augments": seen["augments"], "tiers": [], "typed": True}
    elif label is None and seen.get("taken"):
        # no overlay: the bar's icons, named among the augments he was offered (src/vision/augment_offers.py)
        slots = {int(k): n for k, n in seen["taken"].items()}
        label = {"augments": [slots.get(k, "_unknown") for k in range(max(slots) + 1)], "tiers": []}
    cleaned = clean_game(rows, label, seen)
    for r in cleaned:
        r["portal"] = seen.get("portal")
        r["augment_source"] = ("label" if augment_labels.get(f"{path.parent.name}/{path.stem}")
                               else "overlay" if seen.get("augments") else "offers" if seen.get("taken") else "icons")
    out.write_text("".join(json.dumps(r) + "\n" for r in cleaned), encoding="utf-8")

    rep = quality_report(rows, cleaned)
    say(f"\n{path.name}: {rep['frames']} frames, bottom bar visible in {rep['bottom_bar_visible']}")
    say(f"  start {rep['first']}")
    say(f"  end   {rep['last']}")
    for field, stats in rep["fields"].items():
        rate = "  n/a" if stats["read_rate"] is None else f"{stats['read_rate'] * 100:5.1f}%"
        say(f"  {field:<11} read {rate}   corrected {stats['misreads_corrected']}")
    u = rep["units"]
    if u["frames_read"]:
        say(f"  units       read on {u['frames_read']} planning frames; flickers filled {u['units_filled']}, "
              f"removed {u['units_removed']}, renamed {u['names_changed']}; "
              f"over the team size on {u['over_level_frames']} frames ({u['units_dropped_level']} units dropped); "
              f"trait/item team-size bonus on {u['team_size_bonus_frames']} frames")
        say(f"              board counter: team size on {u['team_size_from_counter']} frames, "
              f"unit count on {u['units_from_counter']} (counter shows more units than read on "
              f"{u['counter_more_than_read']}; {u['units_carried']} units carried forward); "
              f"{u['covered_filled']} readings under tooltips filled from neighbours; "
              f"loose bars kept {u['loose_kept']}, dropped {u['loose_dropped']}")
    else:
        say("  units       not read (run scripts/read_units.py)")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", required=True, help="Folder of game_XX.jsonl files")
    parser.add_argument("--jobs", type=int, default=1, help="Games cleaned at once, a process each")
    args = parser.parse_args()
    use_fast_cores()

    files = sorted(Path(args.states).glob("game_??.jsonl"))       # not .clean / .actions
    if not files:
        sys.exit(f"No game_*.jsonl files in {args.states}")

    labels_path = paths.REPO / "data" / "processed" / "augment_labels.json"
    augment_labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {}
    # The stream overlay's augment list (scripts/read_augment_overlay.py), typed by the streamer's
    # team: in bar order on 18 of 19 games checked. Used where Hamza hasn't labelled the game;
    # his label wins where both exist.
    overlay_path = Path(args.states) / "augment_overlay.json"
    overlay = json.loads(overlay_path.read_text(encoding="utf-8")) if overlay_path.exists() else {}
    n = len(files)
    if args.jobs <= 1:
        for path in files:
            print(clean_file(path, augment_labels, overlay))
        return
    with ProcessPoolExecutor(max_workers=min(args.jobs, n), initializer=use_fast_cores) as pool:
        for text in pool.map(clean_file, files, [augment_labels] * n, [overlay] * n):
            print(text, flush=True)


if __name__ == "__main__":
    main()
