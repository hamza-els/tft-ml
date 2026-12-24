"""
Automatic labels for bench units without a health bar (Hamza, 2026-11-25).

Mid-fight the game hides bench health bars (77% of own-board combat frames; away fights
98%), so the bench there can only be read by slot (BenchSlots.window, no bar). The unit
classifier learnt from bar-anchored crops on his own arena and reads those slot crops
less well, mostly on other players' arenas. This cuts labelled training crops from fights
whose bench is known:

  - the cleaned bench on the last own-board planning frame before the fight and the first
    one after are the same (slot -> champion), and the single-frame readings of those two
    frames agree with it;
  - gold never drops from the frame before to the frame after (Hamza: no gold spent, so
    nothing was bought and sold in between), read on both ends;
  - frames in between: own-board combat, or a real away fight (both augment bars shown);
    not stage 1; slots under a tooltip or panel left out.

On some opponents' arenas the camera sits differently and the whole bench appears shifted
sideways (QLRxiF-_y_4/game_02 3-6: ~75 px right, every crop one slot off). So each fight's
frames (own-board and away separately) are aligned first: the shift (own board: none; away:
-100..+100 px) whose crops the current classifier reads as the known bench most often, kept only
when that is at least --min-agree of the known units (a check on the bench itself too).

Every slot of up to --per-fight own-board and --per-fight-away away frames per fight (spread evenly) is cut with the fixed
slot window and labelled with that bench's champion, or `_none` when the slot was empty
(kept with probability --empty-share). Crops go to ~/tft_data/unit_crops/auto_bench/,
labels to its labels.json (never mixed into Hamza's labels.json); the trainer takes them
with --auto-bench.

Usage:
    python scripts/build_auto_bench_labels.py [--vods VOD ...] [--per-fight 4]
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import random
from collections import Counter

import cv2

from src.utils import paths
from src.vision.bench import BENCH_OBJECTS, BenchSlots, game_bench
from src.vision.tooltip import panel_in_crop
from src.vision.unit_reader import slot_crops
from src.utils.frames import frame_name, frame_tag

AWAY_SHIFTS = list(range(-100, 101, 10))

OUT = paths.CROPS / "auto_bench"          # per set (paths.SET_SUFFIX)
NONE = "_none"


def bench_of(units) -> dict:
    return {u["slot"]: u["name"] for u in units or []}


def raw_bench(row) -> dict:
    return {int(u["at"][1:]): u["name"] for u in row.get("units_raw") or []
            if u.get("name") and u["at"][0] == "s" and not u.get("covered")}


def gold_ok(rows, a, b) -> bool:
    """Gold read on both ends and never lower than the reading before it (nothing spent)."""
    golds = [r.get("gold") for r in rows[a:b + 1]]
    if golds[0] is None or golds[-1] is None:
        return False
    seen = [g for g in golds if g is not None]
    return all(y >= x for x, y in zip(seen, seen[1:]))


def fights(clean: list[dict], raw: dict) -> list[tuple[dict, list[int]]]:
    """(known bench, combat row indices) for every fight that passes the rules above."""
    plan = [i for i, r in enumerate(clean) if r.get("planning") and r.get("home_board")
            and raw.get(r["frame"], {}).get("units_raw") is not None]
    out = []
    for a, b in zip(plan, plan[1:]):
        before, after = bench_of(clean[a].get("bench")), bench_of(clean[b].get("bench"))
        if before != after:
            continue
        if raw_bench(raw[clean[a]["frame"]]) != before or raw_bench(raw[clean[b]["frame"]]) != after:
            continue
        if not gold_ok(clean, a, b):
            continue
        mid = []
        for i in range(a + 1, b):
            r, rr = clean[i], raw.get(clean[i]["frame"], {})
            if r.get("planning") or r.get("stage") in (None, 1):
                continue
            if r.get("home_board") or (rr.get("augments") and rr.get("away_augments")):
                mid.append(i)
        if mid:
            out.append((before, mid))
    return out


def align(frames: list, known: dict, bench, clf, shifts: list[int]) -> tuple[int, float]:
    """(shift, share of known units read right at it) over a fight's frames; ties -> smallest shift."""
    if not known:
        return (0, 1.0) if shifts == [0] else (0, 0.0)
    best = (0, -1.0)
    for dx in sorted(shifts, key=abs):
        crops = [c for fr in frames[:3] for c in slot_crops(fr, bench, dx)]
        names = [clf.classes[int(p.argmax())] for p in clf.probabilities(crops)]
        hit = sum(names[k * bench.slots + s] == n for k in range(min(3, len(frames))) for s, n in known.items())
        share = hit / (len(known) * min(3, len(frames)))
        if share > best[1]:
            best = (dx, share)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vods", nargs="*", help="default: every VOD with full frames")
    ap.add_argument("--per-fight", type=int, default=4, help="own-board combat frames per fight")
    ap.add_argument("--per-fight-away", type=int, default=10, help="away-fight frames per fight (the weak case)")
    ap.add_argument("--empty-share", type=float, default=0.3, help="share of empty slots kept as _none")
    ap.add_argument("--min-agree", type=float, default=0.5,
                    help="a fight's frames are used only when the aligned crops read this share of the known bench")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT, help="folder for images/, labels.json and where.json")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    frames_root = Path.home() / "tft_frames_temp"
    vods = args.vods or sorted(p.name for p in frames_root.iterdir()
                               if p.is_dir() and any(p.glob("game_*/frame_*.jpg")))
    out = args.out
    from src.vision.unit_classifier import UnitClassifier
    clf = UnitClassifier()
    objects = [i for i, c in enumerate(clf.classes) if c in BENCH_OBJECTS]
    (out / "images").mkdir(parents=True, exist_ok=True)
    labels, where = {}, {}
    stats = Counter()
    for vod in vods:
        for cp in sorted((paths.LOCAL / "state_vectors" / vod).glob("game_??.clean.jsonl")):
            game = cp.name[:7]
            clean = [json.loads(l) for l in cp.read_text(encoding="utf-8").splitlines() if l]
            raw = {}
            for l in (cp.parent / f"{game}.jsonl").read_text(encoding="utf-8").splitlines():
                if l:
                    r = json.loads(l)
                    raw[r["frame"]] = r
            fitted = game_bench(cp.parent / f"{game}.jsonl")       # some arenas move the bench
            for known, mid in fights(clean, raw):
                stats["fights"] += 1
                for want, n in ((True, args.per_fight), (False, args.per_fight_away)):
                    sub = [i for i in mid if bool(clean[i].get("home_board")) == want]
                    pick = sub[::max(1, len(sub) // n)][:n] if sub else []
                    kind = "home" if want else "away"
                    bench = fitted if want else BenchSlots(bar_top=fitted.bar_top)   # another player's arena
                    loaded = [(i, cv2.imread(str(frames_root / vod / game / frame_name(clean[i]['frame']))))
                              for i in pick]
                    loaded = [(i, fr) for i, fr in loaded if fr is not None]
                    if not loaded:
                        continue
                    dx, share = align([fr for _, fr in loaded], known, bench, clf, [0] if want else AWAY_SHIFTS)
                    if share < args.min_agree:
                        stats[f"{kind} fights skipped"] += 1
                        continue
                    if dx:
                        stats[f"{kind} fights shifted"] += 1
                    for i, frame in loaded:
                      f = clean[i]["frame"]
                      covered = bench.covered(frame)
                      crops = slot_crops(frame, bench, dx)
                      # "empty" by the health bars may be an anvil, which has none: not a label then
                      p_object = clf.probabilities(crops)[:, objects].sum(axis=1) if objects else [0.0] * len(crops)
                      for s, crop in enumerate(crops):
                        if covered[s] or panel_in_crop(crop):
                            stats["covered"] += 1
                            continue
                        label = known.get(s, NONE)
                        if label == NONE and p_object[s] >= 0.2:
                            stats["maybe anvil"] += 1
                            continue
                        if label == NONE and rng.random() > args.empty_share:
                            continue
                        name = f"{vod}__{game}__{frame_tag(f)}__s{s}__{kind}{dx:+d}.jpg"
                        cv2.imwrite(str(out / "images" / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        labels[name] = label
                        where[name] = {"kind": kind, "dx": dx}
                        stats[f"{kind} {'empty' if label == NONE else 'unit'}"] += 1
        print(f"{vod}: {dict(stats)}", flush=True)
    (out / "labels.json").write_text(json.dumps(labels, indent=0), encoding="utf-8")
    (out / "where.json").write_text(json.dumps(where, indent=0), encoding="utf-8")
    print(f"{len(labels)} crops, {len(set(labels.values()))} labels -> {out}")


if __name__ == "__main__":
    main()
