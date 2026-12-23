"""
Candidate crops of objects on the bench (anvils, The Golden Egg, ...) for Hamza to label
(2026-11-25: many bar-less "empty slot read as a unit" cases may be anvils).

On own-board planning frames, a bench slot where the cleaned bench has no champion is cut at
its fixed position (BenchSlots.window). An anvil has no health bar (the bar reader leaves its
slot empty) but stays put for rounds, so each slot is compared with its own empty look in that
game (median over the game's samples; lower part of the crop, so board units reaching in from
above don't count): a candidate differs by --min-diff on 2+ sampled frames of a round (the
cursor and the Little Legend walking past don't). One per run of consecutive rounds in a slot,
then a spread sample (--n) is written to the unit crop folder (with index.json
entries, where "bench_slot") and the list to ~/tft_data/unit_crops/bench_objects_queue.json:

    python scripts/collect_bench_objects.py --n 300
    python scripts/label_units.py --files ~/tft_data/unit_crops/bench_objects_queue.json

Planning frames per round are sampled (--per-round, spread evenly), not all read.

--by-model (round 2, 2026-11-26, once the unit model knows the anvil classes): a free slot is
a candidate when the model gives the bench objects together at least --min-p on 2+ sampled
frames of the round (score = that probability), instead of the difference from the empty look.
Crops are cut with each game's fitted bench (src/vision/bench.py game_bench: some arenas move
the bench), the window anchored where a unit's health bar would be.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import random
from collections import defaultdict

import cv2
import numpy as np

from src.utils import paths
from src.vision.bench import game_bench
from src.vision.tooltip import panel_in_crop
from src.utils.frames import frame_name, frame_tag

QUEUE = paths.LOCAL / "unit_crops" / "bench_objects_queue.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vods", nargs="*", help="default: every VOD with full frames")
    ap.add_argument("--per-round", type=int, default=3)
    ap.add_argument("--min-diff", type=float, default=22.0,
                    help="mean colour difference from the slot's empty look (lower part of the crop)")
    ap.add_argument("--by-model", action="store_true",
                    help="candidates from the unit model's bench-object probability (needs a model with them)")
    ap.add_argument("--min-p", type=float, default=0.2, help="with --by-model: bench objects' probability")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    clf = objects = None
    if args.by_model:
        from src.vision.unit_classifier import BENCH_OBJECTS, UnitClassifier
        clf = UnitClassifier()
        objects = [i for i, c in enumerate(clf.classes) if c in BENCH_OBJECTS]
        if not objects:
            raise SystemExit("the unit model has no bench-object classes: retrain it first")
    labelled = set(json.loads((paths.CROP_DIR / "labels.json").read_text(encoding="utf-8")))
    windows = {}         # (vod, game) -> that game's bench (for writing the crops)
    frames_root = Path.home() / "tft_frames_temp"
    vods = args.vods or sorted(p.name for p in frames_root.iterdir()
                               if p.is_dir() and any(p.glob("game_*/frame_*.jpg")))
    found = []           # (score, vod, game, slot, frame, stage, round)
    for vod in vods:
        n_before = len(found)
        for cp in sorted((paths.LOCAL / "state_vectors" / vod).glob("game_??.clean.jsonl")):
            game = cp.name[:7]
            bench = windows[(vod, game)] = game_bench(cp.with_name(f"{game}.jsonl"))
            rows = [json.loads(l) for l in cp.read_text(encoding="utf-8").splitlines() if l]
            by_round = defaultdict(list)
            for r in rows:
                if r.get("planning") and r.get("home_board") and r.get("stage") is not None:
                    by_round[(r["stage"], r.get("round_num"))].append(r)
            samples = []     # (round key, slot, frame number, small picture of the slot's floor)
            for key, rs in by_round.items():
                for r in rs[::max(1, len(rs) // args.per_round)][:args.per_round]:
                    taken = {u["slot"] for u in r.get("bench") or []}
                    free = [s for s in range(bench.slots) if s not in taken]
                    if not free:
                        continue
                    frame = cv2.imread(str(frames_root / vod / game / frame_name(r['frame'])))
                    if frame is None:
                        continue
                    covered = bench.covered(frame)
                    for s in free:
                        x, y, w, h = bench.window(s)
                        c = frame[max(0, y):y + h, max(0, x):x + w]
                        if covered[s] or panel_in_crop(c):
                            continue
                        if f"{vod}__{game}__f{frame_tag(r['frame'])}__s{s}__slot.jpg" in labelled:
                            continue
                        if clf is not None:
                            samples.append((key, s, r["frame"], c))
                            continue
                        low = c[int(c.shape[0] * 0.45):, int(c.shape[1] * 0.15):int(c.shape[1] * 0.85)]
                        samples.append((key, s, r["frame"], cv2.resize(low, (40, 32), interpolation=cv2.INTER_AREA)))
            # the slot's empty look in this game: the median over its free samples
            by_slot = defaultdict(list)
            for k, smp in enumerate(samples):
                by_slot[smp[1]].append(k)
            score = {}
            if clf is not None:
                probs = clf.probabilities([smp[3] for smp in samples]) if samples else np.zeros((0, 1))
                score = {k: 100.0 * float(probs[k, objects].sum()) for k in range(len(samples))}
                by_slot = {}
            for s, ks in by_slot.items():
                if len(ks) < 8:
                    continue
                bg = np.median(np.stack([samples[k][3] for k in ks]).astype(np.float32), axis=0)
                for k in ks:
                    score[k] = float(np.abs(samples[k][3].astype(np.float32) - bg).mean())
            # an object stays put: high on 2+ sampled frames of the round (1 if only one was sampled)
            per = defaultdict(list)
            for k, sc in score.items():
                per[(samples[k][0], samples[k][1])].append((sc, k))
            hits = {}
            for (key, s), lst in per.items():
                high = [x for x in lst if x[0] >= (100.0 * args.min_p if clf is not None else args.min_diff)]
                if high and len(high) >= min(2, len(lst)):
                    hits[(key, s)] = max(high)
            # one per run of consecutive rounds in a slot (an anvil stays until opened)
            order = sorted(by_round, key=lambda k: (k[0], k[1] or 0))
            pos = {k: i for i, k in enumerate(order)}
            for s in range(bench.slots):
                run = sorted((pos[key], hits[(key, s2)], key) for (key, s2) in hits if s2 == s)
                group = []
                for item in run + [None]:
                    if group and (item is None or item[0] != group[-1][0] + 1):
                        sc, k = max(g[1] for g in group)
                        key = group[0][2]
                        found.append((sc, vod, game, s, samples[k][2], key[0], key[1]))
                        group = []
                    if item is not None:
                        group.append(item)
        print(f"{vod}: {len(found) - n_before} candidates", flush=True)
    scores = np.array([f[0] for f in found]) if found else np.zeros(1)
    print("difference scores: " + ", ".join(f"p{q} {np.percentile(scores, q):.0f}" for q in (10, 50, 90, 99)))
    chosen = rng.sample(found, min(args.n, len(found)))
    chosen.sort(key=lambda f: -f[0])              # most different first
    old = json.loads(QUEUE.read_text(encoding="utf-8")) if QUEUE.exists() else []
    index_path = paths.CROP_DIR / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    labels = json.loads((paths.CROP_DIR / "labels.json").read_text(encoding="utf-8"))
    for name in old:                               # an earlier queue's crops not labelled yet
        if name not in labels:
            index.pop(name, None)
            (paths.CROP_IMAGES / name).unlink(missing_ok=True)
    names = []
    for sc, vod, game, s, f, stage, rnd in chosen:
        fp = frames_root / vod / game / frame_name(f)
        frame = cv2.imread(str(fp))
        x, y, w, h = windows[(vod, game)].window(s)
        name = f"{vod}__{game}__f{frame_tag(f)}__s{s}__slot.jpg"
        cv2.imwrite(str(paths.CROP_IMAGES / name), frame[max(0, y):y + h, max(0, x):x + w],
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        index[name] = {"frame_path": str(fp), "window": [x, y, w, h], "stage": stage, "round": rnd,
                       "where": "bench_slot", ("p_object" if clf is not None else "diff"): round(sc, 1)}
        names.append(name)
    index_path.write_text(json.dumps(index, indent=0), encoding="utf-8")
    QUEUE.write_text(json.dumps(names, indent=0), encoding="utf-8")
    print(f"{len(found)} candidates in all; {len(names)} written, list in {QUEUE}")


if __name__ == "__main__":
    main()
