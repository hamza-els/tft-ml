"""
A random sample of item slots under board units' bars, with what the reader says about each,
for Hamza to check: python scripts/label_items.py --check (then --check-score).

Usage:
    python scripts/sample_item_crops.py VOD... [--per-game 7] [--seed 1]

Per game: random own-board planning frames, one random unit each; its slots up to the first
empty one (that one too: a missed item would show there). An item already sampled in the game
isn't taken again, so long-held items don't fill the sample: the score is per item seen, not
per frame. Needs the full frames and the cleaned states.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import random

import cv2

from src.utils import paths
from src.utils.frames import frame_name, frame_tag
from src.vision.board import BoardHexes
from src.vision.unit_bar import UnitItemReader, board_bar, crop

PAD = 4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vods", nargs="+")
    parser.add_argument("--per-game", type=int, default=7)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng, board, reader = random.Random(args.seed), BoardHexes(), UnitItemReader()
    hexes = [(r, c) for r in range(4) for c in range(7)]
    paths.ITEM_IMAGES.mkdir(parents=True, exist_ok=True)
    paths.ITEM_CONTEXT.mkdir(parents=True, exist_ok=True)
    new = {}
    for states in (f for v in args.vods for f in sorted((paths.STATES / v).glob("game_??.clean.jsonl"))):
        vod, game = states.parent.name, states.name.split(".")[0]
        rows = [json.loads(line) for line in states.read_text(encoding="utf-8").splitlines()]
        frames = [r["frame"] for r in rows if r.get("home_board") and r.get("planning") and r.get("stage", 0) and r["stage"] >= 2]
        seen, n = set(), 0
        for f in rng.sample(frames, min(len(frames), 60)):
            if n >= args.per_game:
                break
            path = paths.FRAMES / vod / game / frame_name(f)
            frame = cv2.imread(str(path))
            if frame is None:
                continue
            found = [(h, b) for h in hexes if (b := board_bar(frame, board, *h)) is not None]
            if not found:
                continue
            (row, col), bar = rng.choice(found)
            read = reader.read(frame, bar)
            for slot, region in enumerate(bar.item_regions()[:len(read) + 1]):
                name = (read[slot] or "_unknown") if slot < len(read) else "_none"
                if name in seen:
                    continue
                x, y, w, h = region
                icon = crop(frame, (x - PAD, y - PAD, w + 2 * PAD, h + 2 * PAD))
                if icon.shape[:2] != (h + 2 * PAD, w + 2 * PAD):
                    continue
                seen.add(name)
                n += 1
                file = f"{vod}__{game}__f{frame_tag(f)}__h{row}{col}__i{slot}.png"
                cv2.imwrite(str(paths.ITEM_IMAGES / file), icon)
                cv2.imwrite(str(paths.ITEM_CONTEXT / file), crop(frame, (bar.left - 32, bar.top - 16, 130, 56)))
                new[file] = {"frame_path": str(path), "region": [int(v) for v in region], "slot": slot, "read": name}
    index_path = paths.ITEM_DIR / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    index.update(new)
    index_path.write_text(json.dumps(index, indent=0), encoding="utf-8")
    print(f"{len(new)} slots to check ({sum(i['read'] != '_none' for i in new.values())} read as items): "
          f"python scripts/label_items.py --check")


if __name__ == "__main__":
    main()
