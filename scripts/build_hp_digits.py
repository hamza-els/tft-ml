"""
The ten digits of the player list, big and small, for src/vision/hp_digits.py: the median picture of each digit over
random frames whose HP is known from the states (a few wrong labels don't move a median).

    python scripts/build_hp_digits.py VOD... [--per-vod 150]     # VODs with frames -> assets/templates/hp_digits.npz
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.utils import paths
from src.utils.frames import frame_name
from src.vision import hp_digits as hd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("vods", nargs="+")
    parser.add_argument("--per-vod", type=int, default=150)
    parser.add_argument("--out", type=Path, default=hd.FILE)
    args = parser.parse_args()
    rng, big, small = random.Random(1), defaultdict(list), defaultdict(list)
    for vod in args.vods:
        rows = [(p.stem, r) for p in sorted((paths.STATES / vod).glob("game_??.jsonl"))
                for r in map(json.loads, open(p, encoding="utf-8")) if r.get("hp") is not None and len(r.get("other_hp") or []) == 7]
        for game, r in rng.sample(rows, min(args.per_vod, len(rows))):
            frame = cv2.imread(str(paths.FRAMES / vod / game / frame_name(r["frame"])))
            if frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            x, dy, w, h = hd.OWN_BOX
            cuts = [hd.own_patches(gray[y:y + h, x:x + w]) for y in range(hd.ROW0 + dy, hd.ROW0 + 8 * hd.ROW_PITCH, hd.ROW_PITCH)]
            own = [i for i, c in enumerate(cuts) if c]
            if len(own) != 1:
                continue
            pairs = [(big, cuts[own[0]], r["hp"])]
            x, dy, w, h = hd.ROW_BOX
            for hp, i in zip(r["other_hp"], (i for i in range(8) if i != own[0])):
                y = hd.ROW0 + hd.ROW_PITCH * i + (hd.OWN_EXTRA if i > own[0] else 0) + dy
                pairs.append((small, hd.row_patches(gray[y:y + h, x:x + w]), hp))
            for store, patches, hp in pairs:
                if isinstance(patches, list) and len(patches) == len(str(int(hp))):
                    for d, p in zip(str(int(hp)), patches):
                        store[d].append(p)
    pictures = {}
    for name, store in (("own", big), ("row", small)):
        print(name, {d: len(store[d]) for d in sorted(store)})
        m = np.stack([np.median(np.stack(store[str(d)]), axis=0) for d in range(10)])
        pictures[name] = (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32)
    np.savez_compressed(args.out, **pictures)
    print("written to", args.out)


if __name__ == "__main__":
    main()
