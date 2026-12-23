"""
Make the augment templates (assets/templates/augments_v2/) those of a new set, before any footage of it:

    python scripts/switch_set_templates.py --old-art DIR     # DIR: the previous set's augments_official/

Footage templates of augments that are still in the game with the same icon stay (names as the new set
spells them), the rest go, and every augment without one gets its official art rendered as a bar icon
(src/vision/augment_art.py). The old folder is copied to ~/tft_data/backup first. Once games of the new
set are labelled, scripts/build_augment_templates.py --write rebuilds everything from footage.
Item templates need no switch: readers skip the names the set doesn't have (GameData.has_icon).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict

import cv2
import numpy as np

from scripts.build_augment_templates import ART, OFFICIAL, OUT_DIR, art_templates
from scripts.fetch_metatft_set import carry_over, safe
from src.state.game_data import load_game_data
from src.utils import paths

SAME = 0.8           # similarity of old and new art: 0.93+ for the same icon, 0.2-0.7 for redrawn ones


def _vec(path: Path) -> np.ndarray:
    v = cv2.GaussianBlur(cv2.imread(str(path)), (0, 0), 1.0).astype(np.float32)
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def redrawn(augments: dict, old_art: Path) -> set[str]:
    old, new = defaultdict(list), defaultdict(list)
    for folder, into in ((old_art, old), (OFFICIAL, new)):
        for p in folder.glob("*.png"):
            into[p.stem.rpartition("__")[0]].append(p)
    out = set()
    for name in augments:
        before, now = old.get(safe(name)) or old.get(f"{safe(name)} I"), new.get(safe(name))
        if before and now and max(float((_vec(a) * _vec(b)).sum()) for a in before for b in now) < SAME:
            out.add(name)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-art", required=True)
    args = parser.parse_args()
    game = load_game_data()
    backup = paths.LOCAL / "backup" / f"augments_v2_before_{game.set_name}"
    if not backup.exists():
        shutil.copytree(OUT_DIR, backup)
    changed = redrawn(game.augments, Path(args.old_art))
    names = carry_over(json.loads((backup / "names.json").read_text(encoding="utf-8")), game.augments, changed)
    aliases = json.loads((backup / "aliases.json").read_text(encoding="utf-8"))
    aliases = {a: b for a, b in aliases.items() if a in game.augments and b in game.augments}
    stems = {k.split("@")[0] for k in names}
    for p in OUT_DIR.glob("*.png"):
        if p.stem not in stems:
            p.unlink()
    icons, art_names = art_templates(set(names.values()), aliases)
    count = Counter()
    for icon, name in zip(icons, art_names):
        slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
        stem = f"{ART}{slug}__{count[slug]}"
        count[slug] += 1
        cv2.imwrite(str(OUT_DIR / f"{stem}.png"), icon)
        names[stem] = name
    (OUT_DIR / "names.json").write_text(json.dumps(names, indent=1, sort_keys=True), encoding="utf-8")
    (OUT_DIR / "aliases.json").write_text(json.dumps(aliases, indent=1, sort_keys=True), encoding="utf-8")
    print(f"{len(stems)} footage templates kept, {len(icons)} rendered from art; redrawn: {sorted(changed)}")


if __name__ == "__main__":
    main()
