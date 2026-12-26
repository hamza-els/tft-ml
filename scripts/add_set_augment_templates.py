"""
Teach the augment icon reader from new VODs whose augments the stream overlay names, without
rebuilding every template (build_augment_templates.py does that from all labelled games).

    python scripts/add_set_augment_templates.py VOD... [--write]

Names: the cleaned states' (overlay, its level corrected by the icon; or Hamza's label). Per
augment up to 2 typical icons of its games. Then
  - its templates rendered from official art go: the footage is better;
  - a template of another augment that is really this icon goes too (Set 18's "Radiant Relics"
    picture was a Flexible), if the official art agrees;
  - a new icon that the official art says is another augment is refused (a slip in the overlay).
Without --write it only reports. The old folder is copied to ~/tft_data/backup first.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import re
import shutil
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from scripts.build_augment_templates import ART, OFFICIAL, OUT_DIR, _vec, _windows, medoids
from scripts.collect_augment_crops import keep_agreeing
from scripts.fetch_metatft_set import safe
from src.state.game_data import GameData, load_game_data
from src.utils import paths
from src.utils.frames import frame_name
from src.vision.augment_art import render
from src.vision.augments import AugmentReader, expected_counts

CLASH = 0.90         # another augment's template this alike to a new icon is the same picture
WHOLE = 0.85         # icons of one augment are 0.87+ alike when whole, 0.57-0.80 when a panel covers part of one
ART_MARGIN = 0.05    # the official art must fit one name this much better than the other to decide


def official_art(names: set[str]) -> dict[str, np.ndarray]:
    """name -> its official art rendered as a bar icon, for the names that have any."""
    of_set = {safe(n): n for n in load_game_data().augments}
    out = {}
    for path in sorted(OFFICIAL.glob("*.png")):
        name = GameData.augment_label(of_set.get(path.stem.rpartition("__")[0]))
        if name in names and name not in out and (img := cv2.imread(str(path))) is not None:
            out[name] = render(img)
    return out


def merge(templates: dict[str, tuple[str, np.ndarray]], new: dict[str, list[np.ndarray]], art: dict[str, np.ndarray]
          ) -> tuple[dict[str, tuple[str, np.ndarray]], list[str], dict[str, str]]:
    """
    templates: stem -> (name, icon); new: name -> icons; art: name -> rendered official art.
    Returns (templates with the new ones, stems dropped, {refused name: the name its icon really has}).
    """
    out, dropped, refused = dict(templates), [], {}
    family = GameData.augment_base
    vecs = {s: _vec(img, trim=2) for s, (_, img) in templates.items()}      # each compared as AugmentReader.match does
    art_vecs = {n: _vec(img, trim=2) for n, img in art.items()}
    for name, icons in new.items():
        windows = np.concatenate([_windows(i) for i in icons])

        def fit(n: str) -> float:
            return float((windows @ art_vecs[n]).max()) if n in art_vecs else -1.0
        tier = Counter(AugmentReader.tier(i) for i in icons).most_common(1)[0][0]
        stems = [s for s, (other, img) in out.items()            # (another colour: another augment, Silver / Gold Destiny)
                 if family(other) != family(name) and AugmentReader.tier(img) == tier]
        alike = (windows @ np.stack([vecs[s] for s in stems]).T).max(axis=0) if stems else []
        clash = {s: out[s][0] for s, a in zip(stems, alike) if a >= CLASH}
        wrong = [o for o in clash.values() if name in art and fit(o) > fit(name) + ART_MARGIN]
        if wrong:
            refused[name] = max(wrong, key=fit)
            continue
        gone = [s for s, o in clash.items() if name in art and fit(name) > fit(o) + ART_MARGIN]
        gone += [s for s, (o, _) in out.items() if o == name and s.startswith(ART)]
        for stem in gone:
            del out[stem]
        dropped += gone
        slug, k = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_"), 0
        for icon in icons:
            while f"{slug}__{k}" in out or f"{slug}__{k}" in templates:
                k += 1
            out[f"{slug}__{k}"] = (name, icon)
            vecs[f"{slug}__{k}"] = _vec(icon, trim=2)
    return out, dropped, refused


def uncovered(icons: list[np.ndarray], known: list[np.ndarray], art: np.ndarray | None) -> list[np.ndarray]:
    """The icons not partly under a panel: those like the one (of them and the known templates) nearest the official art."""
    every = [*icons, *known]
    if art is not None:
        every.sort(key=lambda i: -float((_windows(i) @ _vec(art, trim=2)).max()))
    best = _vec(every[0], trim=2)
    return [i for i in icons if float((_windows(i) @ best).max()) >= WHOLE]


def spread(rows: list[dict], folder: Path, n: int) -> list[dict]:
    """Up to n of the rows, evenly spread, whose frame is still on disk (a finished VOD keeps ~25 a game)."""
    there = {p.name for p in folder.glob("frame_*.jpg")}
    rows = [r for r in rows if frame_name(r["frame"]) in there]
    return [rows[i] for i in np.unique(np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int))] if rows else []


def collect(vods: list[str], per_game: int = 12) -> dict[str, list[dict]]:
    """name -> its icons on own-board planning frames of the games that name their augments."""
    reader, crops = AugmentReader(), defaultdict(list)
    for vod in vods:
        for path in sorted((paths.STATES / vod).glob("game_??.clean.jsonl")):
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            if not rows or rows[-1].get("augment_source") == "icons":
                continue
            game = path.name.split(".")[0]
            typed = len((json.loads((path.parent / "augment_overlay.json").read_text(encoding="utf-8")).get(game) or {})
                        .get("augments") or []) if rows[-1]["augment_source"] == "overlay" else 9
            names = rows[-1]["augments"][:typed]                 # a 4th the overlay leaves out is the icons' own guess
            own = [r for r in rows if r.get("home_board") and r.get("planning") and len(r.get("augments") or []) == len(rows[-1]["augments"])]
            per_slot = defaultdict(list)
            for row in spread(own, paths.FRAMES / vod / game, per_game):
                frame = cv2.imread(str(paths.FRAMES / vod / game / frame_name(row["frame"])))
                if frame is None:
                    continue
                icons = reader.icons(frame, expected_counts(row.get("stage"), row.get("round_num")))
                if len(icons) == len(rows[-1]["augments"]):
                    for k, icon in enumerate(icons):
                        per_slot[k].append((row["frame"], icon))
            for k, items in per_slot.items():
                if k < len(names) and names[k] and not names[k].startswith("_"):
                    crops[GameData.augment_label(names[k])] += [{"vod": vod, "game": game, "slot": k, "icon": icon}
                                                                for _, icon in keep_agreeing(items, 0.6)]
    return dict(crops)


def current() -> dict[str, tuple[str, np.ndarray]]:
    names = json.loads((OUT_DIR / "names.json").read_text(encoding="utf-8"))
    return {p.stem: (names[p.stem], cv2.imread(str(p))) for p in sorted(OUT_DIR.glob("*.png"))}


def names_to_keep(names: dict[str, str], stems) -> dict[str, str]:
    """Names of the pictures there are, and of every drawn one there ever was: stored readings still hold its ID."""
    return {k: v for k, v in names.items() if k.split("@")[0] in stems or k.startswith(ART)}


def score(templates: dict[str, tuple[str, np.ndarray]], crops: dict[str, list[dict]]) -> tuple[int, int, list]:
    """Game slots named right (family) by the votes of their icons."""
    reader = AugmentReader()
    reader.templates = {s: img for s, (_, img) in templates.items()}
    reader._tm_key = None
    votes = defaultdict(Counter)
    for name, cs in crops.items():
        for c in cs:
            stem, _ = reader.match(c["icon"])
            votes[(c["vod"], c["game"], c["slot"], name)][templates[stem][0] if stem else None] += 1
    wrong = [(key, v.most_common(2)) for key, v in votes.items()
             if GameData.augment_base(v.most_common(1)[0][0]) != GameData.augment_base(key[3])]
    return len(votes) - len(wrong), len(votes), wrong


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vods", nargs="+")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    crops, old = collect(args.vods), current()
    art = official_art(set(crops) | {n for n, _ in old.values()})
    known = defaultdict(list)
    for stem, (name, img) in old.items():
        if not stem.startswith(ART):
            known[name].append(img)

    def picks(crops: dict[str, list[dict]]) -> dict[str, list[np.ndarray]]:
        chosen = {n: [cs[i]["icon"] for i in medoids([c["icon"] for c in cs], 2)] for n, cs in crops.items()}
        return {n: kept for n, icons in chosen.items() if (kept := uncovered(icons, known[n], art.get(n)))}
    right, slots, wrong = score(old, crops)
    print(f"before: {right} of {slots} slots right", wrong, flush=True)
    for vod in args.vods:                                       # held out: learnt from the other VODs only
        rest = {n: kept for n, cs in crops.items() if (kept := [c for c in cs if c["vod"] != vod])}
        test = {n: kept for n, cs in crops.items() if (kept := [c for c in cs if c["vod"] == vod])}
        now = merge(old, picks(rest), art)[0]
        print(f"  held out {vod}: %d -> %d of %d" % (score(old, test)[0], *score(now, test)[:2]))
    out, dropped, refused = merge(old, picks(crops), art)
    right, slots, wrong = score(out, crops)
    print(f"after: {right} of {slots} slots right", wrong)
    print(f"{len(crops)} augments from footage; dropped {[s for s in dropped if not s.startswith(ART)]}, "
          f"{sum(s.startswith(ART) for s in dropped)} rendered ones; refused {refused}")
    if not args.write:
        return
    backup = paths.LOCAL / "backup" / f"augments_v2_{time.strftime('%Y-%m-%d_%H%M%S')}"
    shutil.copytree(OUT_DIR, backup)
    names = json.loads((OUT_DIR / "names.json").read_text(encoding="utf-8"))
    names = names_to_keep(names, out)
    for stem in dropped:
        (OUT_DIR / f"{stem}.png").unlink()
    for stem, (name, icon) in out.items():
        if stem not in old:
            cv2.imwrite(str(OUT_DIR / f"{stem}.png"), icon)
            names[stem] = name
    (OUT_DIR / "names.json").write_text(json.dumps(names, indent=1, sort_keys=True), encoding="utf-8")
    print(f"written to {OUT_DIR} (old folder: {backup})")


if __name__ == "__main__":
    main()
