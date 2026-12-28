"""
Each game's augments (and portal) read from the stream overlay
(src/vision/augment_overlay.py), voted over many late-game frames.

Usage:
    python scripts/read_augment_overlay.py VOD [VOD ...]       # -> ~/tft_data/state_vectors/<VOD>/augment_overlay.json
    python scripts/read_augment_overlay.py --all                # every VOD whose full frames are on disk
    python scripts/read_augment_overlay.py --all --eval         # also score against data/processed/augment_labels.json

Needs the full frames (~/tft_frames_temp/<VOD>): the augment-only copies
(scripts/slim_frames.py) black the overlay out.

Per game: up to --frames frames after the last augment pick (4-2), spread over
the rest of the game; the overlay is the player's own whatever board is on
screen. A box is OCR'd only on frames where it is shown (its beige colour,
augment_overlay.shown): newer streams have the overlay off, and then a game
costs only the frame loads ("shown": 0 in the output).
Readings are voted per position: the length is the longest one at
least 3 frames (and 30% of the readable ones) agree on, then each position
takes its commonest name among those frames.

Also "offers": the three augments of each pick, rerolled ones included, read from the choice cards
(src/vision/augment_offers.py), and in games without the overlay "taken": the bar's icons named
among the offered augments only (used by clean_states.py); and "item_offers": the items on the cards of every anvil,
chest and the like (src/vision/item_offers.py). src/state/picks.py makes actions of both.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from tqdm import tqdm

from src.state.game_data import GameData, load_game_data
from src.state.sequence import augment_name, canonical_augment
from src.utils import paths
from src.vision import augment_offers, item_offers
from src.vision.augments import AugmentReader, expected_counts
from src.vision.augment_overlay import AUG_BOX, PORTAL_BOX, SHOWN_MIN, read, shown
from src.vision.ocr_pipeline import _get_reader
from src.utils.frames import frame_name

LABELS = paths.REPO / "data" / "processed" / "augment_labels.json"


def vote(readings: list[list[str]]) -> list[str]:
    readings = [r for r in readings if r]
    if not readings:
        return []
    lengths = Counter(len(r) for r in readings)
    ok = [n for n, k in lengths.items() if k >= max(3, 0.3 * len(readings))]
    m = max(ok) if ok else lengths.most_common(1)[0][0]
    same = [r for r in readings if len(r) == m]
    return [Counter(r[k] for r in same).most_common(1)[0][0] for k in range(m)]


def read_game(states: Path, frames_dir: Path, reader, n_frames: int) -> dict:
    rows = sorted((json.loads(l) for l in states.read_text(encoding="utf-8").splitlines() if l),
                  key=lambda r: r["frame"])
    late = [r for r in rows if r.get("in_game") and (r.get("stage") or 0, r.get("round_num") or 0) > (4, 2)]
    if not late:
        late = [r for r in rows if r.get("in_game")][-n_frames:]
    picks = [late[i] for i in np.unique(np.linspace(0, len(late) - 1, min(n_frames, len(late))).astype(int))] if late else []
    readings, portals, seen = [], Counter(), 0
    for r in picks:
        img = cv2.imread(str(frames_dir / frame_name(r['frame'])))
        if img is None:
            continue
        seen += max(shown(img, AUG_BOX), shown(img, PORTAL_BOX)) >= SHOWN_MIN
        portal, augs = read(img, reader)      # OCRs only the boxes that are shown
        readings.append(augs)
        if portal:
            portals[portal] += 1
    names = vote(readings)
    offers = read_offers(rows, frames_dir, reader)
    out = {"augments": names, "portal": portals.most_common(1)[0][0] if portals else None,
           "frames": len(picks), "readable": sum(1 for r in readings if r), "shown": seen, "offers": offers,
           "item_offers": read_item_offers(rows, frames_dir, reader)}
    if offers and not names:
        out["taken"] = taken_from_icons(offers, late, frames_dir)
    return out


# rounds whose rows can show an augment choice (the round's label changes a moment after it opens)
CHOICE_ROUNDS = {(1, 4), (2, 1), (3, 1), (3, 2), (4, 1), (4, 2)}


def choice_rows(rows: list[dict]) -> list[tuple[tuple[int, int], float]]:
    """(round, frame) of the rows that can show an augment choice: no gold read (it hides the shop bar), in a choice's
    round. It can hide the stage too: then the last round read counts."""
    out, rnd = [], None
    for r in rows:
        if r.get("stage") and r.get("round_num"):
            rnd = (int(r["stage"]), int(r["round_num"]))
        if rnd in CHOICE_ROUNDS and r.get("gold") is None:
            out.append((rnd, r["frame"]))
    return out


def read_offers(rows: list[dict], frames_dir: Path, reader) -> list[dict]:
    """The augments offered at each pick (src/vision/augment_offers.py)."""
    names, seen = load_game_data().augments, []
    for rnd, frame in choice_rows(rows):
        img = cv2.imread(str(frames_dir / frame_name(frame)))
        cards = augment_offers.read_cards(img, reader, names) if img is not None else None
        if cards:
            seen.append((rnd, cards))
    return augment_offers.by_tier(augment_offers.picks(seen), names)


def hidden_bar_rows(rows: list[dict]) -> list[tuple[tuple[int, int], float]]:
    """(round, frame) of the in-game rows without a gold reading: an item choice hides the shop bar, in any round."""
    out, rnd = [], None
    for r in rows:
        if r.get("stage") and r.get("round_num"):
            rnd = (int(r["stage"]), int(r["round_num"]))
        if rnd and r.get("in_game") and r.get("gold") is None:
            out.append((rnd, r["frame"]))
    return out


def read_item_offers(rows: list[dict], frames_dir: Path, reader) -> list[dict]:
    """The items offered at each anvil, chest, ... (src/vision/item_offers.py). Frames are decoded ahead in threads."""
    game = load_game_data()
    items, seen = item_offers.one_spelling(game.items), []

    def look(row):
        img = cv2.imread(str(frames_dir / frame_name(row[1])))
        return img if img is not None and item_offers.shown(img) else None

    todo = hidden_bar_rows(rows)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for (rnd, frame), img in zip(todo, pool.map(look, todo)):
            if img is not None:
                seen.append((rnd, frame, [game.canonical_item(n) for n in item_offers.read_cards(img, reader, items) or []]))
    return item_offers.offers(seen)


def taken_from_icons(offers: list[dict], late: list[dict], frames_dir: Path, n_frames: int = 12) -> dict[str, str]:
    """Bar slot -> augment, the bar's icons (own board, after 4-2) matched with the last offered names only."""
    last = [[canonical_augment(n) if n else None for n in augment_offers.last_offer(p)] for p in offers]
    offered = {n for cards in last for n in cards if n}
    icons, fits = AugmentReader(), {}
    late = [r for r in late if r.get("augments")]
    for i in np.unique(np.linspace(0, len(late) - 1, min(n_frames, len(late))).astype(int)) if late else []:
        img = cv2.imread(str(frames_dir / frame_name(late[i]["frame"])))
        if img is None:
            continue
        for slot, icon in enumerate(icons.icons(img, expected_counts(late[i].get("stage"), late[i].get("round_num")))):
            tier, best = icons.tier(icon), {}
            for template, score in zip(*icons.scores(icon)):
                name = augment_name(template, tier)
                if name in offered:
                    best[name] = max(best.get(name, 0.0), float(score))
            fits.setdefault(slot, []).append(best)
    means = {slot: {n: float(np.mean([b.get(n, 0.0) for b in bests])) for n in offered} for slot, bests in fits.items()}
    return {str(k): n for k, n in augment_offers.taken(last, means).items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vods", nargs="*")
    parser.add_argument("--all", action="store_true", help="Every VOD whose full frames are on disk")
    parser.add_argument("--frames", type=int, default=25, help="Frames read per game")
    parser.add_argument("--eval", action="store_true", help="Score against Hamza's augment labels")
    args = parser.parse_args()
    vods = args.vods or []
    if args.all:
        vods += sorted(p.name for p in paths.STATES.iterdir() if (paths.FRAMES / p.name).exists())
    reader = _get_reader()
    results = {}
    for vod in dict.fromkeys(vods):
        out = {}
        for states in tqdm(sorted((paths.STATES / vod).glob("game_??.jsonl")), desc=vod, unit="game"):
            frames_dir = paths.FRAMES / vod / states.stem
            if frames_dir.exists():
                out[states.stem] = read_game(states, frames_dir, reader, args.frames)
        (paths.STATES / vod / "augment_overlay.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        results.update({f"{vod}/{g}": v for g, v in out.items()})
        off = [g for g, v in out.items() if not v["shown"]]
        if off:
            print(f"  {vod}: overlay not shown in {len(off)} of {len(out)} games ({', '.join(off)}): not OCR'd")

    if args.eval:
        labels = json.loads(LABELS.read_text(encoding="utf-8"))
        fold = GameData.augment_label
        base = GameData.augment_base
        games = slots = pos_ok = pos_base = set_ok = same_order = read_games = 0
        misses = Counter()
        for key, lab in labels.items():
            if key not in results:
                continue
            games += 1
            got = results[key]["augments"]
            truth = [n for n in lab["augments"]]
            if got:
                read_games += 1
            for k, t in enumerate(truth):
                if t.startswith("_"):
                    continue
                slots += 1
                g = got[k] if k < len(got) else None
                pos_ok += g is not None and fold(g) == fold(t)
                pos_base += g is not None and base(g) == base(t)
                set_ok += any(base(x) == base(t) for x in got)
                if not (g is not None and base(g) == base(t)):
                    misses[(t, g)] += 1
            tb = [base(t) for t in truth if not t.startswith("_")]
            gb = [base(x) for x in got]
            same_order += bool(gb) and [x for x in gb if x in tb] == [x for x in tb if x in gb] and len(set(gb) & set(tb)) >= 2
        print(f"\n{games} labelled games with full frames, overlay read in {read_games}")
        print(f"  {slots} labelled slots: right name in the right slot {pos_ok} ({pos_ok / slots:.0%}); "
              f"same augment, any tier, right slot {pos_base} ({pos_base / slots:.0%}); "
              f"anywhere in the game's list {set_ok} ({set_ok / slots:.0%})")
        print(f"  games whose shared augments come in the same order as the bar: {same_order} of {read_games}")
        print("  misses (label -> overlay):")
        for (t, g), n in misses.most_common(20):
            print(f"    {n}x {t} -> {g}")


if __name__ == "__main__":
    main()
