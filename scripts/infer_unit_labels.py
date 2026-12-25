"""
Work out which champion each unit is from what the player bought, so labelling a new set is mostly confirming
(Hamza, 2026-12-23). Needs frames and state files (extract_states.py), no unit model of the new set.

    python scripts/infer_unit_labels.py --scan VOD [VOD ...] [--jobs 2]     # once per VOD
    python scripts/infer_unit_labels.py --name                              # over everything scanned
    python scripts/confirm_units.py                                         # Hamza confirms

--scan  finds every unit on own-board planning frames by its health bar and keeps its place, star and look
        (features of the previous set's unit model) in ~/tft_data/unit_crops_<set>/scan/.
--name  names units by purchases and follows them (src/state/unit_names.py), learns the looks of the names so
        found, and guesses the rest, only among champions the player could have had in that game: seen in his shop,
        or not sold at all. Writes one crop per different look of every unit to the crop folder, index.json, and
        the queue ~/tft_data/unit_crops_<set>/confirm_queue.json: {crop: {name, how, p, alt}}.

"how": "bought" (the unit itself came from a purchase), "learned" (looks like units that did), "confirmed" (another
picture of the unit was confirmed). Run --name again after confirming: confirmed names beat purchases and teach most.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np

from src.state.events import purchases
from src.state.game_data import load_game_data
from src.state.unit_names import Scan, follow, landings, name_tracks
from src.utils import paths
from src.utils.fast_cores import use_fast_cores
from src.utils.frames import frame_name, frame_tag

SCANS = paths.CROPS / "scan"
QUEUE = paths.CROPS / "confirm_queue.json"
LOOKS_MODEL = paths.REPO / "assets" / "unit_classifier.pt"      # the previous set's: used for its features only
NEW_LOOK = 0.85        # a unit's further pictures are kept when less alike than this to the kept ones
MAX_LOOKS = 4          # pictures per unit
PER_CHAMPION = 108     # pictures of one champion in the queue (3 pages)
MIN_P = 0.7            # guesses less sure than this wait until more units are confirmed
MIN_NAMED = 2          # named units a champion needs before others are guessed to be it


# ── scan ─────────────────────────────────────────────────────────────────────

_MODEL = None


def _features(crops: list[np.ndarray]) -> np.ndarray:
    import torch
    from src.vision.unit_classifier import UnitClassifier, to_tensor
    global _MODEL
    if _MODEL is None:
        clf = UnitClassifier(LOOKS_MODEL)
        clf.model.fc = torch.nn.Identity()
        _MODEL = clf
    with torch.no_grad():
        x = torch.stack([to_tensor(c) for c in crops]).to(_MODEL.device)
        f = _MODEL.model(x).cpu().numpy()
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)


def scan_game(states_path: str, vod_dir: str) -> str:
    import read_units
    from src.vision.arena import home_board_rows, planning_rows
    from src.vision.bench import game_bench
    from src.vision.board import BoardHexes
    from src.vision.tooltip import CFG as TIP, covered_share, panel_in_crop, tooltip_boxes
    from src.vision.unit_bar import star_level
    from src.vision.unit_reader import occupied_split

    states, frames_dir = Path(states_path), Path(vod_dir) / Path(states_path).stem
    read_units.process_game(states_path, vod_dir, False, progress=False, fit_only=True)
    board, bench = BoardHexes(), game_bench(states)
    rows = [json.loads(line) for line in states.read_text(encoding="utf-8").splitlines() if line]
    rows = sorted((r for r in rows if r.get("in_game")), key=lambda r: r["frame"])
    wanted = [r["frame"] for r, h, p in zip(rows, home_board_rows(rows), planning_rows(rows, pve_candidates=True)) if h and p]
    at, frame_of, star, window, looks, covered = [], [], [], [], [], []
    seen = []
    for n in wanted:
        img = cv2.imread(str(frames_dir / frame_name(n)))
        if img is None:
            continue
        seen.append(n)
        boxes = tooltip_boxes(img)
        hidden = {f"s{i}" for i in range(bench.slots) if boxes and covered_share(boxes, bench.window(i)) >= TIP["covered_share"]}
        hidden |= {f"h{r}{c}" for r, c in board.hexes() if boxes and covered_share(boxes, board.window(r, c)) >= TIP["covered_share"]}
        found = [f for f in occupied_split(img, board, bench)[0] if f[0] not in hidden and not f[0].endswith("r")]
        crops = [img[max(0, y):y + h, max(0, x):x + w] for _, (x, y, w, h), _ in found]
        panel = [panel_in_crop(c) for c in crops]
        hidden |= {f[0] for f, p in zip(found, panel) if p}
        found, crops = [f for f, p in zip(found, panel) if not p], [c for c, p in zip(crops, panel) if not p]
        covered.append(sorted(hidden))
        if not found:
            continue
        looks.append(_features(crops).astype(np.float16))
        for place, win, bar in found:
            at.append(place), frame_of.append(n), window.append(win), star.append(star_level(img, bar) or 0)
    SCANS.mkdir(parents=True, exist_ok=True)
    out = SCANS / f"{Path(vod_dir).name}__{states.stem}.npz"
    np.savez_compressed(out, at=np.array(at), frame=np.array(frame_of), star=np.array(star), window=np.array(window),
                        look=np.concatenate(looks) if looks else np.zeros((0, 512), np.float16),
                        frames=np.array(seen), covered=np.array(json.dumps(covered)))
    return f"  {out.stem}: {len(seen)} planning frames, {len(at)} units"


# ── names ────────────────────────────────────────────────────────────────────

def last_seen(rows: list[dict], buy: dict) -> float:
    """The last frame that still showed the bought card in its slot."""
    for r in reversed(rows[:buy["row"]]):
        slots = r.get("shop_slots") or []
        if len(slots) == 5 and slots[buy["slot"]] == buy["name"]:
            return r["frame"]
    return rows[max(0, buy["row"] - 1)]["frame"]


def load_game(path: Path) -> dict:
    """A scanned game: its scans, the unit number and purchase name of every picture, the champions offered."""
    with np.load(path) as f:
        z = {k: f[k] for k in f.files}          # unpacked once: the file object unpacks an array on every access
    vod, game = path.stem.rsplit("__", 1)
    look, frame, at = z["look"].astype(np.float32), z["frame"], z["at"]
    if len(look):                       # centred: see src/state/unit_names.py
        look = look - look.mean(axis=0)
        look /= np.maximum(np.linalg.norm(look, axis=1, keepdims=True), 1e-6)
    by_frame = defaultdict(list)
    for k, f in enumerate(frame):
        by_frame[float(f)].append(k)
    scans, keys = [], {}
    for n, cov in zip(z["frames"], json.loads(str(z["covered"]))):
        ks = by_frame.get(float(n), [])
        for k in ks:
            keys[(len(scans), str(at[k]))] = k
        scans.append(Scan(float(n), {str(at[k]): (look[k], int(z["star"][k])) for k in ks}, set(cov)))
    rows = [json.loads(line) for line in (paths.STATES / vod / f"{game}.jsonl").read_text(encoding="utf-8").splitlines() if line]
    rows = sorted((r for r in rows if r.get("in_game")), key=lambda r: r["frame"])
    buys = [{"frame": p["frame"], "before": last_seen(rows, p), "name": p["name"]}
            for p in purchases(rows, load_game_data()) if p["confirmed"] or p["seen"]]
    offered = Counter(n for r in rows for n in set(r.get("shop_slots") or []) if n)
    return {"vod": vod, "game": game, "z": z, "look": look, "scans": scans, "keys": keys, "tracks": follow(scans),
            "named": landings(scans, buys), "buys": buys, "offered": {n for n, c in offered.items() if c >= 2}}


def fit(x: np.ndarray, y: np.ndarray, weight: np.ndarray, classes: int, steps: int = 400) -> np.ndarray:
    """Softmax regression on the looks (weights matrix, bias last)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x1 = torch.from_numpy(np.hstack([x * 10, np.ones((len(x), 1), np.float32)]).astype(np.float32)).to(dev)
    t, w = torch.from_numpy(y).long().to(dev), torch.from_numpy(weight.astype(np.float32)).to(dev)
    m = torch.zeros((x1.shape[1], classes), device=dev, requires_grad=True)
    opt = torch.optim.Adam([m], lr=0.05)
    for _ in range(steps):
        loss = (torch.nn.functional.cross_entropy(x1 @ m, t, reduction="none") * w).sum() / w.sum() + 1e-4 * (m ** 2).sum()
        opt.zero_grad(), loss.backward(), opt.step()
    return m.detach().cpu().numpy()


def probabilities(m: np.ndarray, x: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    s = np.hstack([x * 10, np.ones((len(x), 1), np.float32)]) @ m
    s[:, ~allowed] = -1e9
    s -= s.max(axis=1, keepdims=True)
    p = np.exp(s)
    return p / p.sum(axis=1, keepdims=True)


def picture_name(g: dict, k: int) -> str:
    return f"{g['vod']}__{g['game']}__f{frame_tag(float(g['z']['frame'][k]))}__{g['z']['at'][k]}.jpg"


def confirmed_name(labels: list[str | None]) -> str | None:
    """The champion confirmed for a unit from its pictures' labels; None if none or they disagree."""
    names = {n for n in labels if n and n[0] != "_"}
    return names.pop() if len(names) == 1 else None


def units_of(g: dict, labels: dict | None = None) -> dict[int, dict]:
    """unit number -> its pictures (indices into the game's arrays), its name and whether that was confirmed or bought."""
    said = name_tracks(g["tracks"], g["named"])
    out = defaultdict(lambda: {"pics": [], "name": None, "sure": False})
    for key, t in g["tracks"].items():
        out[t]["pics"].append(g["keys"][key])
    for t, (name, n, total) in said.items():
        out[t]["name"] = name if n == total else None              # two purchases, two names: not used
    for u in out.values() if labels else ():
        name = confirmed_name([labels.get(picture_name(g, k)) for k in u["pics"]])
        if name:
            u["name"], u["sure"] = name, True
    return out


def name_all(games: list[dict], quiet: bool = False) -> list[dict]:
    """Every unit of every game with its name: {"g", "pics", "name", "how", "p", "alt"}."""
    path = paths.CROP_DIR / "labels.json"
    labels = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    units = [{"g": i, **u} for i, g in enumerate(games) for u in units_of(g, labels).values()]
    mean = np.stack([_mean(games[u["g"]]["look"][u["pics"]]) for u in units])
    counts = Counter(u["name"] for u in units if u["name"])
    names = sorted(n for n, c in counts.items() if c >= MIN_NAMED)
    index = {n: i for i, n in enumerate(names)}
    known = np.array([index.get(u["name"], -1) for u in units])
    of_game = np.array([u["g"] for u in units])
    folds = of_game % 5
    allowed = [np.array([n in g["offered"] for n in names]) for g in games]

    def guess(m, ks):
        return np.concatenate([probabilities(m, mean[ks[of_game[ks] == i]], allowed[i]) for i in np.unique(of_game[ks])]), \
            np.concatenate([ks[of_game[ks] == i] for i in np.unique(of_game[ks])])

    # how often the looks of other games agree with a purchase: checks the purchases and the guesses at once
    cv = np.full(len(units), -1), np.zeros(len(units))
    for f in range(5):
        train, test = np.flatnonzero((known >= 0) & (folds != f)), np.flatnonzero(folds == f)
        if not len(train) or not len(test):
            continue
        bal = 1 / np.maximum(np.bincount(known[train], minlength=len(names)), 1)[known[train]] ** 0.5
        p, ks = guess(fit(mean[train], known[train], bal, len(names)), test)
        cv[0][ks], cv[1][ks] = p.argmax(1), p.max(1)
    has = known >= 0
    sure = np.array([u["sure"] for u in units])
    agree = cv[0] == known
    if not quiet:
        print(f"{len(units)} units, {has.sum()} named by a purchase or confirmed ({sure.sum()}), {len(names)} champions; the looks learned from other games "
              f"agree on {agree[has].mean():.1%}, where they are sure (p >= 0.8) on {agree[has & (cv[1] >= .8)].mean():.1%} of {(has & (cv[1] >= .8)).sum()}")
    # purchases the other games' looks surely contradict don't teach
    good = has & (sure | agree | (cv[1] < 0.8))
    train = np.flatnonzero(good)
    bal = 1 / np.maximum(np.bincount(known[train], minlength=len(names)), 1)[known[train]] ** 0.5 * np.where(sure[train], 3, 1)
    p, ks = guess(fit(mean[train], known[train], bal, len(names)), np.arange(len(units)))
    out = []
    for row, k in zip(p, ks):
        order = np.argsort(-row)[:4]
        u = units[k]
        name, how = (u["name"], "confirmed" if u["sure"] else "bought") if good[k] or (u["name"] and u["name"] not in index) else (names[order[0]], "learned")
        out.append({"g": u["g"], "pics": u["pics"], "name": name, "how": how,
                    "p": float(row[index[name]]) if name in index else 0.0, "alt": [names[i] for i in order if names[i] != name][:3]})
    return out


def _mean(x: np.ndarray) -> np.ndarray:
    m = x.mean(axis=0)
    return m / max(float(np.linalg.norm(m)), 1e-6)


def different_looks(look: np.ndarray, places: list[str]) -> list[int]:
    """Up to MAX_LOOKS pictures of a unit that differ, the most typical first, board and bench both if it was on both."""
    typical = np.argsort(-(look @ _mean(look)))
    kept = [int(typical[0])]
    for want_new_place in (True, False):
        for k in typical[1:]:
            if len(kept) >= MAX_LOOKS or int(k) in kept:
                continue
            new_place = places[k][0] not in {places[q][0] for q in kept}
            if (new_place or not want_new_place) and max(float(look[k] @ look[q]) for q in kept) < NEW_LOOK:
                kept.append(int(k))
    return kept


def choose(cands: list[dict], per_champion: int = PER_CHAMPION) -> list[dict]:
    """
    The pictures worth confirming, per champion: bought units first, then every unit's first look before
    second looks ("n"), the games taking turns. A unit seen on one frame only ("seen") is mostly an effect.
    """
    by_name = defaultdict(list)
    for c in cands:
        if c["how"] != "learned" or c["seen"] > 1 and c["p"] >= MIN_P:
            by_name[c["name"]].append(c)
    kept = []
    for cs in by_name.values():
        turn = Counter()
        ranked = []
        for c in sorted(cs, key=lambda c: (c["how"] == "learned", c["n"], -c["p"])):
            key = (c["how"] == "learned", c["n"], c["g"])
            ranked.append(((c["how"] == "learned", c["n"], turn[key]), c))
            turn[key] += 1
        kept += [c for _, c in sorted(ranked, key=lambda r: r[0])[:per_champion]]
    return kept


def write_queue(games: list[dict], units: list[dict]):
    paths.CROP_IMAGES.mkdir(parents=True, exist_ok=True)
    paths.CROP_DIR.mkdir(parents=True, exist_ok=True)
    queue, index, by_frame = {}, {}, defaultdict(list)
    cands = []
    for n, u in enumerate(units):
        g, pics = games[u["g"]], u["pics"]
        looks = different_looks(g["look"][pics], [str(g["z"]["at"][p]) for p in pics])
        cands += [{"name": u["name"], "unit": n, "g": u["g"], "how": u["how"], "p": u["p"], "n": i, "seen": len(pics), "k": pics[k]}
                  for i, k in enumerate(looks)]
    for c in choose(cands):
        u, g, k = units[c["unit"]], games[c["g"]], c["k"]
        z = g["z"]
        f, at = float(z["frame"][k]), str(z["at"][k])
        name = picture_name(g, k)
        src = paths.FRAMES / g["vod"] / g["game"] / frame_name(f)
        x, y, w, h = (int(v) for v in z["window"][k])
        queue[name] = {"name": u["name"], "how": u["how"], "p": round(u["p"], 3), "alt": u["alt"], "unit": c["unit"]}
        index[name] = {"frame_path": str(src), "window": [x, y, w, h], "where": "bench" if at[0] == "s" else "board"}
        by_frame[src].append((name, (x, y, w, h)))
    def cut(item):
        src, crops = item
        todo = [c for c in crops if not (paths.CROP_IMAGES / c[0]).exists()]
        img = cv2.imread(str(src)) if todo else None
        for name, (x, y, w, h) in todo if img is not None else ():
            cv2.imwrite(str(paths.CROP_IMAGES / name), img[max(0, y):y + h, max(0, x):x + w])
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(cut, by_frame.items()))
    path = paths.CROP_DIR / "index.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps(old | index, indent=0), encoding="utf-8")
    QUEUE.write_text(json.dumps(queue, indent=0), encoding="utf-8")
    per = Counter(q["name"] for q in queue.values())
    missing = [n for n in load_game_data().champion_names if n not in per]
    print(f"{len(queue)} pictures of {len({q['unit'] for q in queue.values()})} of {len(units)} units -> {QUEUE}\n  fewest: {per.most_common()[:-16:-1]}\n  no picture: {missing}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", nargs="*", default=None, metavar="VOD")
    parser.add_argument("--name", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    use_fast_cores()
    if args.scan:
        todo = [(str(p), str(paths.FRAMES / v)) for v in args.scan for p in sorted((paths.STATES / v).glob("game_??.jsonl"))]
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=use_fast_cores) as pool:
            for f in [pool.submit(scan_game, *t) for t in todo]:
                print(f.result(), flush=True)
    if args.name:
        games = [load_game(p) for p in sorted(SCANS.glob("*.npz"))]
        for g in games:
            print(f"  {g['vod']}/{g['game']}: {len(g['buys'])} purchases, {len(g['named'])} units named by one")
        write_queue(games, name_all(games))


if __name__ == "__main__":
    main()
