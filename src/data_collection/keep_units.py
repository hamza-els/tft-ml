"""
Pictures of units to label later, cut before a VOD's frames are deleted (Hamza, 2026-12-25). The reader can't name a
champion it has no pictures of (Teemo, Baron Nashor, Akali (K/DA) on that day), and once the frames are gone there is
nothing to label. Kept per game:

    rare      units read as a champion with few labelled pictures or from few games, spread over the game
    bought    what stands on a bench place that was empty before such a champion was bought, whatever it was read as
    unsure    the units the model was least sure of

Only pictures of units with a health bar: that is how they are cut for training. scripts/confirm_units.py --kept shows them.
"""

import json
from collections import Counter
from pathlib import Path

import cv2

from src.state.game_data import split_form
from src.utils.files import replace_file
from src.utils.frames import frame_name, frame_tag

FEW, FEW_GAMES = 45, 4 # labelled pictures, and games they come from, before a champion is no longer looked for
WAITING_MAX = 200      # pictures of one champion waiting to be confirmed
PER_CHAMPION = 40      # a game, of a champion with fewer than HARDLY labelled pictures
HARDLY, PER_KNOWN = 20, 12     # and of the others: many games are worth more than many pictures of one
PER_PURCHASE = 6
AFTER = 120            # frame numbers (60 s) after a purchase
APART = 8              # frame numbers (4 s) between two pictures of one thing
UNSURE, UNSURE_P, MOMENT = 20, 0.5, 60     # a game; below this certainty; one per place in 30 s
LASTS = 4              # readings in that moment: an effect over a known unit is gone sooner
SURE = 0.9


def few_labels(names, labels: dict[str, str]) -> dict[str, int]:
    """{champion: labelled pictures} for those with fewer than FEW, or from fewer than FEW_GAMES. labels: {picture: name}."""
    n, games = Counter(labels.values()), {}
    for picture, name in labels.items():
        games.setdefault(name, set()).add(tuple(picture.split("__")[:2]))
    return {name: n[name] for name in names if n[name] < FEW or len(games[name]) < FEW_GAMES}


def still_wanted(rare: dict[str, int], waiting: dict) -> dict[str, int]:
    n = Counter(q["name"] for q in waiting.values())
    return {name: k for name, k in rare.items() if n[name] < WAITING_MAX}


def _spread(picks: list[dict], most: int) -> list[dict]:
    """At most `most`, APART from each other, evenly over the game."""
    kept = []
    for p in sorted(picks, key=lambda p: p["frame"]):
        if not kept or p["frame"] - kept[-1]["frame"] >= APART:
            kept.append(p)
    if len(kept) <= most:
        return kept
    return [kept[round(i * (len(kept) - 1) / (most - 1))] for i in range(most)]


def choose_units(clean: list[dict], raw: list[dict], rare: dict[str, int]) -> list[dict]:
    """[{frame, at, name, how, p, alt}] of one game; `rare` = champions wanted -> labelled pictures they have."""
    own = {r["frame"]: r for r in clean}
    rows = sorted((r for r in raw if r["frame"] in own), key=lambda r: r["frame"])
    seen = [(r["frame"], [u for u in (r.get("units_raw") or r.get("bench_raw") or []) if u.get("name")],
             r.get("units_raw") is not None or r.get("bench_raw") is not None) for r in rows]
    picks: dict[tuple, dict] = {}

    def pick(frame, u, name, how):
        picks.setdefault((frame, u["at"]), {"frame": frame, "at": u["at"], "name": name, "how": how, "p": u.get("p") or 0.0,
                                            "alt": [a for a, _ in u.get("alt") or []]})

    for i, (frame, _, _) in enumerate(seen):
        for bought in own[frame].get("bought") or []:
            forms = [n for n in rare if split_form(n)[0] == bought]
            if not forms:
                continue
            name = min(forms, key=rare.get)
            before = next((units for _, units, read in reversed(seen[:i]) if read), [])
            taken = {u["at"] for u in before}
            new = [{"frame": f, "u": u} for f, units, _ in seen[i:] if f <= frame + AFTER for u in units
                   if u["at"][0] == "s" and u["at"] not in taken]
            if any(split_form(p["u"]["name"])[0] == bought for p in new):       # read as itself: "rare" takes it
                continue
            first = {}
            for p in new:
                first.setdefault(p["u"]["at"], p["frame"])
            new = [p for p in new if first[p["u"]["at"]] <= min(first.values()) + 1
                   and (rare[name] == 0 or (p["u"].get("p") or 0) < SURE)]
            for p in _spread(new, PER_PURCHASE):
                pick(p["frame"], p["u"], name, "bought")
    for name in rare:
        found = [{"frame": f, "u": u} for f, units, _ in seen for u in units
                 if name in (u.get("form") or u["name"], *(a for a, v in u.get("alt") or [] if v >= 0.2))]
        for p in _spread(found, PER_CHAMPION if rare[name] < HARDLY else PER_KNOWN):
            pick(p["frame"], p["u"], name, "rare")
    last, n = [], 0
    unsure = [(u.get("p") or 0, f, u) for f, units, _ in seen for u in units if (u.get("p") or 0) < UNSURE_P or u["name"] == "_unknown"]
    when = Counter((u["at"], f // MOMENT) for _, f, u in unsure)
    unsure = [x for x in unsure if when[x[2]["at"], x[1] // MOMENT] >= LASTS]       # a flash is over sooner
    for _, f, u in sorted(unsure, key=lambda x: (x[0], x[1])):
        if n == UNSURE:
            break
        if (f, u["at"]) in picks or any(at == u["at"] and abs(f - g) < MOMENT for at, g in last):
            continue
        guess = u.get("form") or u["name"]
        pick(f, u, u["alt"][0][0] if guess == "_unknown" and u.get("alt") else guess, "unsure")
        last.append((u["at"], f))
        n += 1
    return sorted(picks.values(), key=lambda p: (p["frame"], p["at"]))


def cut(picks: list[dict], frames_dir: Path, bench, images: Path, prefix: str) -> dict[str, dict]:
    """Writes the pictures; {picture: {frame_path, window, where, pick}} of those whose bar is found."""
    from src.vision.board import BoardHexes
    from src.vision.unit_reader import occupied_split
    board, out, by_frame = BoardHexes(), {}, {}
    for p in picks:
        by_frame.setdefault(p["frame"], []).append(p)
    images.mkdir(parents=True, exist_ok=True)
    for f, ps in by_frame.items():
        path = Path(frames_dir) / frame_name(f)
        img = cv2.imread(str(path))
        if img is None:
            continue
        fixed, loose = occupied_split(img, board, bench)
        window = {at: w for at, w, _ in fixed + loose}
        for p in ps:
            if p["at"] not in window:
                continue
            x, y, w, h = (int(v) for v in window[p["at"]])
            name = f"{prefix}__f{frame_tag(f)}__{p['at']}.jpg"
            cv2.imwrite(str(images / name), img[max(0, y):y + h, max(0, x):x + w])
            out[name] = {"frame_path": str(path), "window": [x, y, w, h], "where": "bench" if p["at"][0] == "s" else "board", "pick": p}
    return out


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=0), encoding="utf-8")
    replace_file(tmp, path)


def keep_vod(frames_dir: Path, states_dir: Path, games: list[str]) -> dict[str, int]:
    """Cuts and queues the pictures of these games; {why: how many}. Labelled pictures are never queued again."""
    from src.state.game_data import load_game_data
    from src.utils import paths
    from src.vision.bench import game_bench
    frames_dir, states_dir = Path(frames_dir), Path(states_dir)
    labels = _read(paths.CROP_DIR / "labels.json")
    machine = {f: n for d in ("panel", "panel2", "idol") for f, n in _read(paths.CROPS / d / "labels.json").items()}
    queue_path, index_path = paths.CROPS / "kept_queue.json", paths.CROP_DIR / "index.json"
    queue, index, count = _read(queue_path), _read(index_path), Counter()
    rare = few_labels(load_game_data().label_names, machine | labels)
    for game in games:
        clean_path = states_dir / f"{game}.clean.jsonl"
        if not clean_path.exists():
            continue
        clean, raw = ([json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x] for p in (clean_path, states_dir / f"{game}.jsonl"))
        waiting = {f: q for f, q in queue.items() if f not in labels}
        picks = choose_units(clean, raw, still_wanted(rare, waiting))
        for name, c in cut(picks, frames_dir / game, game_bench(states_dir / f"{game}.jsonl"), paths.CROP_IMAGES, f"{frames_dir.name}__{game}").items():
            p = c.pop("pick")
            index[name] = c
            if name in labels:
                continue
            queue[name] = {"name": p["name"], "how": p["how"], "p": p["p"], "alt": p["alt"], "unit": f"{frames_dir.name}/{game}/{p['at']}/{p['name']}"}
            count[p["how"]] += 1
    _write(index_path, index)
    _write(queue_path, queue)
    return dict(count)
