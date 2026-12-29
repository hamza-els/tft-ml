"""
Which of two boards is more like a third? 60 sets for Hamza, to find out which way of measuring likeness is right
(docs/superpowers/specs/2026-12-28-round-judge-design.md, "The state embedding").

    python scripts/compare_boards.py                 -> data/raw/review/compare_boards.html (+ compare_boards_sets.json)
    python scripts/compare_boards.py --report FILE   the saved answers against the measures

Half of the sets: a player's real board and two the model got from the same start. The other half: boards of other games at the same
level. Half of each at random, half where the two measures without training disagree. Validation games only: the embedding never saw them.
"""

from __future__ import annotations

import argparse
import base64
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.next_action.board_space import exact_distance, paired_distance
from src.state.game_data import load_game_data

DATA = Path.home() / "tft_data"
OUT = ROOT / "data/raw/review"
PER_GAME = 3
CLEAR = 0.05                    # a smaller difference between two distances says nothing


def _changed(before: dict, change: dict) -> Counter:
    out = Counter(before)
    for (sign, *what), n in change.items():
        out[tuple(what)] += n if sign == "+" else -n
    return +out


def board_after(before: dict, change: dict) -> list[dict]:
    """The units on a board after a round's changes. Items are stored by holder's name: the best copy gets them first, a holder not on the board is left out."""
    units = [{"name": n, "star": s, "items": []} for (n, s), k in sorted(_changed(before["board"], change["board"]).items(), key=lambda x: (-x[0][1], x[0][0])) for _ in range(k)]
    for (item, holder), k in sorted(_changed(before["items"], change["items"]).items()):
        for _ in range(k):
            u = next((u for u in units if u["name"] == holder and len(u["items"]) < 3), None)
            if u:
                u["items"].append(item)
    return units


def _key(board: list[dict]) -> frozenset:
    return frozenset(Counter((u["name"], u["star"]) for u in board).items())


def _sets(rounds: list[dict], rng, tries: int) -> list[dict]:
    """Many possible sets of both kinds: three different boards each."""
    out = []
    for i, r in enumerate(rounds):
        a = {u["name"] for u in r["real"]}
        others = [q["real"] for q in rounds if q["game"] != r["game"] and abs(q["level"] - r["level"]) <= 1 and len(a & {u["name"] for u in q["real"]}) >= 2]
        for where, boards in (("same round", r["plays"]), ("other games", others)):
            boards = list({_key(b): b for b in boards if b and _key(b) != _key(r["real"])}.values())
            if len(boards) < 2 or len(r["real"]) < 3:
                continue
            for _ in range(tries):
                b, c = rng.choice(len(boards), 2, replace=False)
                out.append({"game": r["game"], "round": r["round"], "level": r["level"], "from": where, "A": r["real"], "B": boards[b], "C": boards[c], "at": i})
    return out


def pick(rounds: list[dict], game, n: int = 60, seed: int = 0, tries: int = 12) -> list[dict]:
    rng = np.random.default_rng(seed)
    pool = _sets(rounds, rng, tries)
    for s in pool:
        e, p = (d(s["A"], s["B"], game) - d(s["A"], s["C"], game) for d in (exact_distance, paired_distance))
        s["dispute"] = min(abs(e), abs(p)) if e * p < 0 else 0.0
    used, rows, out = Counter(), set(), []
    for why in ("disputed", "random"):
        for where in ("same round", "other games"):
            mine = [s for s in pool if s["from"] == where and (why == "random" or s["dispute"] > 0)]
            order = sorted(mine, key=lambda s: -s["dispute"]) if why == "disputed" else [mine[i] for i in rng.permutation(len(mine))]
            got = 0
            for s in order:
                if got == n // 4:
                    break
                if used[s["game"]] < PER_GAME and s["at"] not in rows:
                    out.append({**{k: s[k] for k in ("game", "round", "level", "from", "A", "B", "C")}, "why": why})
                    used[s["game"]] += 1
                    rows.add(s["at"])
                    got += 1
    return [{"id": i, **out[j]} for i, j in enumerate(rng.permutation(len(out)))]


def shown(sets: list[dict], twice: int = 10, seed: int = 0) -> list[dict]:
    """The order on the page: {"set", "turned": C stands on the left}. The first `twice` come again near the end, sides turned."""
    rng = np.random.default_rng(seed)
    first = [{"set": s["id"], "turned": bool(rng.random() < .5)} for s in sets]
    return first + [{"set": x["set"], "turned": not x["turned"]} for x in (first[i] for i in rng.permutation(min(twice, len(first) - 10)))]


def agreement(answers: dict[int, list[str]], distance: dict[int, tuple[float, float]], clear: float = CLEAR) -> dict:
    """answers: set -> what he said ("B", "C", "?"), once or twice. distance: set -> how far B and C are from A by the measure."""
    right = of = unclear = 0
    for s, said in answers.items():
        if len(set(said)) > 1 or said[0] == "?":
            continue
        b, c = distance[s]
        if abs(b - c) < clear:
            unclear += 1
            continue
        of += 1
        right += (said[0] == "B") == (b < c)
    return {"right": right, "of": of, "unclear": unclear}


def _rounds() -> list[dict]:
    """The 240 validation rounds of the 60-plays check, with every play's end board."""
    data = DATA / "datasets/next_action_v3"
    val = json.loads((data / "split.json").read_text())["val"]
    stored = pickle.loads((data / "rounds.pkl").read_bytes())
    clean = [x for v in val for x in stored.get(v, []) if x["clean"]]
    played = pickle.loads((DATA / "experiments/next_action/best60_all.pkl").read_bytes())
    out = []
    for i, o in zip(np.random.default_rng(0).permutation(len(clean)), played):          # the order best60.py played them in
        r = clean[i]
        if r["game"] != o["game"] or r["goal"]["change"] != o["his"]:
            raise RuntimeError(f"{o['game']}: not the round that was played")
        before = r["goal"]["before"]
        out.append({"game": r["game"], "round": tuple(map(int, r["round"])), "level": int(r["start"]["level"] or 1), "real": board_after(before, o["his"]),
                    "plays": [board_after(before, p["made"]) for p in o["plays"]]})
    return out


def _picture(path: Path, size: int) -> str:
    import cv2
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    side = min(img.shape[:2])
    x = (img.shape[1] - side) // 2
    img = cv2.resize(img[:side, x:x + side], (size, size), interpolation=cv2.INTER_AREA)
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 86])[1]).decode()


def pictures(sets: list[dict]) -> tuple[dict, dict]:
    units = {u["name"] for s in sets for k in "ABC" for u in s[k]}
    items = {i for s in sets for k in "ABC" for u in s[k] for i in u["items"]}
    faces = {p.stem.split("__")[0]: p for p in sorted((ROOT / "assets/templates/unit_portraits").glob("*.png"), reverse=True)}
    faces.pop("Infernal Idol", None)            # its official picture is Pyke's: the name is shown instead
    icons = {p.stem: p for d in ("items", "items_metatft") for p in (ROOT / "assets/templates" / d).glob("*.png")}
    return {n: _picture(faces[n], 72) for n in units if n in faces}, {n: _picture(icons[n], 28) for n in items if n in icons}


def page(sets: list[dict], game) -> str:
    faces, icons = pictures(sets)

    def told(board):
        counts = game.trait_counts([u["name"] for u in board], board)
        traits = sorted(((n, t) for t, n in counts.items() if game.active_tier(t, n) > 0), reverse=True)
        return {"units": [{**u, "cost": game.cost(u["name"])} for u in sorted(board, key=lambda u: (game.cost(u["name"]), u["name"], -u["star"]))],
                "traits": [f"{n} {t}" for n, t in traits]}
    data = {"sets": {s["id"]: {k: told(s[k]) for k in "ABC"} for s in sets}, "shown": shown(sets), "faces": faces, "icons": icons}
    missing = sorted({u["name"] for s in sets for k in "ABC" for u in s[k]} - set(faces)), sorted({i for s in sets for k in "ABC" for u in s[k] for i in u["items"]} - set(icons))
    print("without a picture (the name is shown):", *missing)
    return (ROOT / "scripts/compare_boards.html").read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(data).replace("<", "\\u003c"))


def report(path: Path, game) -> None:
    sets = {s["id"]: s for s in json.loads((OUT / "compare_boards_sets.json").read_text(encoding="utf-8"))}
    given: dict = {}
    for a in json.loads(path.read_text(encoding="utf-8"))["answers"]:
        given.setdefault(a["set"], []).append(a["answer"])
    twice = [v for v in given.values() if len(v) == 2]
    print(f"{len(given)} sets answered, can't tell {sum(v[0] == '?' for v in given.values())}; shown twice {len(twice)}, same answer {sum(a == b for a, b in twice)}")
    for why in ("all", "random", "disputed", "same round", "other games"):
        mine = {s: v for s, v in given.items() if why in ("all", sets[s]["why"], sets[s]["from"])}
        for name, d in (("exact count", exact_distance), ("in pairs", paired_distance)):
            a = agreement(mine, {s: (d(sets[s]["A"], sets[s]["B"], game), d(sets[s]["A"], sets[s]["C"], game)) for s in mine})
            print(f"  {why:12s} {name:12s} right {a['right']} of {a['of']}, too close to say {a['unclear']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    game = load_game_data("TFTSet19")
    if args.report:
        return report(args.report, game)
    sets = pick(_rounds(), game)
    print(Counter((s["why"], s["from"]) for s in sets), "games", len({s["game"] for s in sets}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "compare_boards_sets.json").write_text(json.dumps(sets), encoding="utf-8")
    (OUT / "compare_boards.html").write_text(page(sets, game), encoding="utf-8")
    print(OUT / "compare_boards.html")


if __name__ == "__main__":
    main()
