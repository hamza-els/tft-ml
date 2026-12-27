"""
How many games does the next-action model need? Trains every model on more and more games and scores each on the same
held-out games, whole recordings no model ever trains on (docs/superpowers/specs/2026-12-26-next-action-design.md).

    python scripts/next_action_curve.py --prepare --vods VOD...    # states + actions -> examples (once, and after re-cleaning)
    python scripts/next_action_curve.py --held-out VOD...    # train and score; results are added to --out as they come
    python scripts/next_action_curve.py --report             # the table

A run that was stopped goes on where it was: what is in --out isn't trained again.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.models.next_action.windows import MODES, decisions
from src.utils import paths
from src.utils.fast_cores import use_fast_cores

SET = "TFTSet19"
EXAMPLES = paths.LOCAL / "datasets" / "next_action"
SIZES = (25, 50, 100, 150)
DRAWS = {25: 6, 50: 5, 100: 4, 150: 3}


def prepare_game(path: Path) -> tuple[str, int, int]:
    """One game's examples for every window setting -> EXAMPLES/<mode>/<vod>__<game>.pkl; (name, states used, states)."""
    from src.models.next_action.examples import Encoder
    from src.state.game_data import load_game_data
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    actions = [json.loads(line) for line in path.with_name(path.name.replace(".clean.", ".actions.")).read_text(encoding="utf-8").splitlines()]
    game, by_frame = load_game_data(SET), {r["frame"]: r for r in rows}
    name, used, there = f"{path.parent.name}__{path.name[:7]}", 0, 0
    for mode in MODES:
        out, window, enc = [], None, Encoder(game, clock=mode != "play")
        for d in decisions(rows, actions, mode):
            there += 1
            e = enc.example(by_frame[d["frame"]], d)
            if e is None:
                continue
            start = (d["round"], sum(k[0] in ("reroll", "pick") for k in d["before"]))
            e.update(opens=start != window, frame=d["frame"], round=d["round"])      # the first state of a window
            window = start
            out.append(e)
            used += 1
        (EXAMPLES / mode).mkdir(parents=True, exist_ok=True)
        (EXAMPLES / mode / f"{name}.pkl").write_bytes(pickle.dumps(out, protocol=5))
    return name, used, there


def load(mode: str) -> dict[str, list[dict]]:
    return {p.stem: pickle.loads(p.read_bytes()) for p in sorted((EXAMPLES / mode).glob("*.pkl"))}


def draw(games: list[str], size: int, seed: int) -> tuple[list[str], list[str]]:
    """(training, validation) games: `size` in all, a tenth of them (2 at least) only to know when to stop."""
    picked = [games[i] for i in np.random.default_rng(1000 * size + seed).permutation(len(games))[:size]]
    n_val = max(2, round(size / 10))
    return picked[n_val:], picked[:n_val]


def spread(per_game: list[dict], key: str, times: int = 500) -> float:
    """Standard error of a score from drawing the held-out games again."""
    rng, n = np.random.default_rng(0), np.array([g["n"] for g in per_game], float)
    x = np.nan_to_num(np.array([g[key] for g in per_game], float))
    pick = rng.integers(0, len(n), (times, len(n)))
    return float(((x * n)[pick].sum(1) / n[pick].sum(1)).std())


def runs(sizes, total: int, draws: int = 99) -> list[tuple[int, int]]:
    """(size, draw) pairs; the largest size is every game there is when that is fewer than asked for. draws: at most this many each."""
    fit_in = sorted({min(s, total) for s in sizes})
    return [(s, d) for s in fit_in for d in range(min(draws, DRAWS.get(s, 3) if s < total else 3))]


def identity(row: dict) -> tuple:
    """What makes a training the same one; rows from before the settings were stored had the defaults."""
    return (row["mode"], row["model"], row["size"], row["draw"], row.get("batch", 128), row.get("lr"), row.get("decay", False))


def train_all(args):
    import torch

    from src.models.next_action.examples import Encoder
    from src.models.next_action.models import build, scores_of
    from src.models.next_action.scoring import commonest, kind_prior, measure, simple_rules
    from src.models.next_action.training import fit
    from src.state.game_data import load_game_data
    enc, device = Encoder(load_game_data(SET)), "cuda" if torch.cuda.is_available() else "cpu"
    done, how = {identity(r) for r in read(args.out)}, {"batch": args.batch, "lr": args.lr, "decay": args.decay}
    floors = {(r["mode"], r["model"]) for r in read(args.out) if r["size"] == 0}
    for mode in args.modes:
        data = load(mode)
        held = [g for g in data if g.split("__game_")[0] in args.held_out]
        rest = [g for g in data if g not in held]
        assert held and rest, "no held-out or no training games"
        test = [e for g in held for e in data[g]]
        print(f"{mode}: {len(rest)} games to train on, {len(held)} held out with {len(test)} states", flush=True)

        def record(model: str, size: int, seed: int, scores: list, t0: float, **more):
            at, per_game = 0, []
            for g in held:
                per_game.append(measure(data[g], scores[at:at + len(data[g])]))
                at += len(data[g])
            kinds = {}
            for k in range(1, 10):
                ix = [i for i, e in enumerate(test) if e["cand_id"][e["target"] > 0.5, 0].tolist().count(k)]
                kinds[k] = [len(ix), float(np.mean([test[i]["target"][scores[i].argmax()] for i in ix])) if ix else None]
            row = {"mode": mode, "model": model, "size": size, "draw": seed, **measure(test, scores), "kinds": kinds,
                   "se": {k: spread(per_game, k) for k in ("action", "type", "top3")}, "seconds": round(time.time() - t0, 1), **more}
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"  {model:17} {size:4} games, draw {seed}: action {row['action']:.3f}  type {row['type']:.3f}  top 3 {row['top3']:.3f}  "
                  f"window {row['window']:.3f}  ({row['seconds']:.0f} s)", flush=True)
        if (mode, "commonest") not in floors:
            record("commonest", 0, 0, commonest(test, kind_prior([e for g in rest for e in data[g]])), time.time())
            record("rules", 0, 0, simple_rules(test), time.time())
        for size, seed in runs(args.sizes, len(rest), args.draws):
            train, val = draw(rest, size, seed)
            a, b = ([e for g in games for e in data[g]] for games in (train, val))
            for kind in args.models:
                if identity({"mode": mode, "model": kind, "size": size, "draw": seed, **how}) not in done:
                    t0 = time.time()
                    model = fit(build(kind, enc, seed), a, b, epochs=args.epochs, device=device, seed=seed, **how)
                    record(kind, size, seed, scores_of(model, test), t0, **how, **model.best)


def read(out: Path) -> list[dict]:
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] if out.exists() else []


def report(out: Path):
    table = defaultdict(list)
    for r in read(out):
        _, model, _, _, batch, lr, decay = identity(r)
        how = "" if (batch, lr, decay) == (128, None, False) else f" b{batch} lr{lr or 'std'}{' decay' if decay else ''}"
        table[r["mode"], model + how, r["size"]].append(r)
    for (mode, model, size), rs in sorted(table.items()):
        got = "  ".join(f"{k} {np.mean([r[k] for r in rs]):.3f}" + (f" ±{np.std([r[k] for r in rs]):.3f}" if len(rs) > 1 else "")
                        for k in ("action", "type", "top3", "window"))
        print(f"{mode:7} {model:17} {size:4} games x{len(rs)}  {got}  (held-out games ±{np.mean([r['se']['action'] for r in rs]):.3f})")


def main():
    from src.models.next_action.models import KINDS_OF_MODEL
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--vods", nargs="*", help="With --prepare: these recordings only")
    parser.add_argument("--held-out", nargs="*", default=[])
    parser.add_argument("--modes", nargs="*", default=["shared", "own"], choices=MODES)
    parser.add_argument("--models", nargs="*", default=list(KINDS_OF_MODEL), choices=KINDS_OF_MODEL)
    parser.add_argument("--sizes", nargs="*", type=int, default=list(SIZES))
    parser.add_argument("--draws", type=int, default=99, help="At most this many trainings per size; the rest can follow later")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, help="Default: 0.02 for the linear model, 0.001 for the others")
    parser.add_argument("--decay", action="store_true", help="Warm the learning rate up, then let it fall to 0 over --epochs")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=paths.LOCAL / "experiments" / "next_action" / "curve.jsonl")
    args = parser.parse_args()
    use_fast_cores()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        if not args.vods:
            parser.error("--prepare needs --vods: the recordings to make examples of")
        games = [p for v in args.vods for p in sorted((paths.STATES / v).glob("game_??.clean.jsonl"))]
        with ProcessPoolExecutor(args.jobs, initializer=use_fast_cores) as pool:
            for name, used, there in pool.map(prepare_game, games):
                print(f"  {name}: {used} of {there} states", flush=True)
    if args.held_out:
        train_all(args)
    if args.report or args.held_out:
        report(args.out)


if __name__ == "__main__":
    main()
