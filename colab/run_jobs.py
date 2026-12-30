"""
Train and score copying models from a job list, on Colab or anywhere: python colab/run_jobs.py DATA_DIR OUT_DIR

OUT_DIR/../jobs.json, for example:
    {"train": [{"size": "256x8", "epochs": 20, "seed": 0}],
     "score": {"deeper": ["256x8", "play_v4_copy_256x8e20_0.pt"]}}

Everything finished stays in OUT_DIR (weights, copy4.jsonl = validation games, copy4_test.jsonl = test games, log.txt) and
is not done again. A training cut off in the middle goes on from its last finished epoch.
"""

from __future__ import annotations

import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.next_action.examples import Encoder  # noqa: E402
from src.models.next_action.free_run import play, score  # noqa: E402
from src.models.next_action.inputs import GROUPS  # noqa: E402
from src.models.next_action.models import Transformer, scores_of  # noqa: E402
from src.models.next_action.scoring import measure  # noqa: E402
from src.models.next_action.training import fit  # noqa: E402
from src.models.next_action.whole_rounds import counts  # noqa: E402
from src.state.game_data import load_game_data  # noqa: E402

SHOWN = ("guess", "top3", "guess_no_end", "board", "units", "items", "alone", "gold", "rolls", "his_rolls")


def newest_save(folder: Path, name: str) -> Path | None:
    """The save with the most epochs that can be read: a session may end while one is being written."""
    best = None
    for path in folder.glob(f"{name}.save?"):
        try:
            epoch = torch.load(path, map_location="cpu", weights_only=False)["epoch"]
        except Exception:                                       # cut off while writing
            continue
        if best is None or epoch > best[0]:
            best = epoch, path
    return best and best[1]


def missing(jobs: dict, out: Path) -> tuple[list[dict], dict]:
    """The trainings and scorings of the list that have no result yet."""
    train = [j for j in jobs.get("train", []) if not (out / weights_name(j)).exists()]
    file = out / "copy4_test.jsonl"
    done = {(r["name"], r["weights"]) for r in map(json.loads, file.read_text().splitlines())} if file.exists() else set()
    return train, {n: j for n, j in jobs.get("score", {}).items() if (n, j[1]) not in done}


def run_name(job: dict) -> str:
    return f"{job['size']}e{job['epochs']}_{job.get('seed', 0)}"


def weights_name(job: dict) -> str:
    return f"play_v4_copy_{run_name(job)}.pt"


class Runner:
    def __init__(self, data: Path, out: Path, few: int | None = None):
        self.data, self.out, self.few = data, out, few          # few: only that many games per part (a dry run)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(2)
        out.mkdir(parents=True, exist_ok=True)
        self.game = load_game_data("TFTSet19")
        self.enc = Encoder(self.game, clock=False, groups=GROUPS, know=self.read("know.pkl"))
        self.more, self.rounds = self.read("shops.pkl"), self.read("rounds_next.pkl")
        self.split = {k: v[:few] for k, v in json.loads((data / "split.json").read_text()).items()}

    def read(self, name):
        return pickle.loads((self.data / name).read_bytes())

    def say(self, line: str) -> None:
        print(line, flush=True)
        with (self.out / "log.txt").open("a") as f:
            f.write(time.strftime("%m-%d %H:%M:%S ") + line + "\n")

    def examples(self, part: str) -> list[tuple[str, dict]]:
        return [(n, e) for n in self.split[part] for e in self.read(f"play/{n}.pkl")]

    def model(self, size: str) -> Transformer:
        width, layers = map(int, size.split("x"))
        return Transformer(self.enc, width=width, heads=width // 16, layers=layers, past=False)

    def results(self, model, part: str) -> tuple[dict, dict]:
        """Single decisions and whole rounds. Validation counts only rounds whose recorded actions lead to the real board."""
        named = self.examples(part)
        X = [e for _, e in named]
        S = scores_of(model, X)
        right = [[k for k, y in zip(e["keys"], e["target"]) if y > .5] for e in X]
        acts = [i for i, keys in enumerate(right) if ("end",) not in keys]
        every, acting = measure(X, S), measure([X[i] for i in acts], [S[i] for i in acts])
        q = {"guess": every["action"], "top3": every["top3"], "type": every["type"], "guess_no_end": acting["action"]}
        rounds = [r for n in self.split[part] for r in self.rounds.get(n, []) if part == "test" or r["clean"]]
        ran = play(rounds, lambda V: scores_of(model, V, batch=1024), self.enc, self.game, more=self.more)
        q.update(score(rounds, ran, self.game))
        each = {"hit": np.array([e["target"][s.argmax()] > .5 for e, s in zip(X, S)]), "game": np.array([n for n, _ in named]),
                "kind": np.array([sorted({k[0] for k in keys})[0] for keys in right]),
                "counts": np.array([counts(r, o) for r, o in zip(rounds, ran)]), "rgame": np.array([r["game"] for r in rounds])}
        return {k: float(v) for k, v in q.items()}, each

    def train(self, job: dict) -> None:
        name, seed, start = run_name(job), job.get("seed", 0), time.time()
        local = Path("/tmp" if Path("/tmp").exists() else self.data) / f"{name}.save"
        local.unlink(missing_ok=True)
        if was := newest_save(self.out, name):
            shutil.copyfile(was, local)
            self.say(f"{name}: going on from a save")
        train, val = self.examples("train"), self.examples("val")
        torch.manual_seed(seed)
        model = self.model(job["size"])
        self.say(f"{name}: {sum(p.numel() for p in model.parameters()):,} parameters, {len(train):,} decisions, on {self.device}")
        model = fit(model, [e for _, e in train], [e for _, e in val], epochs=job["epochs"], batch=512, lr=2e-3, decay=True, seed=seed,
                    device=self.device, log=lambda s: self.say(f"{name} {s.strip()} {time.time() - start:.0f}s"),
                    save=local, saved=lambda epoch: shutil.copyfile(local, self.out / f"{name}.save{epoch % 2}"))
        q, each = self.results(model, "val")
        np.savez(self.out / f"copy4_{name}.npz", **each)
        self.write("copy4.jsonl", {"config": name.rsplit("_", 1)[0], "seed": seed, "on": "val", **model.best, **q})
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, self.out / weights_name(job))
        for old in self.out.glob(f"{name}.save?"):
            old.unlink()
        self.say(f"{name} VALIDATION {model.best} " + self.short(q))

    def score(self, name: str, size: str, weights: str) -> None:
        model = self.model(size)
        file = self.out / weights
        model.load_state_dict(torch.load(file if file.exists() else self.data / "weights" / weights, map_location="cpu"))
        q, each = self.results(model.to(self.device).eval(), "test")
        np.savez(self.out / f"copy4_test_{name}.npz", **each)
        self.write("copy4_test.jsonl", {"name": name, "weights": weights, "on": "test", **q})
        self.say(f"{name} TEST " + self.short(q))

    def write(self, file: str, row: dict) -> None:
        with (self.out / file).open("a") as f:
            f.write(json.dumps(row) + "\n")

    @staticmethod
    def short(q: dict) -> str:
        return " ".join(f"{k} {q[k]:.3f}" for k in SHOWN if k in q)


def main(data: Path, out: Path) -> None:
    jobs = json.loads((out.parent / "jobs.json").read_text())
    train, scoring = missing(jobs, out)
    if train or scoring:
        run = Runner(data, out, jobs.get("few"))
        for job in train:
            run.train(job)
        for name, (size, weights) in scoring.items():
            run.score(name, size, weights)
        run.say("ALL DONE")
    file = out / "copy4_test.jsonl"
    print("\nTest games:" if file.exists() else "\nNothing scored on the test games yet.")
    for r in map(json.loads, file.read_text().splitlines() if file.exists() else []):
        print(f"  {r['name']:10} first guess {r['guess']:.1%}   board {r['board']:.1%}   units {r['units']:.1%}   items {r['items']:.1%}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
