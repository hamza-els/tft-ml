"""
Train and score copying models from a job list, on Colab or anywhere: python colab/run_jobs.py DATA_DIR OUT_DIR

OUT_DIR/../jobs.json, for example:
    {"train": [{"size": "256x8", "epochs": 20, "seed": 0},
               {"name": "half", "size": "256x4", "epochs": 40, "share": 0.5}],   learnt from half of the games
     "score": {"deeper": ["256x8", "play_v4_copy_256x8e20_0.pt"]},
     "space": [{"seed": 0, "epochs": 30},                           the board and state embedding (board_space.py)
               {"name": "graded", "graded": true}]}                 the same with the board rebuilt from its numbers, and graded changes (board_edits.py)
     "ends": {"train": {"plays": 12}, "val": {"plays": 32, "rounds": 480}},   ends our model reaches, for the judge (OUT_DIR/judge, in chunks)
     "judge": [{"kind": "cross"}, {"kind": "dot"}, {"kind": "end"}]           which end is most like the player's (judge.py);
                                                                              {"name": "half", "kind": "dot", "share": 0.5}: learnt from half of the games

Everything finished stays in OUT_DIR (weights, copy4.jsonl = validation games, copy4_test.jsonl = test games, space.jsonl,
log.txt) and is not done again. A copying model cut off in the middle goes on from its last finished epoch.
"""

from __future__ import annotations

import json
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.next_action.board_checks import by_boards, by_model, edited, far_and_near_rounds, ordered_ends, same_comp, share_right  # noqa: E402
from src.models.next_action.board_edits import Company, Lessons, board_only, board_tokens  # noqa: E402
from src.models.next_action.board_space import Space, exact_distance, learn, paired_distance, partners, vectors, view  # noqa: E402
from src.models.next_action.examples import Encoder  # noqa: E402
from src.models.next_action.free_run import play, score  # noqa: E402
from src.models.next_action.inputs import GROUPS  # noqa: E402
from src.models.next_action.judge import DRAWN, Judge, add_learnt, chosen, ends_of, groups_of, outcome, ranks_first  # noqa: E402
from src.models.next_action.judge import learn as learn_judge, scores as judge_scores  # noqa: E402
from src.models.next_action.models import Transformer, scores_of  # noqa: E402
from src.models.next_action.scoring import measure  # noqa: E402
from src.models.next_action.training import fit  # noqa: E402
from src.models.next_action.whole_rounds import counts  # noqa: E402
from src.state.game_data import load_game_data  # noqa: E402

VAL_ROUNDS = 200                                                    # whose ends are played for the embedding's questions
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


def missing(jobs: dict, out: Path) -> tuple[list[dict], dict, list[dict]]:
    """The trainings, scorings and embeddings of the list that have no result yet."""
    train = [j for j in jobs.get("train", []) if not (out / weights_name(j)).exists()]
    file = out / "copy4_test.jsonl"
    done = {(r["name"], r["weights"]) for r in map(json.loads, file.read_text().splitlines())} if file.exists() else set()
    return train, {n: j for n, j in jobs.get("score", {}).items() if (n, j[1]) not in done}, [
        j for j in jobs.get("space", []) if not (out / f"{space_name(j)}.pt").exists()]


def found_first(distance, at: list[tuple], pick, within: int | None = None) -> float:
    """
    Share of the states `pick` whose nearest other state is a neighbouring round of the same game. at: (game, round) per
    state; distance(i, others) -> array. The game's rounds further away take no part. within: only states at most that
    many rounds earlier or later do, so that how far the game is gives nothing away.
    """
    near, right, asked = partners(at), 0, 0
    for i in pick:
        others = [j for j, (game, r) in enumerate(at) if j != i and (game != at[i][0] or j in near[i])
                  and (within is None or abs(r - at[i][1]) <= within)]
        if near[i] and others:
            asked += 1
            right += others[int(np.argmin(distance(i, others)))] in near[i]
    return right / max(1, asked)


CHUNK = 100                                                         # rounds whose ends are saved together


def judge_name(job: dict) -> str:
    return "_".join(["judge_v4", *([job["name"]] if "name" in job else []), job["kind"], str(job.get("seed", 0))])


def judges_missing(jobs: dict, out: Path) -> list[dict]:
    return [j for j in jobs.get("judge", []) if not (out / f"{judge_name(j)}.pt").exists()]


def chunks(out: Path, part: str, plays: int, n: int) -> list[tuple[Path, int, int]]:
    return [(out / "judge" / f"{part}_{plays}_{a // CHUNK:03}.pkl", a, min(n, a + CHUNK)) for a in range(0, n, CHUNK)]


def open_chunks(files: list[tuple], worker: int, workers: int) -> list[tuple]:
    return [f for i, f in enumerate(files) if i % workers == worker and not f[0].exists()]


def part_of(data: list[dict], share: float) -> list[dict]:
    """The rounds of that share of the games; a smaller share lies within a larger one."""
    games = sorted({d["game"] for d in data})
    some = {games[i] for i in np.random.default_rng(0).permutation(len(games))[:round(share * len(games))]}
    return [d for d in data if d["game"] in some]


def games_for(job: dict, names: list[str]) -> list[str]:
    """The training games this job learns from."""
    return [d["game"] for d in part_of([{"game": n} for n in names], job.get("share", 1))]


def run_name(job: dict) -> str:
    return "_".join([f"{job['size']}e{job['epochs']}", *([job["name"]] if "name" in job else []), str(job.get("seed", 0))])


def space_name(job: dict) -> str:
    return "_".join(["space_v4", *([job["name"]] if "name" in job else []), str(job.get("seed", 0))])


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

    def examples(self, part: str, names: list[str] | None = None) -> list[tuple[str, dict]]:
        return [(n, e) for n in (names or self.split[part]) for e in self.read(f"play/{n}.pkl")]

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
        names = games_for(job, self.split["train"])
        train, val = self.examples("train", names), self.examples("val")
        torch.manual_seed(seed)
        model = self.model(job["size"])
        self.say(f"{name}: {sum(p.numel() for p in model.parameters()):,} parameters, {len(train):,} decisions of {len(names)} games, on {self.device}")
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

    def starts(self, part: str) -> list[dict]:
        """Every round's start as the embedding sees it, with its game, its place in the game and its board."""
        return [{"game": n, "at": (int(r["round"][0]) - 1) * 7 + int(r["round"][1]), "board": r["start"]["board"], **view(r["start"], self.plain)}
                for n in self.split[part] for r in self.rounds.get(n, [])]

    def space(self, job: dict) -> None:
        name, seed, start, more = space_name(job), job.get("seed", 0), time.time(), {}
        self.plain = Encoder(self.game, clock=False)
        train, val = self.starts("train"), self.starts("val")
        if "name" in job:
            company = Company([t for v in train if len(t := board_only(v["tok"]))], self.plain)
            ends = [self.order(part, n) if job.get("graded") else [] for part, n in (("train", job.get("rounds", 800)), ("val", VAL_ROUNDS))]
            more = {"board_weight": 0.3, "lessons": Lessons(self.plain, company, bool(job.get("graded")), *ends)}
        torch.manual_seed(seed)
        model = Space(self.plain, rebuild="name" in job)
        self.say(f"{name}: {sum(p.numel() for p in model.parameters()):,} parameters, {len(train):,} states, {len(val):,} to check, on {self.device}")
        model = learn(model, train, val, epochs=job.get("epochs", 30), device=self.device, seed=seed,
                      log=lambda s: self.say(f"{name} {s} {time.time() - start:.0f}s"), **more)
        boards, states = vectors(model, val)
        at = [(v["game"], v["at"]) for v in val]
        pick = np.random.default_rng(0).permutation(len(val))[:job.get("asked", 200)]
        measures = {"board_vector": lambda i, js: -boards[js] @ boards[i], "state_vector": lambda i, js: -states[js] @ states[i],
                    "exact": lambda i, js: [exact_distance(val[i]["board"], val[j]["board"]) for j in js],
                    "paired": lambda i, js: [paired_distance(val[i]["board"], val[j]["board"], self.game) for j in js]}
        q = {f"{m}{'_same_time' if within else ''}": found_first(d, at, pick, within) for m, d in measures.items() for within in (None, 2)}
        if more:
            q.update({f"read back {k}": v for k, v in more["lessons"].stats(model, val, self.device).items()})
            q.update(self.questions(model, val, company))
        np.savez(self.out / f"{name}_val.npz", boards=boards, states=states, game=np.array([g for g, _ in at]), at=np.array([r for _, r in at]))
        self.write("space.jsonl", {"name": name, "seed": seed, "on": "val", **model.best, **q})
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, self.out / f"{name}.pt")
        self.say(f"{name} VALIDATION epoch {model.best['epoch']}, nearest is a neighbouring round: " + ", ".join(f"{k} {v:.1%}" for k, v in q.items() if isinstance(v, float)))

    def questions(self, model, val: list[dict], company) -> dict:
        """The model, the exact count and the paired units on the same questions, all from validation games."""
        rng = np.random.default_rng(0)
        states = [{"game": v["game"], "at": v["at"], "tok": t} for v in val if len(t := board_only(v["tok"]))]
        asked = {**edited([states[i]["tok"] for i in rng.permutation(len(states))[:600]], company, rng), "same comp 5-9 rounds later": same_comp(states, rng, 400),
                 "next round before 3 later": far_and_near_rounds(states, rng, 600), "end more like the real one": self.order("val", VAL_ROUNDS)}
        measures = {"learnt": by_model(model), "exact": by_boards(exact_distance, self.plain, self.game), "paired": by_boards(paired_distance, self.plain, self.game)}
        q = {}
        for what, some in asked.items():
            if some:
                q[what] = {m: share_right(some, d) for m, d in measures.items()}
                self.say(f"  {what} ({len(some)}): " + ", ".join(f"{m} {v:.1%}" for m, v in q[what].items()))
        return q

    def ends(self, part: str, n: int, plays: int = 4) -> list[dict]:
        """Ends the copying model reaches from n round starts, drawn by chance, beside the player's real one (the next round's start). Kept in OUT_DIR."""
        file = self.out / f"ends_{part}_{n}.pkl"
        if not file.exists():
            weights = "play_v4_copy_256x4e20_0.pt"
            model = self.model("256x4")
            model.load_state_dict(torch.load(self.data / "weights" / weights, map_location="cpu"))
            model.to(self.device).eval()
            rounds = [r for g in self.split[part] for r in self.rounds.get(g, []) if r["clean"] and r["next"]]
            rounds = [rounds[i] for i in np.random.default_rng(0).permutation(len(rounds))[:n]]
            draw, out, start = np.random.default_rng(1), [], time.time()
            for a in range(0, len(rounds), 100):
                some = [r for r in rounds[a:a + 100] for _ in range(plays)]
                ran = play(some, lambda V: scores_of(model, V, batch=1024), self.enc, self.game, more=self.more, draw=draw, luck=[a + i // plays for i in range(len(some))])
                out += [{"game": r["game"], "round": r["round"], "real": r["next"], "ends": [o["round"].row for o in ran[i * plays:(i + 1) * plays]]}
                        for i, r in enumerate(rounds[a:a + 100])]
                self.say(f"ends {part}: {len(out)} of {len(rounds)} rounds, {time.time() - start:.0f}s")
            file.write_bytes(pickle.dumps(out))
        return pickle.loads(file.read_bytes())

    def order(self, part: str, n: int, each: int = 4) -> list[tuple]:
        """At most `each` pairs of ends a round, as tokens: (real, nearer, farther)."""
        rng, out = np.random.default_rng(2), []
        for r in self.ends(part, n):
            pairs = ordered_ends(r["real"]["board"], [e["board"] for e in r["ends"]], self.game)
            for i in rng.permutation(len(pairs))[:each]:
                boards = [board_tokens({"board": b}, self.plain) for b in pairs[i]]
                if all(map(len, boards)):
                    out.append(tuple(boards))
        return out

    def judge_rounds(self, part: str, spec: dict) -> list[dict]:
        rounds = [r for g in self.split[part] for r in self.rounds.get(g, []) if r["clean"] and r["items_ok"]]
        return [rounds[i] for i in np.random.default_rng(0).permutation(len(rounds))[:spec.get("rounds")]]

    def judge_ends(self, specs: dict, worker: int, workers: int) -> None:
        """This worker's share of the chunks; the validation games first."""
        weights, start = "play_v4_copy_256x4e20_0.pt", time.time()
        model = self.model("256x4")
        model.load_state_dict(torch.load(self.data / "weights" / weights, map_location="cpu"))
        model.to(self.device).eval()
        plain = Encoder(self.game, clock=False)
        for part, spec in sorted(specs.items(), key=lambda x: x[0] != "val"):
            rounds = self.judge_rounds(part, spec)
            files = chunks(self.out, part, spec["plays"], len(rounds))
            for file, a, b in open_chunks(files, worker, workers):
                got = ends_of(rounds[a:b], lambda V: scores_of(model, V, batch=1024), self.enc, plain, self.game, spec["plays"], self.more, np.random.default_rng([a, part == "val"]), a)
                file.parent.mkdir(exist_ok=True)
                file.with_suffix(".part").write_bytes(pickle.dumps(got))
                file.with_suffix(".part").replace(file)
                self.say(f"ends {part} chunk {a // CHUNK + 1} of {len(files)}, {time.time() - start:.0f}s")

    def judge(self, jobs: list[dict], specs: dict) -> None:
        plain, sets = Encoder(self.game, clock=False), {}
        weights = {n: torch.load(self.data / "weights" / f, map_location="cpu") for n, f in (("start", "play_v4_copy_256x4e20_0.pt"), ("end", "space_v4_graded_0.pt"))}
        space = Space(plain, rebuild=True)
        space.load_state_dict(weights["end"])
        for part, spec in specs.items():
            files = chunks(self.out, part, spec["plays"], len(self.judge_rounds(part, spec)))
            sets[part] = [r for f, _, _ in files for r in pickle.loads(f.read_bytes())]
            add_learnt(sets[part], by_model(space.to(self.device)))
        val = sets["val"]
        kinds = [len(set(groups_of(r["ends"])[DRAWN:])) for r in val]
        self.say(f"judge: {len(sets['train']):,} rounds to learn from, {len(val)} to check with {np.mean(kinds):.1f} different ends each")
        for job in jobs:
            name, start, some = judge_name(job), time.time(), part_of(sets["train"], job.get("share", 1))
            self.say(f"{name}: {len(some):,} rounds of {len({d['game'] for d in some})} games")
            torch.manual_seed(job.get("seed", 0))
            model = Judge(self.enc, plain, job["kind"])
            if model.start is not None:
                model.start.load_state_dict(weights["start"])
            model.end.load_state_dict({k: v for k, v in weights["end"].items() if not k.startswith("back.")})
            model = learn_judge(model, some, val, epochs=job.get("epochs", 20), batch=job.get("batch", 64), device=self.device, seed=job.get("seed", 0),
                                log=lambda s: self.say(f"{name} {s} {time.time() - start:.0f}s"))
            S = judge_scores(model, val)
            keep = [0, *range(DRAWN, len(val[0]["ends"]))]
            groups = [groups_of(r["ends"])[keep] for r in val]
            q = {**model.best, "first": float(np.mean([ranks_first(s[keep], g) for s, g in zip(S, groups)])), "chance": float(np.mean([(g == g[0]).mean() for g in groups]))}
            take = chosen(val, S)
            table = {k: outcome(val, v) for k, v in take.items()}
            self.write("judge.jsonl", {"name": name, **q, "table": table})
            np.savez(self.out / f"{name}_val.npz", scores=np.stack(S), counts=np.stack([r["counts"] for r in val]), game=np.array([r["game"] for r in val]), **{f"take {k}": v for k, v in take.items()})
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, self.out / f"{name}.pt")
            self.say(f"{name} VALIDATION epoch {q['epoch']}: his end first {q['first']:.1%}, by chance {q['chance']:.1%}")
            for k, row in table.items():
                self.say(f"  {k:16} " + ", ".join(f"{x} {v:.1f}" if x == "gold" else f"{x} {v:.1%}" for x, v in row.items()))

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
    train, scoring, spaces = missing(jobs, out)
    judges = judges_missing(jobs, out)
    if train or scoring or spaces or judges:
        run = Runner(data, out, jobs.get("few"))
        for job in train:
            run.train(job)
        for job in spaces:
            run.space(job)
        for name, (size, weights) in scoring.items():
            run.score(name, size, weights)
        if judges:
            for w in [subprocess.Popen([sys.executable, "-u", __file__, str(data), str(out), str(i), "2"]) for i in range(2)]:
                if w.wait():
                    raise RuntimeError("a worker that plays the ends failed")
            run.judge(judges, jobs["ends"])
        run.say("ALL DONE")
    file = out / "copy4_test.jsonl"
    print("\nTest games:" if file.exists() else "\nNothing scored on the test games yet.")
    for r in map(json.loads, file.read_text().splitlines() if file.exists() else []):
        print(f"  {r['name']:10} first guess {r['guess']:.1%}   board {r['board']:.1%}   units {r['units']:.1%}   items {r['items']:.1%}")


if __name__ == "__main__":
    where = Path(sys.argv[1]), Path(sys.argv[2])
    if len(sys.argv) == 5:                                          # worker i of n, for the ends
        listed = json.loads((where[1].parent / "jobs.json").read_text())
        Runner(*where, listed.get("few")).judge_ends(listed["ends"], int(sys.argv[3]), int(sys.argv[4]))
    else:
        main(*where)
