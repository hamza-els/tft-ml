"""
Learning from how whole rounds end (Hamza, 2026-12-26; docs/superpowers/specs/2026-12-26-round-simulator-design.md, step 4).

A trained model plays each round several times, its choices drawn by their probabilities. Tries that end nearer to his board and gold than
the round's other tries are made likelier, the others less likely (REINFORCE). It learns to end a round like he did, not to win.
"""

from __future__ import annotations

import copy as copying

import numpy as np
import torch

from src.models.next_action.free_run import PARTS, _change, play
from src.models.next_action.models import collate, loss_of, scores_of
from src.models.next_action.replay import replay
from src.models.next_action.simulator import Round

WEIGHTS = (1.0, 0.5, 0.5)       # what board, all units and items count (free_run.PARTS)
QUIET = 0.2                     # off the reward for touching the board in a round he left it alone
GOLD = 0.005                    # off the reward for each gold more or less than he had left


def with_goal(rounds: list[dict], game) -> list[dict]:
    """The rounds with what his own actions make of them in the simulator: {"before": {part: at the start}, "change": {part: ...}, "gold", "board", "moves": how many he made, "end": his state then}."""
    out = []
    for r in rounds:
        start, his = Round(r["start"], game, r["world"]).row, replay(r, game, until=float("inf"))[0].row
        before = {part: of(start) for part, of in PARTS.items()}
        out.append({**r, "goal": {"before": before, "change": {part: _change(before[part], of(his)) for part, of in PARTS.items()}, "gold": his["gold"], "board": his["board"], "moves": sum("key" in s for s in r["steps"]),
                              "end": {k: his.get(k) for k in ("board", "bench", "bench_items", "gold", "level", "xp_current")}}})
    return out


def counts(rnd: dict, ran: dict) -> np.ndarray:
    """Changes in a played round, for board, all units and items: [as he made them, made, his]; last the gold left over compared with his."""
    goal, row, out = rnd["goal"], ran["round"].row, []
    for part, of in PARTS.items():
        mine, his = _change(goal["before"][part], of(row)), goal["change"][part]
        out += [sum((mine & his).values()), sum(mine.values()), sum(his.values())]
    return np.array([*out, row["gold"] - goal["gold"]], float)


def _by_part(c: np.ndarray) -> np.ndarray:
    """(..., part, right / made / his)"""
    return c[..., :-1].reshape(*c.shape[:-1], len(PARTS), 3)


def pooled(c: np.ndarray) -> np.ndarray:
    """Per part the F1 of all these rounds' changes together, as free_run.score has it."""
    right, made, his = _by_part(np.asarray(c)).reshape(-1, len(PARTS), 3).sum(0).T
    return np.where(made + his > 0, 2 * right / np.maximum(made + his, 1), 1.0)


def rewards(c: np.ndarray, f: np.ndarray, size: np.ndarray, parts=WEIGHTS, quiet: float = QUIET, gold: float = GOLD) -> np.ndarray:
    """
    What each round does for the pooled scores when those stand at f (their slope), each over `size` = the changes of a usual
    round and times its weight in `parts`; minus `gold` for each gold away from his, minus `quiet` once for touching a board
    he left alone. A mean of the rounds' own scores made quiet rounds weigh as much as large ones.
    """
    p = _by_part(c)
    slope = (2 * p[..., 0] - f * (p[..., 1] + p[..., 2])) / size
    return slope @ np.asarray(parts, float) - gold * np.abs(c[..., -1]) - quiet * ((p[..., 0, 1] > 0) & (p[..., 0, 2] == 0))


def advantages(worth: np.ndarray) -> np.ndarray:
    """Per round (row) and try: how much better than the mean of the round's other tries."""
    n = worth.shape[1]
    return (worth - worth.mean(1, keepdims=True)) * n / (n - 1)


def tries(rounds: list[dict], scores, enc, game, n: int, rng: np.random.Generator, more: dict | None = None, sharp: float = 1.0) -> list[list[dict]]:
    """Every round played n times (free_run.play), all tries of a round with the same shops past his last one."""
    luck = [s for s in rng.integers(0, 2 ** 31, len(rounds)).tolist() for _ in range(n)]
    out = play([r for r in rounds for _ in range(n)], lambda E: [sharp * s for s in scores(E)], enc, game, more=more, draw=rng, keep=True, luck=luck)
    return [out[i:i + n] for i in range(0, len(out), n)]


def tries_loss(model, played: list[dict], adv: np.ndarray, batch: int = 128, backward: bool = False):
    """
    Minus the log probability of each try's choices times how good the try was, per try. backward: the gradient is made
    part by part, so any number of choices fits into memory.
    """
    seen = [e for o in played for e in o["seen"]]
    worth = np.repeat(np.asarray(adv, np.float32), [len(o["seen"]) for o in played])
    device, total = next(model.parameters()).device, 0.0
    order = np.argsort([len(e["keys"]) for e in seen], kind="stable")            # alike in length: less padding
    order = order[worth[order] != 0]
    for i in range(0, len(order), batch):
        part = order[i:i + batch]
        b = collate([seen[j] for j in part], device)
        logp = model(b).masked_fill(b["cand_pad"], -1e9).log_softmax(-1)
        loss = -(torch.from_numpy(worth[part]).to(device) * (logp * b["target"]).sum(-1)).sum() / len(played)
        if backward:
            loss.backward()
            loss = loss.detach()
        total = total + loss
    return total


def copying_push(model, examples: list[dict], share: float, batch: int = 128) -> None:
    """The gradient of `share` times the copying loss on all examples together, made part by part."""
    device = next(model.parameters()).device
    for i in range(0, len(examples), batch):
        part = examples[i:i + batch]
        b = collate(part, device)
        (share * len(part) / len(examples) * loss_of(model(b), b["target"], b["cand_pad"])).backward()


def learn(model, rounds: list[dict], examples: list[dict], enc, game, more: dict | None = None, updates: int = 100, per: int = 32, n: int = 8,
          lr: float = 3e-4, copy: float = 0.3, parts=WEIGHTS, quiet: float = QUIET, gold: float = GOLD, copy_batch: int = 512, seed: int = 0, device: str = "cuda", check=None, every: int = 20, log=None,
          apart=None, far: float = 0.0, enough=None) -> dict:
    """
    rounds: with_goal(...). Each update: `per` rounds, n tries each, beside `copy` times the copying loss on `copy_batch` examples.
    check: model -> a number, asked before the first update and after every `every`; the model that does best there is kept.
    apart: (rounds, their tries) -> how far each try ends from his board (judge.boards_apart), `far` times that is off the reward.
    enough: what was told so far -> True to end, asked after each check.
    """
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    rng, waiting, told = np.random.default_rng(seed), [], {"reward": [], "board": [], "gold": [], "rolls": [], "check": [], "apart": []}
    best, kept, f = -float("inf"), None, None
    size = np.maximum(1.0, [2 * np.mean([sum(r["goal"]["change"][part].values()) for r in rounds]) for part in PARTS])
    for step in range(updates + 1):
        if check and (step % every == 0 or step == updates):
            now = float(check(model))
            told["check"].append((step, now))
            if now > best:
                best, kept = now, copying.deepcopy(model.state_dict())
            if enough and enough(told):
                break
        if step == updates:
            break
        while len(waiting) < per:
            waiting += rng.permutation(len(rounds)).tolist()
        now, waiting = [rounds[i] for i in waiting[:per]], waiting[per:]
        got = tries(now, lambda E: scores_of(model, E, batch=1024), enc, game, n, rng, more=more)      # scores_of turns dropout off
        c = np.array([[counts(r, o) for o in g] for r, g in zip(now, got)])
        f = pooled(c) if f is None else 0.9 * f + 0.1 * pooled(c)
        worth = rewards(c, f, size, parts, quiet, gold)
        if apart:
            away = apart(now, got)
            worth = worth - far * away
            told["apart"].append(float(away.mean()))
        opt.zero_grad(set_to_none=True)
        model.eval()
        tries_loss(model, [o for g in got for o in g], advantages(worth).ravel(), backward=True)
        if copy and examples:
            model.train()
            copying_push(model, [examples[i] for i in rng.integers(0, len(examples), copy_batch)], copy)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        told["reward"].append(float(worth.mean()))
        told["board"].append(float(pooled(c)[0]))
        told["gold"].append(float(c[..., -1].mean()))
        told["rolls"].append(float(np.mean([o["keys"].count(("reroll",)) for g in got for o in g])))
        if log and step % every == every - 1:
            log(f"update {step + 1}: drawn board {np.mean(told['board'][-every:]):.3f}, gold {np.mean(told['gold'][-every:]):+.1f}, rolls {np.mean(told['rolls'][-every:]):.2f}" + (f", check {told['check'][-1]}" if check else ""))
    if kept is not None:
        model.load_state_dict(kept)
    return told
