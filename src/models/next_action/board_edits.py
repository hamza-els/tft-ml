"""
Lessons that make the 64 numbers of a board keep its details (docs/superpowers/specs/2026-12-28-round-judge-design.md, step 2).

"Rounds one or two apart are alike" alone teaches a model to ignore what one round changes. So here
- the board has to be rebuilt from its numbers: champions, stars, items;
- graded: of copies with 1, 2 and 4 changed units the less changed one is nearer, a swap for a champion that fits the comp is
  nearer than one for a stranger, and of two ends reached from one start the one more like the player's real end is.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from src.models.next_action.board_space import HEX, ITEMS, STAR, UNIT, _collate, view
from src.models.next_action.examples import BOARD

STEPS = (1, 2, 4)                                                   # changed units of the copies in a chain
KINDS, SHARES = ("star", "item", "gone", "new", "swap"), (0.25, 0.25, 0.1, 0.1, 0.3)
SCALE = 50.0                                                        # of the differences between likenesses that are put in order
SMALLEST = 5                                                        # units a board needs for the graded lessons


def board_only(tok: np.ndarray) -> np.ndarray:
    out = tok[tok[:, 0] == BOARD].copy()
    out[:, HEX] = 0
    return out


def board_tokens(row: dict, enc) -> np.ndarray:
    """The board's units as tokens, without where they stand."""
    return board_only(view(row, enc)["tok"])


def to_board(tok: np.ndarray, enc) -> list[dict]:
    units, items = ({i: n for n, i in table.items()} for table in (enc.units, enc.items))
    return [{"name": units[t[UNIT]], "star": int(t[STAR]), "items": [items[i] for i in t[list(ITEMS)] if i]} for t in tok]


class Company:
    """Who stands with whom, from real boards (their tokens)."""

    def __init__(self, boards: list[np.ndarray], enc):
        n = max(enc.units.values()) + 1
        there = np.zeros((len(boards), n))
        for i, tok in enumerate(boards):
            there[i, tok[:, UNIT]] = 1
        self.real = np.array(sorted({i for name, i in enc.units.items() if enc.game.traits_of(name)} & set(np.flatnonzero(there.sum(0)))))
        self.with_ = np.log((there.T @ there + 0.5) / (there.sum(0)[:, None] + 0.5 * n))           # [u, c]: how often c stands beside u
        held = np.concatenate([tok[:, list(ITEMS)].ravel() for tok in boards])
        self.items = held[held > 0]
        self.items = self.items if len(self.items) else np.array([1])

    def _ranked(self, others: np.ndarray, never: set) -> np.ndarray:
        left = np.array([c for c in self.real if c not in never])
        return left[np.argsort(-self.with_[others][:, left].sum(0), kind="stable")]

    def fitting(self, others, never, rng, first: int = 5) -> int:
        ranked = self._ranked(others, never)
        good = self.with_[others][:, ranked[:first]].sum(0)
        return int(rng.choice(ranked[:first][good > good[0] - 2 * len(others) ** 0.5]))              # not the 5th best when only one fits

    def stranger(self, others, never, rng) -> int:
        ranked = self._ranked(others, never)
        return int(rng.choice(ranked[len(ranked) // 2:]))


def edit(tok: np.ndarray, company: Company, rng, done: set) -> tuple[np.ndarray, int]:
    """(a copy with one unit changed that is not in `done`, that unit's place). A new unit stands last; one that left keeps its place empty in a chain."""
    at = int(rng.choice([i for i in range(len(tok)) if i not in done]))
    kind, new = rng.choice(KINDS, p=SHARES), tok.copy()
    unit, held = new[at], [i for i in tok[at, list(ITEMS)] if i]
    if kind == "star":
        unit[STAR] = rng.choice([s for s in (tok[at, STAR] - 1, tok[at, STAR] + 1) if 1 <= s <= 3])
    elif kind == "item":
        if held and rng.random() < 0.5:
            held.pop(rng.integers(len(held)))
        elif len(held) < 3:
            held.append(int(rng.choice(company.items)))
        else:
            other = [i for i in company.items if i != held[0]]
            held[0] = int(rng.choice(other)) if other else 0
        held = [i for i in held if i]
        unit[list(ITEMS)] = held + [0] * (3 - len(held))
    elif kind == "gone":
        return np.delete(new, at, 0), at
    else:
        others, never = np.delete(tok[:, UNIT], at), set(tok[:, UNIT].tolist())
        champion = company.fitting(others, never, rng) if rng.random() < 0.5 else company.stranger(others, never, rng)
        if kind == "new":
            more = np.zeros((1, tok.shape[1]), tok.dtype)
            more[0, [0, UNIT, STAR]] = BOARD, champion, 1
            return np.concatenate([new, more]), len(tok)
        unit[UNIT] = champion
    return new, at


def chain(tok: np.ndarray, company: Company, rng) -> list[np.ndarray]:
    """Copies with STEPS units changed, each going on from the one before; never the same unit twice."""
    out, done = [], set()
    for n in range(1, STEPS[-1] + 1):
        size = len(tok)
        tok, at = edit(tok, company, rng, done)
        done = {i - (i > at) for i in done} if len(tok) < size else done | {at}
        if n in STEPS:
            out.append(tok)
    return out


def swaps(tok: np.ndarray, company: Company, rng, at: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The board with one unit swapped for a champion that fits the others, and for one that doesn't."""
    at = int(rng.integers(len(tok))) if at is None else at
    others, never = np.delete(tok[:, UNIT], at), set(tok[:, UNIT].tolist())
    fit, strange = tok.copy(), tok.copy()
    fit[at, UNIT], strange[at, UNIT] = company.fitting(others, never, rng), company.stranger(others, never, rng)
    return fit, strange


class Lessons:
    """The extra loss of board_space.learn. ends: (the real end, a nearer end, a farther end), tokens of boards reached from one start.
    ends_val: the ones used when the model is only being checked."""

    def __init__(self, enc, company: Company, graded: bool, ends: list[tuple] = (), ends_val: list[tuple] = ()):
        self.enc, self.company, self.graded, self.ends, self.ends_val = enc, company, graded, list(ends), list(ends_val)

    def __call__(self, model, views: list[dict], rng, device) -> torch.Tensor:
        boards = [t for v in views if len(t := board_only(v["tok"]))]
        big = [t for t in boards if len(t) >= SMALLEST]
        if not big:
            return self.rebuild_loss(model, self.vectors(model, boards, device), boards) if boards else next(model.parameters()).sum() * 0
        copies = list(zip(*(chain(t, self.company, rng) for t in big)))
        fit, strange = zip(*(swaps(t, self.company, rng) for t in big))
        rows = [boards, big, *copies, fit, strange]
        every = [t for r in rows for t in r]
        got = self.vectors(model, every, device)
        loss = self.rebuild_loss(model, got, every)
        if self.graded:
            _, me, *steps, near, far = got.split([len(r) for r in rows])
            like = [(me * s).sum(-1) for s in (*steps, me.roll(1, 0), near, far)]
            for a, b in ((0, 1), (1, 2), (2, 3), (4, 5)):
                loss = loss + F.softplus(-SCALE * (like[a] - like[b])).mean()
            if ends := self.ends if model.training else self.ends_val:
                loss = loss + self.order_loss(model, ends, rng, device, len(big))
        return loss

    @staticmethod
    def vectors(model, boards: list[np.ndarray], device) -> torch.Tensor:
        blank = {"num": np.zeros(model.numbers, np.float32), "has": np.zeros(model.numbers, bool)}
        return model.vector(model.encode(_collate([{"tok": t, **blank} for t in boards], device), True), True)

    def order_loss(self, model, ends, rng, device, n: int) -> torch.Tensor:
        some = [ends[i] for i in rng.integers(len(ends), size=n)]
        real, near, far = self.vectors(model, [t for part in zip(*some) for t in part], device).split(n)
        return F.softplus(-SCALE * ((real * near).sum(-1) - (real * far).sum(-1))).mean()

    def _asked(self, boards, device):
        """How many of each champion (at most 2), and per unit: board, champion, star, items."""
        count = np.zeros((len(boards), 2, max(self.enc.units.values()) + 1), np.float32)
        for i, t in enumerate(boards):
            n = np.bincount(t[:, UNIT], minlength=count.shape[2])
            count[i] = n >= 1, n >= 2
        at = np.concatenate([np.full(len(t), i) for i, t in enumerate(boards)])
        return torch.from_numpy(count).to(device), torch.from_numpy(at).to(device), torch.from_numpy(np.concatenate(boards).astype(np.int64)).to(device)

    def rebuild_loss(self, model, got: torch.Tensor, boards) -> torch.Tensor:
        count, at, tok = self._asked(boards, got.device)
        there, star, items = model.rebuilt(got, at, tok[:, UNIT])
        loss = F.binary_cross_entropy_with_logits(there, count, reduction="sum") / len(tok)
        loss = loss + F.cross_entropy(star, tok[:, STAR].clamp(max=4))
        u, k = torch.nonzero(tok[:, list(ITEMS)], as_tuple=True)
        return loss + F.cross_entropy(items[u], tok[:, list(ITEMS)][u, k]) if len(u) else loss

    @torch.no_grad()
    def stats(self, model, views: list[dict], device) -> dict:
        """Read back from the numbers: share of the champions (as many guesses as there are), stars, and items (as many guesses as held)."""
        model.eval()
        boards = [t for v in views if len(t := board_only(v["tok"]))]
        count, at, tok = self._asked(boards, device)
        there, star, items = model.rebuilt(self.vectors(model, boards, device), at, tok[:, UNIT])
        order = there[:, 0].argsort(-1, descending=True).cpu().numpy()
        units = [len(set(o[:len(set(t[:, UNIT]))]) & set(t[:, UNIT])) / len(set(t[:, UNIT])) for o, t in zip(order, boards)]
        held = [(set(h[h > 0].tolist()), i) for h, i in zip(tok[:, list(ITEMS)].cpu().numpy(), items.argsort(-1, descending=True)[:, :3].cpu().numpy())]
        held = [len(h & set(i[:len(h)].tolist())) / len(h) for h, i in held if h]
        return {"units": float(np.mean(units)), "stars": float((star.argmax(-1) == tok[:, STAR].clamp(max=4)).float().mean()), "items": float(np.mean(held)) if held else 0.0}
