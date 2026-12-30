"""
Does a measure of how alike two boards are get the plain cases right? (docs/superpowers/specs/2026-12-28-round-judge-design.md, step 2)

Every question is (a board, one that should be nearer, one that should be farther), as tokens without hexes (board_edits.board_tokens).
A measure is a function of two lists of boards -> their distances. Edited boards come from the same rules the lessons use; the
questions from real games (same_comp, far_and_near_rounds) do not.
"""

from __future__ import annotations

import numpy as np
import torch

from src.models.next_action.board_edits import SMALLEST, Lessons, chain, swaps, to_board
from src.models.next_action.board_space import exact_distance, paired_distance

CLEAR = 0.05                                                        # paired distance between two ends that counts as a clear difference
GROWN = 12                                                          # stage 2-5: before it most boards are only what the shop gave


def ordered_ends(real: list[dict], ends: list[list[dict]], game, clear: float = CLEAR) -> list[tuple]:
    """(real, nearer, farther) for every two ends where the paired distance differs clearly and the exact count doesn't say the opposite."""
    far = [(paired_distance(real, e, game), exact_distance(real, e)) for e in ends]
    out = []
    for i in range(len(ends)):
        for j in range(len(ends)):
            if far[j][0] - far[i][0] > clear and far[i][1] <= far[j][1]:
                out.append((real, ends[i], ends[j]))
    return out


def same_comp(states: list[dict], rng, most: int) -> list[tuple]:
    """The same game 5-9 rounds later against another game at that time. states: {"game", "at", "tok"}."""
    out = []
    for i in rng.permutation(len(states)):
        me = states[i]
        later = [s for s in states if s["game"] == me["game"] and 5 <= s["at"] - me["at"] <= 9] if me["at"] >= GROWN else []
        if later:
            it = later[rng.integers(len(later))]
            others = [s for s in states if s["game"] != me["game"] and abs(s["at"] - it["at"]) <= 1]
            if others:
                out.append((me["tok"], it["tok"], others[rng.integers(len(others))]["tok"]))
        if len(out) >= most:
            break
    return out


def far_and_near_rounds(states: list[dict], rng, most: int) -> list[tuple]:
    """The next round of a game against the one three rounds later."""
    by = {(s["game"], s["at"]): s for s in states}
    asked = [(s["tok"], by[g, t + 1]["tok"], by[g, t + 3]["tok"]) for (g, t), s in by.items() if t >= GROWN and (g, t + 1) in by and (g, t + 3) in by]
    return [asked[i] for i in rng.permutation(len(asked))[:most]]


def edited(boards: list[np.ndarray], company, rng) -> dict[str, list[tuple]]:
    """1 changed unit against 2 (going on from it, and changed on their own), 2 against 4, a fitting swap against a stranger."""
    out = {"1 before 2 changes": [], "1 before 2, apart": [], "2 before 4 changes": [], "fitting before stranger": []}
    for t in boards:
        if len(t) >= SMALLEST:
            one, two, four = chain(t, company, rng)
            out["1 before 2 changes"].append((t, one, two))
            out["1 before 2, apart"].append((t, one, chain(t, company, rng)[1]))
            out["2 before 4 changes"].append((t, two, four))
            out["fitting before stranger"].append((t, *swaps(t, company, rng)))
    return out


def share_right(asked: list[tuple], distance) -> float:
    me, near, far = zip(*asked)
    d = np.asarray(distance(far, me)) - np.asarray(distance(near, me))
    return float(np.mean((d > 1e-6) + 0.5 * (np.abs(d) <= 1e-6)))


def by_boards(measure, enc, game):
    """exact_distance / paired_distance as a measure over tokens."""
    return lambda a, b: np.array([measure(to_board(x, enc), to_board(y, enc), game) for x, y in zip(a, b)])


def by_model(model, batch: int = 512):
    device = next(model.parameters()).device

    @torch.no_grad()
    def distance(a, b):
        model.eval()
        both = [torch.cat([Lessons.vectors(model, list(x[i:i + batch]), device) for i in range(0, len(x), batch)]) for x in (a, b)]
        return (1 - (both[0] * both[1]).sum(-1)).float().cpu().numpy()
    return distance
