"""
How far one end of a round is from another, over everything a player decides in it (Hamza, 2026-12-30;
docs/superpowers/specs/2026-12-26-round-simulator-design.md, "The distance alone").

Computed, not learnt: over one round the learnt embedding tells ends apart no better than pairing up units. HP, streak and the others'
HP are left out because they are the same in every try of a round, augments because the recording gives them.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from src.models.next_action.board_space import _named, paired_distance
from src.models.next_action.simulator import XP_NEEDED, Round

PARTS = ("board", "bench", "items", "gold", "xp", "moves")
WEIGHTS = (2, 1, 1, 0.5, 0.5, 1)         # gold and XP swing the most and are mostly one decision; the board would drown


def _units_wrong(a: list[dict], b: list[dict], game) -> float:
    """How many units differ, paired up the cheapest way: a missing one counts 1, a star or an item less (board_space)."""
    return paired_distance(a, b, game) * max(len(_named(a)), len(_named(b)))


def _all_xp(row: dict) -> float:
    return sum(XP_NEEDED[i] for i in range(1, int(row.get("level") or 1)) if i in XP_NEEDED) + (row.get("xp_current") or 0)


def parts_apart(a: dict, b: dict, game) -> np.ndarray:
    """Per part of PARTS but the moves: units wrong on the board, on the bench, unused items wrong, gold and XP more or less."""
    i, j = Counter(a["bench_items"]), Counter(b["bench_items"])
    return np.array([_units_wrong(a["board"], b["board"], game), _units_wrong(a["bench"], b["bench"], game),
                     max(sum(i.values()), sum(j.values())) - sum((i & j).values()), abs(a["gold"] - b["gold"]), abs(_all_xp(a) - _all_xp(b))], float)


def try_apart(ran: dict, rnd: dict, game) -> np.ndarray:
    """Per part of PARTS: a played round against his; last how many moves more or fewer it took (Hamza, 2026-12-30)."""
    moves = sum(k != ("end",) for k in ran["keys"])
    return np.append(parts_apart(ran["round"].row, rnd["goal"]["end"], game), abs(moves - rnd["goal"]["moves"]))


def usual_change(rounds: list[dict], game) -> np.ndarray:
    """Per part how far he gets from the round's start on average. rounds: whole_rounds.with_goal."""
    return np.maximum(1e-9, np.mean([try_apart({"round": Round(r["start"], game, r["world"]), "keys": []}, r, game) for r in rounds], 0))


def apart_from_his(rounds: list[dict], tries: list[list[dict]], game, usual: np.ndarray, weights=WEIGHTS) -> np.ndarray:
    """(rounds, tries): how far each try is from his round; 1 = as far as he moves in a usual round. The parts' mean by weight."""
    w = np.asarray(weights, float) / sum(weights) / usual
    return np.array([[try_apart(o, r, game) @ w for o in played] for r, played in zip(rounds, tries)])
