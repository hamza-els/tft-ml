"""How good guesses are, and the floor they have to beat."""

from __future__ import annotations

import numpy as np

from src.models.next_action.examples import CAND, KINDS


def measure(examples: list[dict], scores: list[np.ndarray]) -> dict[str, float]:
    """
    action   the first guess was something still to be done      type    ... its kind was (chances added up per kind)
    top3     one of the first three was                           window  at a window's start: of his n actions, how many
                                                                         are among the n best guesses
    """
    action, kind, top3, window = [], [], [], []
    for e, s in zip(examples, scores):
        right, order = e["target"] > 0.5, np.argsort(-s, kind="stable")
        p = np.exp(s - s.max())
        per_kind = np.bincount(e["cand_id"][:, 0], p, len(KINDS) + 1)
        action.append(right[order[0]])
        top3.append(right[order[:3]].any())
        kind.append(per_kind.argmax() in set(e["cand_id"][right, 0]))
        if e.get("opens"):
            window.append(right[order[:int(right.sum())]].mean())
    return {"action": float(np.mean(action)), "type": float(np.mean(kind)), "top3": float(np.mean(top3)),
            "window": float(np.mean(window)) if window else float("nan"), "n": len(action)}


def kind_prior(train: list[dict]) -> np.ndarray:
    """Per kind: how often it is still to be done when it is possible."""
    can, does = np.zeros(len(KINDS) + 1), np.zeros(len(KINDS) + 1)
    for e in train:
        can[np.unique(e["cand_id"][:, 0])] += 1
        does[np.unique(e["cand_id"][e["target"] > 0.5, 0])] += 1
    return does / np.maximum(can, 1)


def commonest(examples: list[dict], prior: np.ndarray, seed: int = 0) -> list[np.ndarray]:
    """The floor: always the commonest kind, any one of its choices."""
    rng = np.random.default_rng(seed)
    return [np.log(prior[e["cand_id"][:, 0]] + 1e-6) * 50 + rng.random(len(e["target"])) * 1e-3 for e in examples]


def simple_rules(examples: list[dict]) -> list[np.ndarray]:
    """A player's rules of thumb: buy what he has copies of, put items on, fill the board, roll above 50 gold, else stop."""
    col = {n: i for i, n in enumerate(CAND)}
    out = []
    for e in examples:
        s, k = np.zeros(len(e["target"])), e["cand_id"][:, 0]
        c, is_ = e["cand"], lambda name: k == KINDS.index(name) + 1
        s[is_("pick")] = 9
        s += is_("buy") * np.where(c[:, col["copies"]] > 0, 6 + c[:, col["stars_up"]] + c[:, col["copies"]], 0.5)
        s += is_("to_board") * np.where(c[:, col["team_full"]] == 0, 5 + c[:, col["star"]] + c[:, col["cost"]], 0.4)
        s += is_("equip") * np.where((c[:, col["item_component"]] == 0) & (c[:, col["on_board"]] == 1), 4 + c[:, col["best_star"]] + c[:, col["cost"]], 0.3)
        s += is_("reroll") * np.where(c[:, col["gold_left"]] >= 1, 3, 0.2) + is_("end") * 2
        out.append(s)
    return out
