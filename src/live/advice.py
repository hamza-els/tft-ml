"""The model's best moves for the state on the screen, and the line that says them."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

LEAST = 0.05                            # moves less likely than this are not shown


def in_words(move: tuple) -> str:
    kind, *what = move
    name = f"{what[0]} {what[1]}★" if kind in ("sell", "to_board", "to_bench") and what[1] > 1 else what[0] if what else ""
    return {"buy": f"Buy {name}", "sell": f"Sell {name}", "reroll": "Roll", "buy_xp": "Buy XP", "to_board": f"{name} onto the board",
            "to_bench": f"{name} to the bench", "equip": f"{name} on {what[1] if len(what) > 1 else ''}", "pick": f"Take {name}", "end": "Nothing more"}[kind]


def top(moves: list[tuple], scores: np.ndarray, n: int = 3) -> list[tuple[tuple, float]]:
    """The n likeliest moves with their share."""
    share = np.exp(scores - np.max(scores))
    share /= share.sum()
    return [(moves[i], float(share[i])) for i in np.argsort(-share)[:n]]


def line(moves: list[tuple[tuple, float]]) -> str:
    return "   |   ".join(f"{in_words(m)} {p:.0%}" for m, p in moves if p >= LEAST)


def possible(moves: list[tuple], state: dict) -> list[tuple]:
    """Without what can't be done now: in a fight nobody goes on or off the board, or is sold off it."""
    if state.get("planning"):
        return moves
    bench = {(u["name"], int(u.get("star") or 1)) for u in state.get("bench") or [] if u.get("name")}
    return [m for m in moves if m[0] not in ("to_board", "to_bench") and (m[0] != "sell" or m[1:] in bench)]


class Steady:
    """What is shown: another best move only once two frames in a row agree on it, as a unit can be misread for one frame."""

    def __init__(self):
        self.shown, self.last = [], None

    def __call__(self, moves: list[tuple[tuple, float]], still: set | None = None) -> list[tuple[tuple, float]]:
        """still: everything that can be done now; a shown move that isn't among it goes at once."""
        best = moves[0][0] if moves else None
        if best == self.last or not moves:
            self.shown = moves
        elif still is not None and self.shown and self.shown[0][0] not in still:
            self.shown = []
        self.last = best
        return self.shown


class Advisor:
    """The next-action model on one state at a time."""

    def __init__(self, game, know: Path, weights: Path, device: str | None = None):
        import torch
        from src.models.next_action.examples import Encoder, choices
        from src.models.next_action.inputs import GROUPS
        from src.models.next_action.models import Transformer, scores_of
        self.game, self.choices, self.scores_of = game, choices, scores_of
        self.enc = Encoder(game, clock=False, groups=GROUPS, know=pickle.loads(Path(know).read_bytes()))
        self.model = Transformer(self.enc, width=256, heads=16, layers=4, past=False)
        self.model.load_state_dict(torch.load(weights, map_location="cpu"))
        self.model.to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()

    def moves(self, state: dict, before: list[tuple], options: list[str] = (), n: int = 3) -> list[tuple[tuple, float]]:
        """The n best moves; self.open = every move that can be done."""
        keys = possible(self.choices(state, self.game, options), state)
        self.open = set(keys)
        return top(keys, self.scores_of(self.model, [self.enc.view(state, keys, before)])[0], n)
