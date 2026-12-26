"""
What boards look like, learnt before any action (Hamza, 2026-12-26): hide some of a screen's units, items and augments and
let the encoder of the transformer fill them in from the rest. No action labels are needed. encoder_of() is what the
next-action model then starts from.

The shop isn't hidden: its cards are drawn by chance, there is nothing in them to learn.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

from src.models.next_action.examples import AUGMENT, BENCH, BOARD, ITEM
from src.models.next_action.training import ENCODER, lr_factor

UNIT_FIELD, ITEM_FIELDS, AUGMENT_FIELD = 1, (3, 4, 5), 6           # columns of a token (examples.py)
SHARE = 0.2                                                         # of what can be hidden


def screens(rows: list[dict], enc) -> list[dict]:
    """The different screens of a game: {"tok", "state"}, each set of units, shop, items and augments once."""
    out, seen = [], set()
    for row in rows:
        named = [[u for u in row.get(k) or [] if u.get("name") and not u["name"].startswith("_")] for k in ("board", "bench")]
        tok = enc._tokens(row, *named)
        if not len(tok) or tok.tobytes() in seen or not len(_hideable(tok)):
            continue
        seen.add(tok.tobytes())
        out.append({"tok": tok, "state": enc.state(row, [])})
    return out


def _hideable(tok: np.ndarray) -> np.ndarray:
    """(token, field) of everything that can be hidden."""
    can = np.zeros(tok.shape, bool)
    units = np.isin(tok[:, 0], (BOARD, BENCH))
    can[units, UNIT_FIELD] = True
    can[units, ITEM_FIELDS[0]:ITEM_FIELDS[-1] + 1] = True
    can[tok[:, 0] == ITEM, ITEM_FIELDS[0]] = True
    can[tok[:, 0] == AUGMENT, AUGMENT_FIELD] = True
    return np.argwhere(can & (tok > 0))


def hide(tok: np.ndarray, rng, share: float = SHARE) -> tuple[np.ndarray, np.ndarray]:
    """The tokens with some IDs set to 0, and what stood there: rows of (token, field, ID)."""
    can = _hideable(tok)
    pick = rng.random(len(can)) < share
    if not pick.any():
        pick[rng.integers(len(can))] = True
    at, out = can[pick], tok.copy()
    answers = np.column_stack([at, tok[at[:, 0], at[:, 1]]])
    out[at[:, 0], at[:, 1]] = 0
    return out, answers


def without_augments(tok: np.ndarray, rng, share: float) -> np.ndarray:
    """The tokens, on `share` of the calls without the augments: they tell which game it is, and then its comp is learnt by heart."""
    if rng.random() >= share:
        return tok
    out = tok[tok[:, 0] != AUGMENT]
    return out if len(_hideable(out)) else tok


class FillIn(nn.Module):
    """The transformer's encoder with one answer layer per kind of ID; an ID's score is its likeness to that ID's vector."""

    def __init__(self, base, enc):
        super().__init__()
        width = base.names.unit.embedding_dim
        self.base = base
        self.answer = nn.ModuleList(nn.Linear(width, width) for _ in range(3))
        self.often = nn.ParameterList(nn.Parameter(torch.zeros(len(v))) for v in (enc.units, enc.items, enc.augments))

    def forward(self, b, answers):
        """(scores, right IDs) per kind of ID; answers: rows of (example, token, field, ID)."""
        seen = self.base.encode(b)[0][:, 1:]
        n = self.base.names
        table = (n.units(torch.arange(len(self.often[0]), device=seen.device)), n.item.weight, n.augment.weight)
        kind = torch.where(answers[:, 2] == UNIT_FIELD, 0, torch.where(answers[:, 2] == AUGMENT_FIELD, 2, 1))
        out = []
        for k in range(3):
            a = answers[kind == k]
            out.append((self.answer[k](seen[a[:, 0], a[:, 1]]) @ table[k].T + self.often[k], a[:, 3]))
        return out


def _batch(examples: list[dict], rng, device, share: float = SHARE) -> tuple[dict, torch.Tensor]:
    longest = max(len(e["tok"]) for e in examples)
    tok, pad = np.zeros((len(examples), longest, 7), np.int64), np.ones((len(examples), longest), bool)
    answers = []
    for i, e in enumerate(examples):
        hidden, a = hide(e["tok"], rng, share)
        tok[i, :len(hidden)], pad[i, :len(hidden)] = hidden, False
        answers.append(np.column_stack([np.full(len(a), i), a]))
    b = {"state": np.stack([e["state"] for e in examples]), "tok": tok, "tok_pad": pad}
    return {k: torch.from_numpy(v).to(device) for k, v in b.items()}, torch.from_numpy(np.concatenate(answers).astype(np.int64)).to(device)


def _loss(parts) -> tuple[torch.Tensor, int]:
    return sum(nn.functional.cross_entropy(s, y, reduction="sum") for s, y in parts), sum(len(y) for _, y in parts)


@torch.no_grad()
def check(model, examples: list[dict], device: str, batch: int = 512) -> dict:
    """On the same hidden things every time: the mean loss, and the share filled in right, in all and per kind."""
    model.eval()
    rng, loss, n, right, of = np.random.default_rng(0), 0.0, 0, np.zeros(3), np.zeros(3)
    for i in range(0, len(examples), batch):
        parts = model(*_batch(examples[i:i + batch], rng, device))
        part, k = _loss(parts)
        loss, n = loss + part.item(), n + k
        right += [(s.argmax(-1) == y).sum().item() for s, y in parts]
        of += [len(y) for _, y in parts]
    return {"val_loss": loss / max(1, n), "right": float(right.sum() / max(1, of.sum())),
            **{k: float(r / max(1, o)) for k, r, o in zip(("units", "items", "augments"), right, of)}}


def pretrain(model: FillIn, train: list[dict], val: list[dict], epochs: int = 5, batch: int = 512, lr: float = 3e-4, device: str = "cuda",
             seed: int = 0, log=None, share: float = 0.5, no_augments: float = 0.8) -> FillIn:
    """Other things are hidden in every epoch; warm-up, then a cosine to 0. Keeps the epoch with the lowest validation loss (model.best).

    The defaults are the best of ten settings tried on 129 games (2026-12-26): validation loss 3.26, against 3.44 with share 0.2,
    lr 1e-3 and every augment in, where it rose again after half an epoch. A game's screens are near copies of each other."""
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * math.ceil(len(train) / batch)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, max(1, total // 20)))
    rng, best = np.random.default_rng(seed), None
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(train))
        for i in range(0, len(order), batch):
            some = [{**train[j], "tok": without_augments(train[j]["tok"], rng, no_augments)} for j in order[i:i + batch]]
            loss, n = _loss(model(*_batch(some, rng, device, share)))
            opt.zero_grad(set_to_none=True)
            (loss / n).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
        now = {"epoch": epoch + 1, **check(model, val, device)}
        if log:
            log(f"    epoch {epoch + 1}: val loss {now['val_loss']:.3f}, filled in right {now['right']:.3f}")
        if best is None or now["val_loss"] < best["val_loss"]:
            best, kept = now, copy.deepcopy(model.state_dict())
    model.load_state_dict(kept)
    model.best = best
    return model


def encoder_of(model: FillIn) -> dict:
    """The weights the next-action model takes over: load_state_dict(encoder_of(model), strict=False)."""
    return {k: v.detach().cpu().clone() for k, v in model.base.state_dict().items() if k.startswith(ENCODER)}
