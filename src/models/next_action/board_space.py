"""
How alike two boards, or two whole states, are (docs/superpowers/specs/2026-12-28-round-judge-design.md).

Without training: exact_distance (same champion and star, counted) and paired_distance (each unit with its likest one on the other board).
Learnt: Space turns a state into 64 numbers for the board and 64 for everything collected; alike = a large dot product. Trained by
filling in hidden parts and by telling which states are from neighbouring rounds of one game.
"""

from __future__ import annotations

import copy
import math
from collections import Counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from src.models.next_action.examples import AUGMENT, BENCH, BOARD, ITEM, SHOP, _named
from src.models.next_action.models import Names
from src.models.next_action.training import lr_factor

OTHERS = 7
NUMBERS = ("gold", "level", "xp", "hp", "streak", "stage", "round", *(f"other_{i}" for i in range(1, OTHERS + 1)))
CAN_LEAVE = ("hp", "others", "shop", "hex", "augments")
UNIT, STAR, ITEMS, AUG, HEX = 1, 2, (3, 4, 5), 6, 7                # columns of a token; 0 = its group
NEAR = 2                                                            # rounds apart that still count as the same comp
STAR_STEP, ITEMS_WEIGHT, STRANGER = 0.25, 0.2, 0.7                  # paired_distance: a star more or less, all items other, a champion with the same traits


def _count(board) -> Counter:
    return Counter((u["name"], int(u.get("star") or 1)) for u in _named(board))


def exact_distance(a: list[dict], b: list[dict], game=None) -> float:
    """0 = the same champions at the same stars, 1 = none in common."""
    x, y = _count(a), _count(b)
    n = sum(x.values()) + sum(y.values())
    return 1 - 2 * sum((x & y).values()) / n if n else 0.0


def _unlike(u: dict, v: dict, game) -> float:
    if u["name"] != v["name"]:
        s, t = set(game.traits_of(u["name"])), set(game.traits_of(v["name"]))
        return 1 - (1 - STRANGER) * len(s & t) / max(1, len(s | t))
    i, j = (Counter(x for x in w.get("items") or [] if x) for w in (u, v))
    n = max(sum(i.values()), sum(j.values()))
    return min(STAR_STEP * abs(int(u.get("star") or 1) - int(v.get("star") or 1)) + (ITEMS_WEIGHT * (1 - sum((i & j).values()) / n) if n else 0), STRANGER)


def paired_distance(a: list[dict], b: list[dict], game) -> float:
    """Every unit with the one most like it on the other board, the cheapest way over all; a unit left alone counts 1."""
    a, b = _named(a), _named(b)
    if not a or not b:
        return float(bool(a) != bool(b))
    cost = np.array([[_unlike(u, v, game) for v in b] for u in a])
    r, c = linear_sum_assignment(cost)
    return math.fsum([*cost[r, c], abs(len(a) - len(b))]) / max(len(a), len(b))


def view(row: dict, enc, without: tuple = ()) -> dict:
    """{"tok": (n, 8) group, champion, star, 3 items, augment, hex; "num", "has": NUMBERS and which of them are known}. without: what to leave out."""
    if set(without) - set(CAN_LEAVE):
        raise ValueError(f"{sorted(set(without) - set(CAN_LEAVE))} can't be left out, only {CAN_LEAVE}")
    row = {**row, **{k: [] for f, k in (("shop", "shop_slots"), ("augments", "augments"), ("others", "other_hp")) if f in without}}
    board, bench = _named(row.get("board")), _named(row.get("bench"))
    tok = enc._tokens(row, board, bench)
    at = np.zeros((len(tok), 1), np.int16)
    if "hex" not in without:
        for i, u in enumerate(board):
            at[i] = 1 + 7 * u["hex"][0] + u["hex"][1] if u.get("hex") else 0
    known = {"gold": (row.get("gold"), 100), "level": (row.get("level"), 10), "hp": (None if "hp" in without else row.get("hp"), 100),
             "streak": (None if row.get("streak") is None else float(np.clip(row["streak"], -15, 15)), 6), "stage": (row.get("stage"), 7), "round": (row.get("round_num"), 7)}
    if row.get("xp_needed"):
        known["xp"] = (min((row.get("xp_current") or 0) / row["xp_needed"], 1), 1)
    for i, h in enumerate(sorted((h for h in row.get("other_hp") or [] if h is not None), reverse=True)[:OTHERS]):
        known[f"other_{i + 1}"] = (h, 100)
    num = [known.get(n, (None, 1)) for n in NUMBERS]
    return {"tok": np.concatenate([tok, at], 1), "num": np.array([(v or 0) / by for v, by in num], np.float32), "has": np.array([v is not None for v, _ in num])}


def hide(v: dict, rng, share: float) -> tuple[dict, np.ndarray, np.ndarray]:
    """The view with parts of it hidden, and what stood there: IDs as (token, column, ID), numbers as (which, value). Shop cards and hexes are never asked for."""
    tok, group = v["tok"], v["tok"][:, 0]
    can = np.zeros(tok.shape, bool)
    units = np.isin(group, (BOARD, BENCH))
    can[units, UNIT:ITEMS[-1] + 1] = True
    can[group == ITEM, ITEMS[0]] = True
    can[group == AUGMENT, AUG] = True
    gone = can & (tok > 0) & (rng.random(tok.shape) < share)
    known = v["has"] & (rng.random(len(v["has"])) < share)
    at, n = np.argwhere(gone), np.flatnonzero(known)
    return ({"tok": np.where(gone, 0, tok), "num": np.where(known, 0, v["num"]).astype(np.float32), "has": v["has"] & ~known},
            np.column_stack([at, tok[gone]]).astype(np.int64), np.column_stack([n, v["num"][n]]).astype(np.float32))


def _no_giveaway(v: dict, rng, share: float) -> dict:
    """On `share` of the calls without augments and the others' HP: they alone say which game it is."""
    if rng.random() >= share:
        return v
    others = np.array([n.startswith("other_") for n in NUMBERS])
    return {**v, "tok": v["tok"][v["tok"][:, 0] != AUGMENT], "has": v["has"] & ~others, "num": np.where(others, 0, v["num"]).astype(np.float32)}


def partners(at: list[tuple]) -> list[list[int]]:
    """at: (game, number of the round in it). Per state those of the same game up to NEAR rounds away."""
    by: dict = {}
    for i, (g, r) in enumerate(at):
        by.setdefault(g, []).append((r, i))
    return [[j for q, j in by[g] if j != i and 0 < abs(q - r) <= NEAR] for i, (g, r) in enumerate(at)]


def _collate(views: list[dict], device) -> dict:
    n = max(1, max(len(v["tok"]) for v in views))
    tok, pad = np.zeros((len(views), n, 8), np.int64), np.ones((len(views), n), bool)
    for i, v in enumerate(views):
        tok[i, :len(v["tok"])], pad[i, :len(v["tok"])] = v["tok"], False
    out = {"tok": tok, "tok_pad": pad, "num": np.stack([v["num"] for v in views]), "has": np.stack([v["has"] for v in views])}
    return {k: torch.from_numpy(x).to(device) for k, x in out.items()}


class Space(nn.Module):
    """A transformer over units, items, augments, shop cards and one token per number. The first token gathers everything."""

    def __init__(self, enc, width: int = 128, heads: int = 8, layers: int = 3, drop: float = 0.1, out: int = 64, rebuild: bool = False):
        """rebuild: with the parts that read a board back from its numbers (board_edits.Lessons); where units stand then doesn't count for the board."""
        super().__init__()
        self.numbers = len(NUMBERS)
        self.names, self.hex = Names(enc, width), nn.Embedding(29, width, padding_idx=0)
        self.first, self.which, self.value = nn.Embedding(2, width), nn.Embedding(len(NUMBERS), width), nn.Parameter(torch.empty(len(NUMBERS), width))
        for w in (self.hex.weight, self.first.weight, self.which.weight, self.value):
            nn.init.normal_(w, std=width ** -0.5)
        nn.init.zeros_(self.hex.weight[0])
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, drop, "gelu", batch_first=True, norm_first=True)
        self.look, self.norm = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False), nn.LayerNorm(width)
        self.out = nn.ModuleList(nn.Linear(width, out) for _ in range(2))                       # board, state
        self.answer = nn.ModuleList(nn.Linear(width, n) for n in (len(enc.units), 5, len(enc.items), len(enc.augments), len(NUMBERS)))
        self.sharp = nn.Parameter(torch.tensor(math.log(10.0)))
        self.back = None
        if rebuild:
            champions, wide = max(enc.units.values()) + 1, 2 * width
            self.back = nn.ModuleDict({"open": nn.Sequential(nn.Linear(out, wide), nn.GELU()), "there": nn.Linear(wide, 2 * champions), "who": nn.Linear(width, wide),
                                       "star": nn.Sequential(nn.GELU(), nn.Linear(wide, 5)), "held": nn.Sequential(nn.GELU(), nn.Linear(wide, max(enc.items.values()) + 1))})

    def encode(self, b, board: bool):
        """What each token knows after looking around. board: only the units on the board are there."""
        tok, pad = b["tok"], b["tok_pad"]
        n, size = len(tok), len(NUMBERS)
        no_number = torch.ones(n, size, dtype=torch.bool, device=tok.device) if board else ~b["has"]
        if board:
            pad = pad | (tok[..., 0] != BOARD)
            if self.back is not None:
                tok = torch.cat([tok[..., :HEX], torch.zeros_like(tok[..., HEX:])], -1)
        x = torch.cat([self.first.weight[int(not board)].expand(n, 1, -1), self.which.weight + b["num"][..., None] * self.value, self.names.tokens(tok) + self.hex(tok[..., HEX])], 1)
        return self.norm(self.look(x, src_key_padding_mask=torch.cat([torch.zeros_like(no_number[:, :1]), no_number, pad], 1)))

    def vector(self, seen, board: bool):
        return nn.functional.normalize(self.out[int(not board)](seen[:, 0]), dim=-1)

    def rebuilt(self, vector, at, champion):
        """From board vectors: (board, 1st / 2nd copy, champion) is there, and for the units (board `at`, champion) their star and items."""
        opened = self.back["open"](vector * vector.shape[-1] ** 0.5)
        unit = opened[at] + self.back["who"](self.names.units(champion))
        return self.back["there"](opened).view(len(vector), 2, -1), self.back["star"](unit), self.back["held"](unit)

    def fill(self, seen, ids, nums):
        """The summed loss of the hidden IDs (example, token, column, ID) and numbers (example, which, value), and how many there were."""
        kinds = ((0, ids[:, 2] == UNIT), (1, ids[:, 2] == STAR), (2, (ids[:, 2] >= ITEMS[0]) & (ids[:, 2] <= ITEMS[-1])), (3, ids[:, 2] == AUG))
        loss = seen.sum() * 0
        for k, mine in kinds:
            a = ids[mine]
            y = a[:, 3].clamp(max=4) if k == 1 else a[:, 3]
            loss = loss + nn.functional.cross_entropy(self.answer[k](seen[a[:, 0], 1 + len(NUMBERS) + a[:, 1]]), y, reduction="sum")
        which = nums[:, 1].long()
        got = self.answer[4](seen[nums[:, 0].long(), 0])[torch.arange(len(nums), device=seen.device), which]
        return loss + nn.functional.smooth_l1_loss(got, nums[:, 2], beta=0.1, reduction="sum"), len(ids) + len(nums)


@torch.no_grad()
def vectors(model: Space, views: list[dict], batch: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """(board, state) vectors of length 1, one row per view."""
    model.eval()
    device, out = next(model.parameters()).device, ([], [])
    for i in range(0, len(views), batch):
        b = _collate(views[i:i + batch], device)
        for k, board in enumerate((True, False)):
            out[k].append(model.vector(model.encode(b, board), board).float().cpu().numpy())
    return np.concatenate(out[0]), np.concatenate(out[1])


def _losses(model: Space, pairs: list[tuple[dict, dict]], rng, device, share: float, giveaway: float, board_weight: float = 1.0):
    """(fill-in loss, neighbour loss, share of states that find their neighbour first) of pairs of neighbouring states."""
    both = [p[0] for p in pairs] + [p[1] for p in pairs]
    ids, nums, hidden = [], [], []
    for i, v in enumerate(both):
        h, a, n = hide(_no_giveaway(v, rng, giveaway), rng, share)
        hidden.append(h)
        ids.append(np.column_stack([np.full(len(a), i), a]))
        nums.append(np.column_stack([np.full(len(n), i), n]))
    ids, nums = torch.from_numpy(np.concatenate(ids).astype(np.int64)).to(device), torch.from_numpy(np.concatenate(nums).astype(np.float32)).to(device)
    seen = model.encode(_collate(hidden, device), False)
    loss, n = model.fill(seen, ids, nums)
    names = {g: i for i, g in enumerate(dict.fromkeys(v["game"] for v in both))}
    game = torch.tensor([names[v["game"]] for v in both], device=device)
    me = torch.arange(len(both), device=device)
    right = (me + len(pairs)) % len(both)
    other = (game[:, None] == game[None]) & (right[:, None] != me[None])                         # neither itself nor other rounds of its game are wrong answers
    near, found = 0, []
    for v, weight in ((model.vector(model.encode(_collate(both, device), True), True), board_weight), (model.vector(seen, False), 1.0)):
        s = (v @ v.T * model.sharp.exp().clamp(max=50)).masked_fill(other, -1e4)
        near = near + weight * nn.functional.cross_entropy(s, right) / 2
        found.append((s.argmax(1) == right).float().mean().item())
    return loss / max(1, n), near, found


def _pairs(views: list[dict], near: list[list[int]], order, rng) -> list[tuple[dict, dict]]:
    return [(views[i], views[near[i][rng.integers(len(near[i]))]]) for i in order if near[i]]


def learn(model: Space, train: list[dict], val: list[dict], epochs: int = 20, batch: int = 256, lr: float = 1e-3, device: str = "cuda", seed: int = 0,
          share: float = 0.3, giveaway: float = 0.8, log=None, board_weight: float = 1.0, lessons=None) -> Space:
    """
    train / val: views with "game" and "at" (the round's number in its game). Keeps the epoch with the lowest validation loss (model.best).
    board_weight: of telling neighbouring rounds by the board. lessons(model, views, rng, device): one more loss (board_edits.Lessons).
    """
    model = model.to(device)
    near, near_val = (partners([(v["game"], v["at"]) for v in x]) for x in (train, val))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * math.ceil(sum(map(bool, near)) / batch)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, max(1, total // 20)))
    rng, best = np.random.default_rng(seed), None
    for epoch in range(epochs):
        model.train()
        pairs = _pairs(train, near, rng.permutation(len(train)), rng)
        for i in range(0, len(pairs), batch):
            fill, together, _ = _losses(model, pairs[i:i + batch], rng, device, share, giveaway, board_weight)
            loss = fill + together
            if lessons:
                loss = loss + lessons(model, [a for a, _ in pairs[i:i + batch]], rng, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
        now = {"epoch": epoch + 1, **check(model, val, near_val, device, batch, share, giveaway, board_weight, lessons)}
        if log:
            log(f"epoch {epoch + 1}: val loss {now['val_loss']:.3f} (fill in {now['fill']:.3f}), neighbour found first by board {now['board_found']:.3f}, state {now['state_found']:.3f}" + (f", lessons {now['lessons']:.3f}" if lessons else ""))
        if best is None or now["val_loss"] < best["val_loss"]:
            best, kept = now, copy.deepcopy(model.state_dict())
    model.load_state_dict(kept)
    model.best = best
    return model


@torch.no_grad()
def check(model: Space, views: list[dict], near: list[list[int]], device, batch: int, share: float, giveaway: float, board_weight: float = 1.0, lessons=None) -> dict:
    """The same pairs and hidden parts every time."""
    model.eval()
    rng = np.random.default_rng(0)
    pairs, got, size = _pairs(views, near, rng.permutation(len(views)), rng), [], []
    for i in range(0, len(pairs), batch):
        some = pairs[i:i + batch]
        fill, together, found = _losses(model, some, rng, device, share, giveaway, board_weight)
        more = lessons(model, [a for a, _ in some], rng, device).item() if lessons else 0.0
        got.append([(fill + together).item() + more, fill.item(), *found, more])
        size.append(len(some))
    return dict(zip(("val_loss", "fill", "board_found", "state_found", "lessons"), map(float, np.average(got, axis=0, weights=size))))
