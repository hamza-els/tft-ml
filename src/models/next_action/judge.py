"""
The judge: of many ends of a round, which is most like what the player would have made of its start?
(docs/superpowers/specs/2026-12-28-round-judge-design.md, "The judge")

Trained contrastively: his real end against ends the next-action model reached from the same start, drawn by chance. Ends close to
his get part of the credit. The score then tends to log(his chance / that model's chance) of an end, so an end drawn n times counts n times.
"""

from __future__ import annotations

import copy
import math
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.models.next_action.board_edits import board_tokens
from src.models.next_action.board_space import ITEMS, Space, paired_distance, view
from src.models.next_action.free_run import play
from src.models.next_action.models import Transformer
from src.models.next_action.replay import replay
from src.models.next_action.simulator import Round
from src.models.next_action.training import lr_factor
from src.models.next_action.whole_rounds import counts, pooled

KINDS = ("change", "cross", "dot", "end")                           # start, end and what differs; reads both together; two vectors; the control that never sees the start
GONE, CAME = 1, 2                                                   # last column of a change
LEFT_OUT = ("hp", "others", "shop", "hex", "augments")              # of an end: what only the recording knows, or differs by how it was made
TAU = 0.1                                                           # one unit other than his: about a quarter of the credit
PAIRED, LEARNT = 0.885, 0.931                                       # the two board distances between unrelated late boards
UNITS, GOLD = 0.5, 0.01                                             # weight of board + bench together, and of a gold more or less
HIS, LIKELIEST, DRAWN = 0, 1, 2                                     # places in a round's ends; from DRAWN on by chance


def start_view(row: dict, enc) -> dict:
    v = enc.view(row, [("end",)], [])
    return {"state": v["state"].astype(np.float32), "tok": v["tok"]}


def end_view(row: dict, plain) -> dict:
    return view(row, plain, LEFT_OUT)


def changes(begin: dict, end: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    What differs between two views (end_view): tokens (n, 9) that are only in the first, GONE, or only in the second, CAME, and the numbers' differences.
    A unit that got a star, an item or another place is gone as it was and come as it is.
    """
    rows = []
    for v in (begin, end):
        tok = v["tok"].copy()
        tok[:, list(ITEMS)] = -np.sort(-tok[:, list(ITEMS)], 1)
        rows.append(Counter(map(tuple, tok.tolist())))
    out = [(*t, GONE) for t in (rows[0] - rows[1]).elements()] + [(*t, CAME) for t in (rows[1] - rows[0]).elements()]
    return np.array(out, np.int16).reshape(-1, 9), np.where(begin["has"] & end["has"], end["num"] - begin["num"], 0).astype(np.float32)


def groups_of(ends: list[dict]) -> np.ndarray:
    """Equal ends get the same number, whatever the order of units and items."""
    seen: dict = {}
    out = []
    for v in ends:
        tok = v["tok"].copy()
        tok[:, list(ITEMS)] = np.sort(tok[:, list(ITEMS)], 1)
        out.append(seen.setdefault((tuple(sorted(map(tuple, tok.tolist()))), v["num"].tobytes(), v["has"].tobytes()), len(seen)))
    return np.array(out)


def ends_of(rounds: list[dict], scores, enc, plain, game, plays: int, more: dict, draw, luck: int) -> list[dict]:
    """
    Per round its start and its ends: his, the likeliest play's, and `plays` drawn by chance. counts: whole_rounds.counts per end.
    apart: how far each is from his without the learnt part. luck: number of the first round, decides the shops past his last.
    """
    n = plays + 1
    likeliest = play(rounds, scores, enc, game, more=more, luck=list(range(luck, luck + len(rounds))))
    drawn = play([r for r in rounds for _ in range(plays)], scores, enc, game, more=more, draw=draw, luck=[luck + i // plays for i in range(len(rounds) * plays)], share=True)
    out = []
    for i, r in enumerate(rounds):
        ran = [{"round": replay(r, game, until=float("inf"))[0]}, likeliest[i], *drawn[i * plays:(i + 1) * plays]]
        rows = [o["round"].row for o in ran]
        both = [x["board"] + x["bench"] for x in rows]
        apart = [paired_distance(rows[0]["board"], x["board"], game) / PAIRED / 2 + UNITS * paired_distance(both[0], b, game) + GOLD * abs(x["gold"] - rows[0]["gold"])
                 for x, b in zip(rows, both)]
        out.append({"game": r["game"], "round": r["round"], "start": start_view(Round(r["start"], game, r["world"]).row, enc), "begin": end_view(Round(r["start"], game, r["world"]).row, plain), "ends": [end_view(x, plain) for x in rows],
                    "boards": [board_tokens(x, plain) for x in rows], "apart": np.array(apart), "counts": np.array([counts(r, o) for o in ran]),
                    "keys": [o["keys"] for o in ran[1:]]})
        assert len(rows) == n + 1
    return out


def boards_apart(rounds: list[dict], tries: list[list[dict]], distance, plain, game) -> np.ndarray:
    """
    (rounds, tries): how far each try's board ends from his (whole_rounds.with_goal), 0 = the same units, about 1 = an unrelated board.
    Half is pairing up the units, half the learnt distance (board_checks.by_model). Equal boards of a round are measured once.
    """
    out, asked = np.zeros((len(rounds), len(tries[0]))), {}
    for i, (r, played) in enumerate(zip(rounds, tries)):
        his, mine = {"board": r["goal"]["board"], "bench": []}, board_tokens({"board": r["goal"]["board"], "bench": []}, plain)
        for k, o in enumerate(played):
            tok = board_tokens({"board": o["round"].row["board"], "bench": []}, plain)
            key = (i, *sorted(map(tuple, tok.tolist())))
            if key in asked:
                asked[key][0].append((i, k))
            else:
                asked[key] = ([(i, k)], mine, tok, paired_distance(his["board"], o["round"].row["board"], game) / PAIRED / 2)
    both = [v for v in asked.values() if len(v[1]) and len(v[2]) and v[3] > 0]
    learnt = {id(v): max(0.0, float(d)) / LEARNT / 2 for v, d in zip(both, distance([v[1] for v in both], [v[2] for v in both]))} if both else {}
    for v in asked.values():
        for at in v[0]:
            out[at] = v[3] + learnt.get(id(v), 0.5 * (len(v[1]) != len(v[2]) and not (len(v[1]) and len(v[2]))))
    return out


def add_learnt(data: list[dict], distance) -> None:
    """The learnt half of the board distance (board_checks.by_model); an empty board is as far as an unrelated one."""
    a, b, at = [], [], []
    for i, r in enumerate(data):
        for k, t in enumerate(r["boards"]):
            if len(t) and len(r["boards"][HIS]):
                a.append(r["boards"][HIS])
                b.append(t)
                at.append((i, k))
            elif len(t) != len(r["boards"][HIS]):
                r["apart"][k] += 0.5
    for (i, k), d in zip(at, distance(a, b)):
        data[i]["apart"][k] += max(0.0, float(d)) / LEARNT / 2


class Judge(nn.Module):
    def __init__(self, enc, plain, kind: str, width: int = 256, layers: int = 4, end_width: int = 128, end_layers: int = 3, drop: float = 0.2):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"judge {kind!r}, not one of {KINDS}")
        self.kind = kind
        self.end = Space(plain, width=end_width, heads=end_width // 16, layers=end_layers, drop=drop)
        self.start = Transformer(enc, width=width, heads=width // 16, layers=layers, drop=drop) if kind != "end" else None
        if kind == "cross":
            self.up = nn.Linear(end_width, width)
            layer = nn.TransformerDecoderLayer(width, width // 16, 2 * width, drop, "gelu", batch_first=True, norm_first=True)
            self.both = nn.TransformerDecoder(layer, 2, nn.LayerNorm(width))
            self.out = nn.Linear(width, 1)
        elif kind == "change":
            self.up, self.sign, self.by = nn.Linear(end_width, width), nn.Embedding(3, width), nn.Linear(self.end.numbers, width)
            nn.init.normal_(self.sign.weight, std=width ** -0.5)
            layer = nn.TransformerDecoderLayer(width, width // 16, 2 * width, drop, "gelu", batch_first=True, norm_first=True)
            self.both = nn.TransformerDecoder(layer, 2, nn.LayerNorm(width))
            self.out = nn.Linear(width, 1)
        elif kind == "dot":
            self.a, self.b = nn.Linear(width, 128), nn.Linear(end_width, 128)
        else:
            self.out = nn.Sequential(nn.Linear(end_width, end_width), nn.GELU(), nn.Dropout(drop), nn.Linear(end_width, 1))

    def fresh(self) -> list:
        """The parts that don't start from trained weights."""
        return [p for n, p in self.named_parameters() if n.split(".")[0] not in ("start", "end")]

    def forward(self, b) -> torch.Tensor:
        """(rounds, ends) scores."""
        n, k = b["has"].shape[:2]
        flat = {x: b[x].flatten(0, 1) for x in ("num", "has")} | {"tok": b["end_tok"].flatten(0, 1), "tok_pad": b["end_pad"].flatten(0, 1)}
        seen = self.end.encode(flat, False)
        if self.kind == "end":
            return self.out(seen[:, 0]).view(n, k)
        start, pad = self.start.encode({"state": b["state"], "tok": b["tok"], "tok_pad": b["tok_pad"]})
        if self.kind == "dot":
            return torch.einsum("nd,nkd->nk", self.a(start[:, 0]), self.b(seen[:, 0]).view(n, k, -1)) / 128 ** 0.5
        if self.kind == "change":                                   # the first token knows the whole end and the numbers, the others are the changes
            tok = b["ch_tok"].flatten(0, 1)
            x = torch.cat([(self.up(seen[:, 0]) + self.by(b["ch_num"].flatten(0, 1)))[:, None], self.start.names.tokens(tok) + self.sign(tok[..., 8])], 1)
            own = torch.cat([torch.zeros_like(flat["has"][:, :1]), b["ch_pad"].flatten(0, 1)], 1)
            got = self.both(x, start.repeat_interleave(k, 0), tgt_key_padding_mask=own, memory_key_padding_mask=pad.repeat_interleave(k, 0))
            return self.out(got[:, 0]).view(n, k)
        own = torch.cat([torch.zeros_like(flat["has"][:, :1]), ~flat["has"], flat["tok_pad"]], 1)
        got = self.both(self.up(seen), start.repeat_interleave(k, 0), tgt_key_padding_mask=own, memory_key_padding_mask=pad.repeat_interleave(k, 0))
        return self.out(got[:, 0]).view(n, k)


def _padded(rows: list[np.ndarray], width: int) -> tuple[np.ndarray, np.ndarray]:
    n = max(1, max(map(len, rows)))
    out, pad = np.zeros((len(rows), n, width), np.int64), np.ones((len(rows), n), bool)
    for i, r in enumerate(rows):
        out[i, :len(r)], pad[i, :len(r)] = r, False
    return out, pad


def pack(data: list[dict], device) -> dict[str, torch.Tensor]:
    """All rounds padded to one size, once, on the card."""
    k = len(data[0]["ends"])
    tok, pad = _padded([r["start"]["tok"] for r in data], 7)
    ends, end_pad = _padded([v["tok"] for r in data for v in r["ends"]], 8)
    out = {"state": np.stack([r["start"]["state"] for r in data]), "tok": tok, "tok_pad": pad, "end_tok": ends.reshape(len(data), k, -1, 8), "end_pad": end_pad.reshape(len(data), k, -1),
           "num": np.stack([[v["num"] for v in r["ends"]] for r in data]), "has": np.stack([[v["has"] for v in r["ends"]] for r in data]), "apart": np.stack([r["apart"] for r in data]).astype(np.float32)}
    if "begin" in data[0]:
        ch = [changes(r["begin"], v) for r in data for v in r["ends"]]
        tok, pad = _padded([t for t, _ in ch], 9)
        out |= {"ch_tok": tok.reshape(len(data), k, -1, 9), "ch_pad": pad.reshape(len(data), k, -1), "ch_num": np.stack([n for _, n in ch]).reshape(len(data), k, -1)}
    return {x: torch.from_numpy(v).to(device) for x, v in out.items()}


def soft_loss(s: torch.Tensor, apart: torch.Tensor) -> torch.Tensor:
    """Cross-entropy; his end and those near it share what is right."""
    return -((-apart / TAU).softmax(-1) * s.log_softmax(-1)).sum(-1).mean()


@torch.no_grad()
def _all_scores(model: Judge, packed: dict, batch: int = 64) -> torch.Tensor:
    model.eval()
    return torch.cat([model({x: v[i:i + batch] for x, v in packed.items()}).float() for i in range(0, len(packed["tok"]), batch)])


def scores(model: Judge, data: list[dict]) -> list[np.ndarray]:
    return list(_all_scores(model, pack(data, next(model.parameters()).device)).cpu().numpy())


def _asked(data: list[dict]) -> list[int]:
    """The ends the loss is about: the likeliest play wasn't drawn by chance."""
    k = len(data[0]["ends"])
    return [i for i in range(k) if i != LIKELIEST or "keys" not in data[0]]


def learn(model: Judge, train: list[dict], val: list[dict], epochs: int = 20, batch: int = 64, lr: float = 5e-4, slow: float = 0.2, device: str = "cuda", seed: int = 0, log=None) -> Judge:
    """slow: the parts with trained weights learn that much slower. Keeps the epoch with the lowest validation loss (model.best)."""
    model = model.to(device)
    X, V, mine, his = pack(train, device), pack(val, device), _asked(train), _asked(val)
    new = {id(p) for p in model.fresh()}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) in new], "lr": lr}, {"params": [p for p in model.parameters() if id(p) not in new], "lr": lr * slow}], weight_decay=0.01)
    total = epochs * math.ceil(len(train) / batch)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, max(1, total // 20)))
    rng, best = np.random.default_rng(seed), None
    for epoch in range(epochs):
        model.train()
        order, lost = torch.from_numpy(rng.permutation(len(train))).to(device), []
        for i in range(0, len(train), batch):
            b = {x: v[order[i:i + batch]] for x, v in X.items()}
            b |= {x: b[x][:, mine] for x in ("end_tok", "end_pad", "num", "has", "apart", "ch_tok", "ch_pad", "ch_num") if x in b}
            with torch.autocast("cuda", enabled=str(device).startswith("cuda")):
                s = model(b)
            loss = soft_loss(s.float(), b["apart"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
            lost.append(loss.item())
        now = {"epoch": epoch + 1, "val_loss": soft_loss(_all_scores(model, V)[:, his], V["apart"][:, his]).item(), "train_loss": float(np.mean(lost))}
        if log:
            log(f"epoch {epoch + 1}: train {now['train_loss']:.4f}, val {now['val_loss']:.4f}")
        if best is None or now["val_loss"] < best["val_loss"]:
            best, kept = now, copy.deepcopy(model.state_dict())
    model.load_state_dict(kept)
    model.best = best
    return model


def picks(s: np.ndarray, groups: np.ndarray) -> int:
    """The end to go for: equal ends add up their chances, as the score is his chance over the drawing model's."""
    mass = {g: np.logaddexp.reduce(s[groups == g]) for g in set(groups.tolist())}
    return int(np.flatnonzero(groups == max(mass, key=mass.get))[0])


def ranks_first(s: np.ndarray, groups: np.ndarray) -> float:
    """Is his end (the first) at the top? Shared places count by their share; an end equal to his is his."""
    top = s >= s.max() - 1e-6
    return float((groups[top] == groups[HIS]).mean())


def chosen(data: list[dict], S: list[np.ndarray] | None) -> dict[str, np.ndarray]:
    """Per way of choosing, which end of each round it takes. Only plays are chosen from, never his own end."""
    out: dict = {"likeliest": [], "by chance": [], "most reached": [], "best there is": []}
    if S is not None:
        out |= {"judge": [], "judge, one end": []}
    for i, r in enumerate(data):
        g = groups_of(r["ends"])[DRAWN:]
        out["likeliest"].append(LIKELIEST)
        out["by chance"].append(DRAWN)
        out["most reached"].append(DRAWN + int(np.flatnonzero(g == Counter(g.tolist()).most_common(1)[0][0])[0]))
        out["best there is"].append(DRAWN + int(np.argmin(r["apart"][DRAWN:])))
        if S is not None:
            out["judge"].append(DRAWN + picks(S[i][DRAWN:], g))
            out["judge, one end"].append(DRAWN + int(np.argmax(S[i][DRAWN:])))
    return {k: np.array(v) for k, v in out.items()}


def outcome(data: list[dict], take: np.ndarray) -> dict[str, float]:
    """The pooled F1 of board, units and items, rounds he left alone that were left alone, gold over his, and boards exactly his."""
    c = np.stack([r["counts"][k] for r, k in zip(data, take)])
    board, units, items = pooled(c)
    alone, exact = c[:, 2] == 0, (c[:, 0] == c[:, 1]) & (c[:, 0] == c[:, 2])
    return {"board": float(board), "units": float(units), "items": float(items), "alone": float((c[alone, 1] == 0).mean()) if alone.any() else float("nan"),
            "exact, he changed": float(exact[~alone].mean()) if (~alone).any() else float("nan"), "gold": float(c[:, -1].mean())}
