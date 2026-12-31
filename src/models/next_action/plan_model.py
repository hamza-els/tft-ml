"""
The network behind plan.py: one look at the state, and for every unit, card and item the chance of each place it may end up
at, how often XP is bought, and how the stretch ends. Same encoder as models.Transformer.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch
from torch import nn

from src.models.next_action.free_run import MOST
from src.models.next_action.models import Transformer
from src.models.next_action.plan import BENCH, BOARD, CHOICE, GONE, LEFT, MOST_XP, PAIR, REROLL, SHOP, Tracked, carry_out, look

NO = -1e4                       # score of what can't be
AGAIN = 4                       # looks at one shop


def collate_plans(batch: list[dict], device="cpu") -> dict[str, torch.Tensor]:
    """Padded to one size. Items and what they can go on: (items, units and cards); `item_at` = the item's token."""
    B, T = len(batch), max(1, max(len(e["tok"]) for e in batch))
    I, U = max(1, max(e["pair"].shape[0] for e in batch)), max(1, max(e["pair"].shape[1] for e in batch))
    out = {"state": np.stack([e["state"] for e in batch]), "tok": np.zeros((B, T, 7), np.int64), "tok_pad": np.ones((B, T), bool),
           "feat": np.zeros((B, T, batch[0]["feat"].shape[1] * batch[0]["feat"].shape[2]), np.float32), "pair": np.zeros((B, I, U, len(PAIR)), np.float32),
           "item_at": np.zeros((B, I), np.int64), "item_pad": np.ones((B, I), bool), "on_pad": np.ones((B, U), bool)}
    marked = "place" in batch[0]
    if marked:
        out.update(place=np.full((B, T), -1, np.int64), to=np.full((B, I), -1, np.int64), xp=np.array([e["xp"] for e in batch], np.int64),
                   finish=np.array([e["finish"] for e in batch], np.int64))
    for b, e in enumerate(batch):
        n, (i, u) = len(e["tok"]), e["pair"].shape[:2]
        out["tok"][b, :n], out["tok_pad"][b, :n], out["feat"][b, :n] = e["tok"], False, e["feat"].reshape(n, -1)
        out["pair"][b, :i, :u], out["item_at"][b, :i], out["item_pad"][b, :i], out["on_pad"][b, :u] = e["pair"], np.arange(u, u + i), False, False
        if marked:
            out["place"][b, :n], out["to"][b, :i] = e["place"], e["to"]
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in out.items()}


class PlanModel(nn.Module):
    def __init__(self, enc, width: int = 256, heads: int = 16, layers: int = 4, drop: float = 0.2):
        super().__init__()
        whole = Transformer(enc, width=width, heads=heads, layers=layers, drop=drop)
        self.names, self.state, self.screen, self.screen_norm = whole.names, whole.state, whole.screen, whole.screen_norm
        self.feat = nn.Linear(2 * len(enc.CAND), width)

        def head(n_in, n_out):
            return nn.Sequential(nn.LayerNorm(n_in), nn.Linear(n_in, 2 * width), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * width, n_out))
        self.place, self.xp, self.end, self.card = head(2 * width, 4), head(width, MOST_XP + 1), head(width, 2), head(2 * width, 1)
        self.item, self.on, self.stays = nn.Linear(2 * width, width), nn.Linear(2 * width, width), head(2 * width, 1)
        self.pair = nn.Sequential(nn.Linear(len(PAIR), 32), nn.GELU(), nn.Linear(32, 1))
        can = torch.zeros(CHOICE + 1, 4, dtype=torch.bool)
        for group, places in ((BOARD, (BOARD, BENCH, GONE)), (BENCH, (BOARD, BENCH, GONE)), (SHOP, (LEFT, BOARD, BENCH, GONE))):
            can[group, list(places)] = True
        self.register_buffer("can", can)

    def forward(self, b) -> dict[str, torch.Tensor]:
        """Log-probabilities: place (B, T, 4), to (B, I, 1 + U), xp, finish (B, 2 + T)."""
        state, tok, group = self.state(b["state"])[:, None], self.names.tokens(b["tok"]) + self.feat(b["feat"]), b["tok"][..., 0]
        pad = torch.cat([torch.zeros_like(b["tok_pad"][:, :1]), b["tok_pad"]], 1)
        seen = self.screen_norm(self.screen(torch.cat([state, tok], 1), src_key_padding_mask=pad))
        whole, each = seen[:, 0], torch.cat([seen[:, 1:], seen[:, :1].expand_as(seen[:, 1:])], -1)
        place = self.place(each).float().masked_fill(~self.can[group], NO)
        items = each.gather(1, b["item_at"][..., None].expand(-1, -1, each.shape[-1]))
        U = b["on_pad"].shape[1]
        on = torch.einsum("biw,buw->biu", self.item(items), self.on(each[:, :U])) / self.on.out_features ** 0.5 + self.pair(b["pair"]).squeeze(-1)
        to = torch.cat([self.stays(items).float(), on.float().masked_fill(b["on_pad"][:, None], NO)], -1)
        finish = torch.cat([self.end(whole).float(), self.card(each).squeeze(-1).float().masked_fill(group != CHOICE, NO)], -1)
        return {"place": place.log_softmax(-1), "to": to.log_softmax(-1), "xp": self.xp(whole).float().log_softmax(-1), "finish": finish.log_softmax(-1)}


PARTS = ("place", "to", "xp", "finish")


def parts_of_loss(got: dict, b: dict) -> torch.Tensor:
    """(examples, PARTS): minus the log of the probability of his end, by part."""
    def of(logp, target):
        return -(logp.gather(-1, target.clamp(min=0)[..., None]).squeeze(-1) * (target >= 0)).sum(-1)
    return torch.stack([of(got["place"], b["place"]), of(got["to"], b["to"]), of(got["xp"][:, None], b["xp"][:, None]), of(got["finish"][:, None], b["finish"][:, None])], 1)


def loss_of_plans(model, b) -> torch.Tensor:
    return parts_of_loss(model(b), b).sum(1).mean()


@torch.no_grad()
def surprise(model, examples: list[dict], batch: int = 512, parts: bool = False) -> np.ndarray:
    """Per example minus the log of the probability of his end; parts: by part."""
    model.eval()
    device = next(model.parameters()).device
    out = [parts_of_loss(model(b), b) for b in (collate_plans(examples[i:i + batch], device) for i in range(0, len(examples), batch))]
    got = torch.cat(out).cpu().numpy()
    return got if parts else got.sum(1)


@torch.no_grad()
def plans_of(model, seen: list[dict], batch: int = 512) -> list[dict]:
    """For states (plan.look) the plans as plan.carry_out wants them."""
    model.eval()
    device, out = next(model.parameters()).device, []
    for i in range(0, len(seen), batch):
        part = seen[i:i + batch]
        got = {k: v.cpu().numpy() for k, v in model(collate_plans(part, device)).items()}
        for j, s in enumerate(part):
            n, (its, on) = len(s["tok"]), s["pair"].shape[:2]
            out.append({"place": got["place"][j, :n], "to": got["to"][j, :its, :1 + on], "xp": got["xp"][j], "finish": got["finish"][j, :2 + n]})
    return out


def play_on(running: list[dict], model, enc, one_stretch: bool = False, most: int = MOST) -> list[dict]:
    """
    Plays every {"round": Tracked, "keys", "capped"} on, to the end of its round or (one_stretch) up to what ends its stretch, which is
    then in "finish" and not done. The model looks again after its moves until it changes nothing, at most AGAIN times a shop.
    """
    for o in running:
        o["looks"] = 0
    while True:
        open_ = [o for o in running if not o["round"].over and "finish" not in o]
        if not open_:
            return running
        seen = [look(o["round"], enc, o["keys"]) for o in open_]
        for o, s, plan in zip(open_, seen, plans_of(model, seen)):
            r = o["round"]
            moves = carry_out(r, s, plan) if o["looks"] < AGAIN else []
            o["keys"] += moves
            o["looks"] += 1
            if moves and len(o["keys"]) < most:
                continue
            key = ("end",)
            for at in np.argsort(-plan["finish"]) if len(o["keys"]) < most else ():
                key = ("end",) if at == 0 else ("reroll",) if at == REROLL else ("pick", s["refs"][at - 2][1]) if s["refs"][at - 2] and s["refs"][at - 2][0] == "choice" else None
                if key and r._possible(key):
                    break
            o["capped"] |= len(o["keys"]) >= most
            if one_stretch:
                o["finish"] = key
                continue
            r.do(key)
            o["keys"].append(key)
            o["looks"] = 0


def play_plans(rounds: list[dict], model, enc, game, most: int = MOST, more: dict | None = None) -> list[dict]:
    """Every round played from its start, as free_run.play."""
    return play_on([{"round": Tracked(r["start"], game, replace(r["world"], more=more or {}, seed=i)), "keys": [], "capped": False}
                    for i, r in enumerate(rounds)], model, enc, most=most)
