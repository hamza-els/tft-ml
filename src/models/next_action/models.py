"""
Three models that score every choice of a state (examples.py): the higher, the likelier it is done next.

    linear       per kind of action a weighted sum of the choice's and the state's numbers
    mlp          a small network on the choice, the state and the average of what is on the screen
    transformer  units, shop, items and augments look at each other, then each choice looks at them
    transformer_past   the same, seeing the last actions of the round too
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.models.next_action.examples import KINDS, PAST

KINDS_OF_MODEL = ("linear", "mlp", "transformer", "transformer_past")
GROUPS = 7          # padding, board, bench, shop, item, augment, a past action
FIELDS = {"cand": np.float32, "target": np.float32, "cand_id": np.int64, "tok": np.int64, "past": np.int64}


def collate(batch: list[dict], device="cpu") -> dict[str, torch.Tensor]:
    """Examples padded to one size; cand_pad / tok_pad / past_pad are True where there is nothing."""
    out = {"state": torch.from_numpy(np.stack([e["state"] for e in batch]))}
    for name, dtype in FIELDS.items():
        n = max(1, max(len(e[name]) for e in batch))
        full = np.zeros((len(batch), n, *batch[0][name].shape[1:]), dtype)
        pad = np.ones((len(batch), n), bool)
        for i, e in enumerate(batch):
            full[i, :len(e[name])] = e[name]
            pad[i, :len(e[name])] = False
        out[name] = torch.from_numpy(full)
        if name != "target":
            out[{"cand": "cand_pad", "tok": "tok_pad", "past": "past_pad"}.get(name, name + "_pad")] = torch.from_numpy(pad)
    return {k: v.to(device, non_blocking=True) for k, v in out.items()}


class Names(nn.Module):
    """What the IDs mean, shared by the choices and what is on the screen."""

    def __init__(self, enc, width: int):
        super().__init__()
        self.unit = nn.Embedding(len(enc.units), width, padding_idx=0)
        self.item = nn.Embedding(len(enc.items), width, padding_idx=0)
        self.augment = nn.Embedding(len(enc.augments), width, padding_idx=0)
        self.kind = nn.Embedding(len(KINDS) + 1, width, padding_idx=0)
        self.group = nn.Embedding(GROUPS, width, padding_idx=0)
        self.star = nn.Embedding(5, width, padding_idx=0)
        traits = np.zeros((len(enc.units), len(enc.game.trait_names) + 1), np.float32)      # a champion is also his traits and cost
        order = {t: i for i, t in enumerate(sorted(enc.game.trait_names))}
        for name, i in enc.units.items():
            for t in enc.game.traits_of(name):
                if t in order:
                    traits[i, order[t]] = 1
            traits[i, -1] = enc.game.cost(name) / 5
        self.register_buffer("traits", torch.from_numpy(traits))
        self.of_traits = nn.Linear(traits.shape[1], width, bias=False)
        for table in (self.unit, self.item, self.augment, self.kind, self.group, self.star):      # small, or the names drown the numbers
            nn.init.normal_(table.weight, std=width ** -0.5)
            nn.init.zeros_(table.weight[0])

    def units(self, ids):
        return self.unit(ids) + self.of_traits(self.traits[ids])

    def action(self, ids):
        return self.kind(ids[..., 0]) + self.units(ids[..., 1]) + self.item(ids[..., 2]) + self.augment(ids[..., 3])

    def tokens(self, tok):
        return (self.group(tok[..., 0]) + self.units(tok[..., 1]) + self.star(tok[..., 2].clamp(0, 4))
                + self.item(tok[..., 3:6]).sum(-2) + self.augment(tok[..., 6]))


class Linear(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.cand = nn.Embedding(len(KINDS) + 1, len(enc.CAND))
        self.state = nn.Embedding(len(KINDS) + 1, len(enc.STATE) + 1)
        nn.init.zeros_(self.cand.weight)
        nn.init.zeros_(self.state.weight)

    def forward(self, b):
        kind = b["cand_id"][..., 0]
        state = torch.cat([b["state"], torch.ones_like(b["state"][:, :1])], 1)
        return (self.cand(kind) * b["cand"]).sum(-1) + (self.state(kind) * state[:, None]).sum(-1)


class Mlp(nn.Module):
    def __init__(self, enc, width: int = 32, hidden: int = 128, drop: float = 0.2):
        super().__init__()
        self.names = Names(enc, width)
        self.net = nn.Sequential(nn.Linear(width * (1 + GROUPS) + len(enc.CAND) + len(enc.STATE), hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, 1))

    def forward(self, b):
        tok = self.names.tokens(b["tok"])
        one = nn.functional.one_hot(b["tok"][..., 0], GROUPS).float() * ~b["tok_pad"][..., None]
        seen = torch.einsum("btw,btg->bgw", tok, one) / one.sum(1).clamp(min=1)[..., None]      # the average per group
        n = b["cand"].shape[1]
        about = torch.cat([seen.flatten(1), b["state"]], 1)[:, None].expand(-1, n, -1)
        return self.net(torch.cat([self.names.action(b["cand_id"]), b["cand"], about], -1)).squeeze(-1)


class Transformer(nn.Module):
    def __init__(self, enc, width: int = 64, heads: int = 4, layers: int = 2, drop: float = 0.2, past: bool = False):
        super().__init__()
        self.names, self.past = Names(enc, width), past
        self.state = nn.Linear(len(enc.STATE), width)
        self.cand = nn.Linear(len(enc.CAND), width)
        self.when = nn.Embedding(PAST, width)
        nn.init.normal_(self.when.weight, std=width ** -0.5)

        def layer():
            return dict(d_model=width, nhead=heads, dim_feedforward=2 * width, dropout=drop, batch_first=True, norm_first=True, activation="gelu")
        self.screen = nn.TransformerEncoder(nn.TransformerEncoderLayer(**layer()), layers, enable_nested_tensor=False)
        self.look = nn.MultiheadAttention(width, heads, dropout=drop, batch_first=True)
        self.norm, self.screen_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.out = nn.Sequential(nn.LayerNorm(3 * width), nn.Linear(3 * width, 2 * width), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * width, 1))

    def encode(self, b):
        """What is on the screen after looking at itself (the state first, then the tokens), and where there is nothing."""
        state = self.state(b["state"])[:, None]
        parts, pads = [state, self.names.tokens(b["tok"])], [torch.zeros_like(b["tok_pad"][:, :1]), b["tok_pad"]]
        if self.past:
            n = b["past"].shape[1]
            parts.append(self.names.action(b["past"]) + self.when(torch.arange(n, device=state.device)) + self.names.group.weight[GROUPS - 1])
            pads.append(b["past_pad"])
        pad = torch.cat(pads, 1)
        return self.screen_norm(self.screen(torch.cat(parts, 1), src_key_padding_mask=pad)), pad

    def forward(self, b):
        seen, pad = self.encode(b)
        cand = self.names.action(b["cand_id"]) + self.cand(b["cand"])
        looked = self.look(self.norm(cand), seen, seen, key_padding_mask=pad, need_weights=False)[0]
        return self.out(torch.cat([cand, looked, seen[:, :1].expand_as(cand)], -1)).squeeze(-1)


def build(kind: str, enc, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    if kind == "linear":
        return Linear(enc)
    if kind == "mlp":
        return Mlp(enc)
    if kind in ("transformer", "transformer_past"):
        return Transformer(enc, past=kind.endswith("past"))
    raise ValueError(f"model {kind!r}, not one of {KINDS_OF_MODEL}")


def loss_of(scores, target, pad):
    """Minus the log of the probability on all actions still to be done together: any of them is right."""
    logp = scores.masked_fill(pad, -1e9).log_softmax(-1)
    return -logp.masked_fill(target < 0.5, -1e9).logsumexp(-1).mean()


@torch.no_grad()
def scores_of(model: nn.Module, examples: list[dict], batch: int = 256) -> list[np.ndarray]:
    device = next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(examples), batch):
        part = examples[i:i + batch]
        got = model(collate(part, device)).float().cpu().numpy()
        out += [s[:len(e["target"])] for s, e in zip(got, part)]
    return out
