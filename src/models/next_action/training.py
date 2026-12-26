"""Training one next-action model; the epoch that does best on the validation games is kept."""

from __future__ import annotations

import copy

import numpy as np
import torch

from src.models.next_action.models import Linear, collate, loss_of


@torch.no_grad()
def mean_loss(model, examples: list[dict], device: str, batch: int = 512) -> float:
    model.eval()
    total = 0.0
    for i in range(0, len(examples), batch):
        b = collate(examples[i:i + batch], device)
        total += loss_of(model(b), b["target"], b["cand_pad"]).item() * len(b["state"])
    return total / max(1, len(examples))


def fit(model, train: list[dict], val: list[dict], epochs: int = 40, patience: int = 5, batch: int = 128, device: str = "cuda",
        seed: int = 0, log=None):
    """Stops once the validation loss hasn't improved for `patience` epochs, and returns the best epoch's model."""
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-2 if isinstance(model, Linear) else 1e-3, weight_decay=0.01)
    rng, best, kept, since = np.random.default_rng(seed), float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(train))
        for i in range(0, len(order), batch):
            b = collate([train[j] for j in order[i:i + batch]], device)
            loss = loss_of(model(b), b["target"], b["cand_pad"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        now = mean_loss(model, val, device)
        if log:
            log(f"    epoch {epoch + 1}: val loss {now:.3f}")
        if now < best - 1e-4:
            best, kept, since = now, copy.deepcopy(model.state_dict()), 0
        else:
            since += 1
            if since >= patience:
                break
    model.load_state_dict(kept)
    return model
