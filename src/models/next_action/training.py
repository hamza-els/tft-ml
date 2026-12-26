"""Training one next-action model; the epoch that does best on the validation games is kept."""

from __future__ import annotations

import copy
import math

import numpy as np
import torch

from src.models.next_action.models import Linear, collate, loss_of

ENCODER = ("names.", "state.", "screen.", "screen_norm.")       # the transformer's parts that pretraining teaches (pretrain.py)


@torch.no_grad()
def mean_loss(model, examples: list[dict], device: str, batch: int = 512) -> float:
    model.eval()
    total = 0.0
    for i in range(0, len(examples), batch):
        b = collate(examples[i:i + batch], device)
        total += loss_of(model(b), b["target"], b["cand_pad"]).item() * len(b["state"])
    return total / max(1, len(examples))


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Share of the learning rate at a step: rises in a line over `warmup` steps, then falls to 0 along a cosine."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def fit(model, train: list[dict], val: list[dict], epochs: int = 40, patience: int = 5, batch: int = 128, device: str = "cuda",
        seed: int = 0, log=None, lr: float | None = None, decay: bool = False, slow: float = 1.0):
    """
    Stops once the validation loss hasn't improved for `patience` epochs, and returns the best epoch's model, with that
    epoch and its loss in model.best. decay: 5% of all steps as warm-up, then a cosine to 0 at the last epoch.
    slow: the encoder's learning rate as a share of the rest's, for one that was pretrained.
    """
    model = model.to(device)
    lr = lr or (2e-2 if isinstance(model, Linear) else 1e-3)
    parts = [{"params": list(model.parameters())}] if slow == 1 else [
        {"params": [p for n, p in model.named_parameters() if n.startswith(ENCODER)], "lr": lr * slow},
        {"params": [p for n, p in model.named_parameters() if not n.startswith(ENCODER)]}]
    opt = torch.optim.AdamW(parts, lr=lr, weight_decay=0.01)
    total = epochs * math.ceil(len(train) / batch)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, max(1, total // 20)) if decay else 1.0)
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
            plan.step()
        now = mean_loss(model, val, device)
        if log:
            log(f"    epoch {epoch + 1}: val loss {now:.3f}")
        if now < best - 1e-4:
            best, kept, since = now, copy.deepcopy(model.state_dict()), 0
            model.best = {"val_loss": now, "epoch": epoch + 1}
        else:
            since += 1
            if since >= patience:
                break
    model.load_state_dict(kept)
    return model
