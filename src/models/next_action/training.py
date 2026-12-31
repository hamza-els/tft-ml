"""Training one next-action model; the epoch that does best on the validation games is kept."""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path

import numpy as np
import torch

from src.models.next_action.models import Linear, collate, loss_of

ENCODER = ("names.", "state.", "screen.", "screen_norm.")       # the transformer's parts that pretraining teaches (pretrain.py)


def his_action(model, b) -> torch.Tensor:
    return loss_of(model(b), b["target"], b["cand_pad"])


@torch.no_grad()
def mean_loss(model, examples: list[dict], device: str, batch: int = 512, to_batch=collate, loss=None) -> float:
    model.eval()
    total = 0.0
    for i in range(0, len(examples), batch):
        b = to_batch(examples[i:i + batch], device)
        total += (loss or his_action)(model, b).item() * len(b["state"])
    return total / max(1, len(examples))


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Share of the learning rate at a step: rises in a line over `warmup` steps, then falls to 0 along a cosine."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def fit(model, train: list[dict], val: list[dict], epochs: int = 40, patience: int = 5, batch: int = 128, device: str = "cuda",
        seed: int = 0, log=None, lr: float | None = None, decay: bool = False, slow: float = 1.0, save: Path | None = None, saved=None, wd: float = 0.01,
        to_batch=collate, loss=None):
    """
    Stops once the validation loss hasn't improved for `patience` epochs, and returns the best epoch's model, with that
    epoch and its loss in model.best. decay: 5% of all steps as warm-up, then a cosine to 0 at the last epoch.
    slow: the encoder's learning rate as a share of the rest's, for one that was pretrained.
    wd: weight decay. to_batch, loss(model, batch): for another kind of model (plan_model.py).
    save: a file written after every epoch; if it is there at the start, the training goes on from it (same data and
    settings needed). saved(epoch) is called after each write.
    """
    model = model.to(device)
    lr = lr or (2e-2 if isinstance(model, Linear) else 1e-3)
    parts = [{"params": list(model.parameters())}] if slow == 1 else [
        {"params": [p for n, p in model.named_parameters() if n.startswith(ENCODER)], "lr": lr * slow},
        {"params": [p for n, p in model.named_parameters() if not n.startswith(ENCODER)]}]
    opt = torch.optim.AdamW(parts, lr=lr, weight_decay=wd)
    total = epochs * math.ceil(len(train) / batch)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, max(1, total // 20)) if decay else 1.0)
    rng, best, kept, since, first = np.random.default_rng(seed), float("inf"), None, 0, 0
    if save and Path(save).exists():
        was = torch.load(save, map_location="cpu", weights_only=False)
        if was["setup"] != (total, batch, lr, seed):
            raise ValueError(f"{save} belongs to another training: {was['setup']}, now {(total, batch, lr, seed)}")
        model.load_state_dict(was["model"]), opt.load_state_dict(was["opt"]), plan.load_state_dict(was["plan"])
        best, kept, since, first, model.best = was["best"], was["kept"], was["since"], was["epoch"], was["model_best"]
        rng.bit_generator.state = was["rng"]
        torch.set_rng_state(was["torch_rng"])
        if was["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(was["cuda_rng"])
    for epoch in range(first, epochs):
        if since >= patience:
            break
        model.train()
        order = rng.permutation(len(train))
        for i in range(0, len(order), batch):
            missed = (loss or his_action)(model, to_batch([train[j] for j in order[i:i + batch]], device))
            opt.zero_grad(set_to_none=True)
            missed.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
        now = mean_loss(model, val, device, to_batch=to_batch, loss=loss)
        if log:
            log(f"    epoch {epoch + 1}: val loss {now:.3f}")
        if now < best - 1e-4:
            best, kept, since = now, copy.deepcopy(model.state_dict()), 0
            model.best = {"val_loss": now, "epoch": epoch + 1}
        else:
            since += 1
        if save:
            new = Path(f"{save}.new")
            torch.save({"setup": (total, batch, lr, seed), "epoch": epoch + 1, "model": model.state_dict(), "opt": opt.state_dict(),
                        "plan": plan.state_dict(), "best": best, "kept": kept, "since": since, "model_best": model.best,
                        "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}, new)
            os.replace(new, save)
        if saved:
            saved(epoch + 1)
    model.load_state_dict(kept)
    return model
