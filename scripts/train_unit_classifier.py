"""
Train the unit classifier on the crops labelled with scripts/label_units.py.

Usage:
    python scripts/train_unit_classifier.py
    python scripts/train_unit_classifier.py --holdout game_02 --epochs 40

Two passes:
  1. Train on every labelled game except --holdout and report accuracy on the
     held-out game (crops of a game the model never saw: the honest number).
  2. Train again on all labels and save assets/unit_classifier.pt, which
     label_units.py then uses for its suggestions.

--auto-bench adds the automatic bar-less bench crops (scripts/build_auto_bench_labels.py,
~/tft_data/unit_crops/auto_bench/, --auto-dir for another folder). That model reads the bench by slot only
(UnitReader.read_slots) and is saved as assets/bench_slot_classifier.pt. The crops of the held-out game are scored separately, own
board and away fights apart. --extra adds folders of machine-made labels (names the trait panel proves) to
either model. --compare trains the accuracy check with and without them.

Classes with very few labels are learnt poorly; the report lists accuracy per
class so you can see which champions need more examples.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import queue
import random
import re
import threading
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.state.game_data import load_game_data, split_form
from src.utils import paths
from src.vision.unit_classifier import SLOT_WEIGHTS, WEIGHTS, build_model, to_tensor

TEST = "test"


def held_out(name: str, holdout: str, games: list[str] | None) -> bool:
    """Whether a crop file belongs to the test games: VOD/game_XX in games, or (without games) every VOD's holdout game."""
    vod, game = re.match(r"(.+?)__(game_\d+)__", name).groups()
    return f"{vod}/{game}" in games if games else game == holdout


CROP_DIR = paths.CROP_DIR          # index.json, labels.json (repo)
IMAGES = paths.CROP_IMAGES         # crop images (local disk, src/utils/paths.py)
AUTO = paths.CROPS / "auto_bench"         # per set (paths.SET_SUFFIX)


def training_labels(labels: dict, queue: dict, wrong: dict, min_p: float | None, game=None) -> dict:
    """
    The confirmed labels, and with min_p also the names of the confirm queue (scripts/infer_unit_labels.py)
    nobody has confirmed yet: named by a purchase, or guessed at least that surely; not one marked wrong. With the set's data, a champion labelled by form (config split_forms) needs one: a plain "Akali"
    is left out, it would become a third class.
    """
    if min_p is not None:
        labels = {f: q["name"] for f, q in queue.items()
                  if (q["how"] != "learned" or q["p"] >= min_p) and wrong.get(f) != q["name"]} | labels
    split = {split_form(n)[0] for n in game.forms} if game is not None else set()
    if plain := Counter(n for n in labels.values() if n in split):
        print(f"  left out, no form given: {dict(plain)}")
    return {f: n for f, n in labels.items() if n not in split}


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_examples(test=lambda name: False, min_p: float | None = None) -> list[tuple[np.ndarray, str, str]]:
    """(crop, label, "test" or its game) for every labelled crop still on disk; test(name): kept out of training."""
    labels = training_labels(_json(CROP_DIR / "labels.json"), _json(paths.CROPS / "confirm_queue.json"),
                             _json(CROP_DIR / "marked_wrong.json"), min_p, load_game_data())
    out = []
    for name, label in sorted(labels.items()):
        if label in ("_wrong_frame", "_covered"):   # not classes: a wrong frame; a tooltip (now detected, tooltip.panel_in_crop)
            continue
        img = cv2.imread(str(IMAGES / name))
        m = re.search(r"__(game_\d+)__", name)
        if img is not None and m:
            out.append((img, label, TEST if test(name) else m.group(1)))
    return out


def load_auto(folder: Path = AUTO, test=lambda name: False) -> list[tuple[np.ndarray, str, str, str]]:
    """(crop, label, "test" or its game, "home"/"away") for every automatic bench crop."""
    labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    out = []
    for name, label in sorted(labels.items()):
        img = cv2.imread(str(folder / "images" / name))
        m = re.search(r"__(game_\d+)__", name)
        if img is not None and m:
            out.append((img, label, TEST if test(name) else m.group(1), "away" if "__away" in name else "home"))
    return out


def load_extra(folders: list[Path], test=lambda name: False) -> tuple[list, list]:
    """(training, held-out) crops of extra folders laid out like the automatic bench crops: labels no one confirmed by hand."""
    crops = [a[:3] for folder in folders for a in load_auto(Path(folder), test)]
    return [e for e in crops if e[2] != TEST], [e for e in crops if e[2] == TEST]


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Small shifts, scale, brightness and mirror: what varies between frames of the same unit."""
    h, w = img.shape[:2]
    scale = rng.uniform(0.92, 1.08)
    dx, dy = rng.uniform(-0.06, 0.06) * w, rng.uniform(-0.05, 0.05) * h
    m = np.float32([[scale, 0, (1 - scale) * w / 2 + dx], [0, scale, (1 - scale) * h / 2 + dy]])
    out = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    out = np.clip(out.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12), 0, 255)
    out = out.astype(np.uint8)
    if rng.random() < 0.5:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def prefetch(items, ahead: int = 8):
    """The same items in the same order, prepared in a background thread up to `ahead` in advance
    (the GPU waited more than half the time for the CPU to augment the next batch, 2026-12-23)."""
    q, done = queue.Queue(ahead), object()

    def fill():
        try:
            for x in items:
                q.put((x, None))
            q.put((done, None))
        except BaseException as e:      # raised again where the batches are used
            q.put((done, e))

    threading.Thread(target=fill, daemon=True).start()
    while True:
        x, error = q.get()
        if error is not None:
            raise error
        if x is done:
            return
        yield x


def batches(examples, index: dict, epochs: int, rng: random.Random, size: int = 32):
    """(epoch, crops, labels) of every training step, augmented; all randomness from rng, in order."""
    for epoch in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for start in range(0, len(order), size):
            batch = [examples[i] for i in order[start:start + size]]
            yield (epoch, torch.stack([to_tensor(augment(img, rng)) for img, _, _ in batch]),
                   torch.tensor([index[label] for _, label, _ in batch]))


def train(examples, classes, epochs: int, device: str, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    index = {c: i for i, c in enumerate(classes)}
    model = build_model(len(classes)).to(device)

    # Rare classes get a larger weight so the common ones don't drown them out.
    counts = Counter(label for _, label, _ in examples)
    weights = torch.tensor([1.0 / np.sqrt(counts.get(c, 1)) for c in classes], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=(weights / weights.mean()).to(device), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * ((len(examples) + 31) // 32))

    model.train()
    total, seen = 0.0, 0
    for epoch, x, y in prefetch(batches(examples, index, epochs, rng)):
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        total += loss.item() * len(y)
        seen += len(y)
        if seen == len(examples):
            if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
                print(f"    epoch {epoch + 1}/{epochs}  loss {total / seen:.3f}", flush=True)
            total, seen = 0.0, 0
    return model.eval()


@torch.no_grad()
def evaluate(model, examples, classes, device: str):
    index = {c: i for i, c in enumerate(classes)}
    per_class = defaultdict(lambda: [0, 0])     # label -> [correct, total]
    top3 = 0
    for img, label, _ in examples:
        probs = torch.softmax(model(to_tensor(img).unsqueeze(0).to(device)), dim=1)[0]
        ranked = torch.argsort(probs, descending=True)[:3].tolist()
        per_class[label][1] += 1
        if label in index and ranked[0] == index[label]:
            per_class[label][0] += 1
        if label in index and index[label] in ranked:
            top3 += 1
    correct = sum(c for c, _ in per_class.values())
    return correct / len(examples), top3 / len(examples), per_class


def final_path(auto_bench: bool, out: Path | None) -> Path:
    """Where the final model is saved: with the bar-less bench crops it is the bench-slot model, not the unit one."""
    return out or (SLOT_WEIGHTS if auto_bench else WEIGHTS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", default="game_02", help="Game kept out of training for the accuracy check")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--no-final", action="store_true", help="Only run the held-out check, don't save a model")
    parser.add_argument("--auto-bench", action="store_true", help="Also train on the automatic bar-less bench crops")
    parser.add_argument("--compare", action="store_true", help="Accuracy check with and without --auto-bench")
    parser.add_argument("--auto-dir", type=Path, default=AUTO, help="Folder of the automatic bench crops")
    parser.add_argument("--holdout-games", nargs="*", metavar="VOD/game_XX",
                        help="Keep these games out of training instead of every VOD's --holdout game")
    parser.add_argument("--save-check", type=Path, help="Save the model of the accuracy check (never saw the test games)")
    parser.add_argument("--out", type=Path, help="Where the final model goes (default: final_path)")
    parser.add_argument("--extra", type=Path, nargs="*", default=[], metavar="DIR",
                        help="Folders (images/, labels.json) of machine-made labels to learn too; their held-out crops are scored apart")
    parser.add_argument("--unconfirmed", type=float, metavar="P",
                        help="Also learn the confirm queue's unconfirmed names: bought, or guessed with at least P (a new set's first model)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    def test(name):
        return held_out(name, args.holdout, args.holdout_games)

    examples = load_examples(test, args.unconfirmed)
    auto = load_auto(args.auto_dir, test) if (args.auto_bench or args.compare) else []
    extra, extra_test = load_extra(args.extra, test)
    classes = sorted({label for _, label, _ in examples + extra + extra_test} | {a[1] for a in auto})
    print(f"{len(examples)} labelled crops, {len(auto)} automatic bench crops, "
          f"{len(extra) + len(extra_test)} extra, {len(classes)} classes, device {device}")

    train_set = [e for e in examples if e[2] != TEST]
    test_set = [e for e in examples if e[2] == TEST]
    auto_train = [a[:3] for a in auto if a[2] != TEST]
    auto_test = {k: [a[:3] for a in auto if a[2] == TEST and a[3] == k] for k in ("home", "away")}
    if test_set and train_set:
        runs = [False, True] if args.compare else [args.auto_bench]
        for with_auto in runs:
            data = train_set + extra + (auto_train if with_auto else [])
            print(f"\n1. Accuracy check{' WITH' if with_auto else ''}{' automatic bench crops' if with_auto else ''}: "
                  f"train on {len(data)}, test on {len(test_set)} crops from {args.holdout_games or args.holdout}")
            model = train(data, classes, args.epochs, device)
            if args.save_check:
                torch.save({"classes": classes, "state_dict": model.state_dict(), "trained_on": len(data),
                            "auto_bench": with_auto}, args.save_check)
            acc, top3, per_class = evaluate(model, test_set, classes, device)
            train_counts = Counter(label for _, label, _ in data)
            print(f"\n   Hamza's labels: right first guess {acc:.1%}   right answer in top 3 {top3:.1%}")
            if extra_test:
                e_acc, e_top3, _ = evaluate(model, extra_test, classes, device)
                print(f"   Extra folders: right first guess {e_acc:.1%} of {len(extra_test)}   top 3 {e_top3:.1%}")
            for k, tset in auto_test.items():
                if tset:
                    a_acc, a_top3, a_pc = evaluate(model, tset, classes, device)
                    units = [(c, t) for lab, (c, t) in a_pc.items() if lab != "_none"]
                    u_c, u_t = sum(c for c, _ in units), sum(t for _, t in units)
                    n_c, n_t = a_pc.get("_none", [0, 0])
                    print(f"   Bar-less bench, {k}: {a_acc:.1%} of {len(tset)} crops "
                          f"(units {u_c}/{u_t} = {u_c / max(1, u_t):.1%}, empty slots {n_c}/{n_t} = {n_c / max(1, n_t):.1%})")
            print("   Per class (held-out correct/total, training examples):")
            for label, (c, t) in sorted(per_class.items(), key=lambda kv: -kv[1][1]):
                print(f"     {label:<20} {c:>3}/{t:<3}  ({train_counts.get(label, 0)} in training)")
    else:
        print(f"Holdout {args.holdout} has no labels - skipping the accuracy check")

    if args.no_final:
        return
    final = examples + extra + extra_test + ([a[:3] for a in auto] if args.auto_bench else [])
    print(f"\n2. Final model: training on all {len(final)} crops")
    model = train(final, classes, args.epochs, device)
    path = final_path(args.auto_bench, args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"classes": classes, "state_dict": model.state_dict(),
                "trained_on": len(final), "auto_bench": bool(args.auto_bench), "unconfirmed": args.unconfirmed}, path)
    print(f"   Saved {path}")


if __name__ == "__main__":
    main()
