"""
Train the planning-or-combat frame classifier (src/vision/frame_classifier.py).

Usage:
    python scripts/train_frame_classifier.py --collect     # sample frames -> ~/tft_data/frame_classifier/
    python scripts/train_frame_classifier.py --train       # train, test, save assets/frame_classifier.pt
    python scripts/train_frame_classifier.py --timing      # seconds it adds per video

Examples come from frames the timer is sure about, own board only:
  planning: planning by the timer sequence, timer 3-90% full (without its last seconds the model took
            crowded boards at the end of planning for fights)
  combat:   after the round's timer refilled (timer above 10%)
(Until 2026-12-24 only frames the picture check agreed on: the hard ones were missing.)
Up to --per-game of each per game, spread over the game, from every VOD whose
full frames are on disk. Two VODs (--holdout) are kept out of training.

Tests: accuracy on the held-out VODs' timer labels; Hamza's "wrong frame"
labels (frames the rules took for planning; the model should say combat);
and ~2,000 frames his ordinary unit labels come from (planning; how many the
model would wrongly veto).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.utils import paths
from src.vision.arena import home_board_rows, planning_rows
from src.vision.frame_classifier import INPUT_HW, WEIGHTS, FrameClassifier, build_model, shrink, to_tensor
from src.utils.frames import frame_name

DATA = paths.LOCAL / f"frame_classifier{paths.SET_SUFFIX}"          # per set, like the weights
CROPS = paths.CROP_DIR


def sure_frames(rows: list[dict], home: list[bool]) -> tuple[list, list]:
    """(planning, combat) frame numbers of one game by the timer and the round's order, whatever the picture says: the
    model is there for the frames the picture rules get wrong. No earlier model's veto counts."""
    fights = []
    plan = planning_rows([dict(r, combat_p=None) for r in rows], fights=fights)
    planning, combat = [], []
    for r, p, f, h in zip(rows, plan, fights, home):
        t = r.get("timer_fill")
        if not h or t is None or not r.get("stage"):
            continue
        if p and 0.03 <= t <= 0.9:
            planning.append(r["frame"])
        elif f and t > 0.1:
            combat.append(r["frame"])
    return planning, combat


def sample_frames(per_game: int) -> list[tuple[str, int]]:
    """(frame path, label) with label 0 planning, 1 combat."""
    out = []
    rng = random.Random(0)
    for states in sorted(paths.STATES.glob("*/game_??.jsonl")):
        vod, game = states.parent.name, states.stem
        folder = paths.FRAMES / vod / game
        if not folder.exists():
            continue
        rows = sorted((json.loads(l) for l in states.read_text(encoding="utf-8").splitlines() if l),
                      key=lambda r: r["frame"])
        rows = [r for r in rows if r.get("in_game")]
        planning, combat = sure_frames(rows, home_board_rows(rows))
        for frames, label in ((planning, 0), (combat, 1)):
            for f in rng.sample(frames, min(per_game, len(frames))):
                out.append((str(folder / frame_name(f)), label))
    return out


def _small(path: str) -> np.ndarray | None:
    """A frame shrunk as it is read: thousands of full ones don't fit in memory."""
    img = cv2.imread(path)
    return None if img is None else shrink(img)


def collect(per_game: int):
    items = sample_frames(per_game)
    DATA.mkdir(parents=True, exist_ok=True)
    X = np.lib.format.open_memmap(DATA / "X.npy", mode="w+", dtype=np.uint8, shape=(len(items), *INPUT_HW, 3))
    keep = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        looked = pool.map(_small, [path for path, _ in items])
        for (path, label), small in tqdm(zip(items, looked), total=len(items), desc="frames", unit="frame", mininterval=2):
            if small is None:
                continue
            X[len(keep)] = small
            keep.append({"path": path, "label": label, "vod": Path(path).parents[1].name})
    X.flush()
    (DATA / "meta.json").write_text(json.dumps(keep), encoding="utf-8")
    print(f"{len(keep)} frames ({sum(k['label'] == 0 for k in keep)} planning, "
          f"{sum(k['label'] == 1 for k in keep)} combat) -> {DATA}")


def colour_shift(x: torch.Tensor) -> torch.Tensor:
    """A batch (n, 3, h, w; 0-1) with every picture's colours changed on its own: channels scaled, half of them also mixed
    with swapped channels, a fifth turned grey. Arenas change with the stage of the set, the model must not learn their
    colours. 2026-12-24, a VOD with stages it never saw (LTMieHzCBSw), at 0.8: planning kept 92.0 -> 97.7%, fights caught
    59.7 -> 85.0%; a VOD with known ones (K9afoFFDdHk): 97.9 -> 99.1% and 99.5 -> 99.4%. Set 18 pictures on top made both
    kinds worse on the unseen stages."""
    n, d = len(x), x.device
    scaled = torch.eye(3, device=d).repeat(n, 1, 1) * (0.6 + 0.8 * torch.rand(n, 3, 1, device=d))
    swapped = torch.stack([torch.eye(3, device=d)[torch.randperm(3)] for _ in range(n)])
    mix = torch.rand(n, 1, 1, device=d) * (torch.rand(n, 1, 1, device=d) < 0.5)
    x = torch.einsum("nij,njhw->nihw", (1 - mix) * scaled + mix * swapped, x)
    grey = (torch.rand(n, 1, 1, 1, device=d) < 0.2).float()
    return (x * (1 - grey) + x.mean(1, keepdim=True) * grey).clamp(0, 1)


def _batch(X, part, device, rng=None) -> torch.Tensor:
    """Model input of pictures `part`; with rng, varied for training (colours, brightness, a small sideways shift)."""
    x = torch.from_numpy(np.stack([X[j] for j in part])).to(device).permute(0, 3, 1, 2).float().flip(1) / 255
    if rng is not None:
        x = colour_shift(x)
        x = (x * (0.8 + 0.4 * torch.rand(len(x), 1, 1, 1, device=device))
             + 0.12 * (torch.rand(len(x), 1, 1, 1, device=device) - 0.5)).clamp(0, 1)
        x = torch.roll(x, rng.randint(-6, 6), 3)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def train_model(X, idx, labels, epochs: int, device: str) -> nn.Module:
    torch.manual_seed(1)
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, epochs * ((len(idx) + 63) // 64))
    loss_fn = nn.CrossEntropyLoss()
    rng = random.Random(1)
    for ep in range(epochs):
        model.train()
        total = n = 0
        order = list(idx)
        rng.shuffle(order)
        for i in range(0, len(order), 64):
            part = order[i:i + 64]
            xb, yb = _batch(X, part, device, rng), torch.tensor([labels[j] for j in part], device=device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
            total += float(loss) * len(yb)
            n += len(yb)
        print(f"    epoch {ep + 1}/{epochs}  loss {total / n:.3f}", flush=True)
    return model.eval()


@torch.no_grad()
def predict(model, X, idx, device) -> np.ndarray:
    out = []
    for i in range(0, len(idx), 128):
        out += torch.softmax(model(_batch(X, idx[i:i + 128], device)), dim=1)[:, 1].cpu().tolist()
    return np.array(out)


@torch.no_grad()
def predict_paths(model, paths_list, device) -> np.ndarray:
    with ThreadPoolExecutor(max_workers=4) as pool:
        imgs = list(pool.map(_small, paths_list))
    keep = [i for i, im in enumerate(imgs) if im is not None]
    out = np.full(len(paths_list), np.nan)
    for i in range(0, len(keep), 64):
        part = keep[i:i + 64]
        x = torch.stack([to_tensor(imgs[j]) for j in part]).to(device)
        out[part] = torch.softmax(model(x), dim=1)[:, 1].cpu().numpy()
    return out


def label_frames() -> tuple[list[str], list[str]]:
    """Frames of Hamza's wrong-frame labels, and frames of his ordinary unit labels."""
    idx = json.loads((CROPS / "index.json").read_text(encoding="utf-8"))
    lab = json.loads((CROPS / "labels.json").read_text(encoding="utf-8"))
    wrong, ordinary = set(), set()
    for k, v in lab.items():
        if k not in idx or "__p" in k:
            continue
        if v == "_wrong_frame":
            wrong.add(idx[k]["frame_path"])
        elif not v.startswith("_"):
            ordinary.add(idx[k]["frame_path"])
    return sorted(wrong), sorted(ordinary - wrong)


def train(epochs: int, holdout: list[str]):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X = np.load(DATA / "X.npy", mmap_mode="r")
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    labels = [m["label"] for m in meta]
    vods = sorted({m["vod"] for m in meta})
    held = holdout or vods[-2:]
    tr = [i for i, m in enumerate(meta) if m["vod"] not in held]
    te = [i for i, m in enumerate(meta) if m["vod"] in held]
    print(f"{len(meta)} frames; training on {len(tr)}, testing on {len(te)} from {held}; device {device}")
    model = train_model(X, tr, labels, epochs, device)
    p = predict(model, X, te, device)
    y = np.array([labels[i] for i in te])
    for t in (0.3, 0.5, 0.8):
        print(f"  held-out VODs (timer labels) at {t}: planning kept {np.mean(p[y == 0] < t):.1%}, "
              f"combat caught {np.mean(p[y == 1] >= t):.1%}")
    wrong, ordinary = label_frames()
    pw = predict_paths(model, wrong, device)
    po = predict_paths(model, ordinary, device)
    for t in (0.3, 0.5, 0.8, 0.9):
        print(f"  veto at combat_p >= {t}: Hamza's wrong frames caught {np.nanmean(pw >= t):.0%} "
              f"({int(np.nansum(pw >= t))}/{int(np.sum(~np.isnan(pw)))}), his ordinary planning frames vetoed "
              f"{np.nanmean(po >= t):.1%} ({int(np.nansum(po >= t))}/{int(np.sum(~np.isnan(po)))})")
    (DATA / "test_scores.json").write_text(json.dumps({"wrong": dict(zip(wrong, pw.tolist())),
                                                      "ordinary": dict(zip(ordinary, po.tolist()))}), encoding="utf-8")
    print("  final model on every frame ...", flush=True)
    model = train_model(X, list(range(len(meta))), labels, epochs, device)
    # Saved beside the data, not over assets/frame_classifier.pt: a running batch starts using
    # the assets copy at its next VOD, so it is copied there by hand after the test numbers are read.
    torch.save({"state_dict": model.state_dict(), "input_hw": INPUT_HW}, DATA / "frame_classifier.pt")
    print(f"  saved {DATA / 'frame_classifier.pt'}  (copy to {WEIGHTS} to use it)")


def timing():
    """Seconds the veto adds per video: model time per planning frame x planning frames per video."""
    clf = FrameClassifier()
    counts = []
    for d in sorted(paths.STATES.iterdir()):
        n = 0
        for states in d.glob("game_??.jsonl"):
            rows = sorted((json.loads(l) for l in states.read_text(encoding="utf-8").splitlines() if l),
                          key=lambda r: r["frame"])
            rows = [r for r in rows if r.get("in_game")]
            n += sum(1 for p, h in zip(planning_rows(rows), home_board_rows(rows)) if p and h)
        if n:
            counts.append(n)
    sample = sorted(paths.FRAMES.glob("*/game_*/frame_*.jpg"))[::997][:256]
    t0 = time.perf_counter()
    imgs = [cv2.imread(str(p)) for p in sample]
    t_read = (time.perf_counter() - t0) / len(sample)
    clf.combat_p(imgs[:8])                                  # warm-up
    t0 = time.perf_counter()
    clf.combat_p(imgs)
    t_model = (time.perf_counter() - t0) / len(sample)
    per_video = np.median(counts)
    print(f"own-board planning frames per video: median {per_video:.0f} (range {min(counts)}-{max(counts)})")
    print(f"per frame: reading the JPEG {t_read * 1000:.1f} ms, shrinking + model {t_model * 1000:.1f} ms")
    print(f"added per video: {per_video * t_model:.0f} s inside read_units (frames already read there), "
          f"{per_video * (t_model + t_read):.0f} s as a separate pass")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--per-game", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--holdout", nargs="*", default=[])
    args = parser.parse_args()
    if args.collect:
        collect(args.per_game)
    if args.train:
        train(args.epochs, args.holdout)
    if args.timing:
        timing()


if __name__ == "__main__":
    main()
