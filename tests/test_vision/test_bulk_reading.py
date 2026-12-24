"""The bulk versions of the unit reader's small sums (2026-12-24) give what the one-at-a-time ones gave."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.vision import frame_classifier, item_classifier, tooltip, unit_bar, unit_classifier

RNG = np.random.default_rng(19)
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
ICONS = sorted(Path(unit_bar._CFG["item_templates"]).resolve().glob("*.png"))[:40] or sorted(
    (Path(__file__).resolve().parents[2] / unit_bar._CFG["item_templates"]).glob("*.png"))[:40]


def picture(h, w):
    """Noise over a smooth ground: every colour, with some dark and some gold in it."""
    small = RNG.integers(0, 256, (max(2, h // 8), max(2, w // 8), 3), dtype=np.uint8)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.add(img, RNG.integers(0, 30, (h, w, 3), dtype=np.uint8))


def plain_tensor(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


def test_model_input_is_the_same_to_the_last_bit():
    crop, icon, small = picture(164, 124), picture(33, 33), picture(128, 216)
    h, w = unit_classifier.INPUT_HW
    assert np.array_equal(unit_classifier.to_tensor(crop).numpy(),
                          plain_tensor(cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)))
    assert np.array_equal(item_classifier.to_tensor(icon, 64).numpy(),
                          plain_tensor(cv2.resize(icon, (64, 64), interpolation=cv2.INTER_CUBIC)))
    assert np.array_equal(frame_classifier.to_tensor(small).numpy(), plain_tensor(small))


def test_model_inputs_stacks_the_same_tensors():
    crops = [picture(164, 124), picture(140, 116), picture(150, 90)]
    got = unit_classifier.to_batch(crops).numpy()
    assert np.array_equal(got, np.stack([unit_classifier.to_tensor(c).numpy() for c in crops]))


def test_item_vecs_equals_item_vec_per_icon():
    size = unit_bar._CFG["item_size"]
    icons = [cv2.imread(str(p)) for p in ICONS] + [picture(size, size) for _ in range(20)] + [np.zeros((size, size, 3), np.uint8)]
    icons = np.stack([i for i in icons if i.shape[:2] == (size, size)])
    assert np.allclose(unit_bar.item_vecs(icons), [unit_bar.item_vec(i) for i in icons], atol=2e-6)


def plain_gold_frame(patch, pad, size):
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    gold = (hsv[..., 0] >= 14) & (hsv[..., 0] <= 34) & (hsv[..., 1] >= 70) & (hsv[..., 2] >= 110)
    best, sx = 0.0, unit_bar._CFG["item_slack_x"]
    for dx in range(-sx, sx + 1):
        for dy in (-1, 0, 1):
            for m in (1, 2, 3):
                x0, x1 = pad + dx + m, pad + dx + size - 1 - m
                y0, y1 = pad + dy + m, pad + dy + size - 1 - m
                below = np.r_[gold[y1, x0 + 1:x0 + 5], gold[y1, x1 - 4:x1]]
                best = max(best, min(gold[y0, x0 + 1:x1].mean(), gold[y0 + 1:y1, x0].mean(),
                                     gold[y0 + 1:y1, x1].mean(), below.mean()))
    return float(best)


def test_gold_frame_equals_the_plain_loop():
    pad, size, some = unit_bar._MODEL_PAD, unit_bar._CFG["item_size"], 0
    for k in range(200):
        patch = picture(size + 2 * pad, size + 2 * pad)
        off = int(RNG.integers(1, 4)) + pad                       # a gold square, partly painted over
        cv2.rectangle(patch, (off, off), (size + 2 * pad - 1 - off,) * 2, (40, 190, 230), int(RNG.integers(1, 3)))
        patch[RNG.random(patch.shape[:2]) < 0.3] = (90, 60, 20)
        want = plain_gold_frame(patch, pad, size)
        assert unit_bar.gold_frame(patch, pad, size) == want
        some += want > 0.2
    assert some > 50                                              # the pictures do hold gold frames


def plain_panel_in_crop(crop):
    low = crop[int(crop.shape[0] * 0.35):].max(axis=2) < tooltip.CFG["dark_below"]
    return float((low.mean(axis=1) > 0.6).mean()) >= float(tooltip.CFG["crop_panel_rows"])


def test_panel_in_crop_equals_the_plain_rule():
    seen = set()
    for k in range(300):
        crop = picture(164, 124)
        top = int(RNG.integers(60, 164))
        crop[top:, :int(RNG.integers(60, 125))] = RNG.integers(20, 45, 3, dtype=np.uint8)
        want = plain_panel_in_crop(crop)
        assert tooltip.panel_in_crop(crop) == want
        seen.add(want)
    assert seen == {True, False}
    assert tooltip.panel_in_crop(np.zeros((0, 5, 3), np.uint8)) is False


def plain_outline(frame, region):
    c, crop = unit_bar._CFG, unit_bar.crop
    x, y, size, _ = region
    sx = c["item_slack_x"]
    pad = 2 + sx
    patch = crop(frame, (x - pad, y - pad, size + 2 * pad, size + 2 * pad))
    if patch.shape[:2] != (size + 2 * pad, size + 2 * pad):
        return 0.0
    g, best = patch.astype(np.float32).max(axis=2), 0.0
    for dx in range(-sx, sx + 1):
        for dy in (-1, 0, 1):
            x0, y0 = pad + dx, pad + dy
            x1, y1 = x0 + size - 1, y0 + size - 1
            rows, cols = slice(y0 + 3, y1 - 2), slice(x0 + 3, x1 - 2)
            edges = [np.minimum(g[rows, x0], g[rows, x0 + 1]), np.minimum(g[rows, x1], g[rows, x1 - 1]),
                     np.minimum(g[y1, cols], g[y1 - 1, cols])]
            share = min(float((e < c["outline_dark"]).mean()) for e in edges)
            outside = np.concatenate([g[rows, x0 - 2], g[y1 + 2, cols]])
            if np.percentile(outside, 75) - np.median(np.concatenate(edges)) > c["outline_contrast"]:
                best = max(best, share)
    return best


def test_outline_score_equals_the_plain_loop():
    size, some = unit_bar._CFG["item_size"], 0
    for k in range(200):
        frame = picture(60, 60)
        cv2.rectangle(frame, (15, 15), (15 + size - 1, 15 + size - 1), (8, 8, 8), 2)
        frame[RNG.random((60, 60)) < 0.15] = (120, 120, 90)
        region = (15 + int(RNG.integers(-3, 4)), 15 + int(RNG.integers(-2, 3)), size, size)
        want = plain_outline(frame, region)
        assert unit_bar.outline_score(frame, region) == pytest.approx(want, abs=1e-9)
        some += want > 0.2
    assert some > 50
    assert unit_bar.outline_score(picture(60, 60), (0, 0, size, size)) == 0.0        # too near the edge


def test_items_of_a_frame_together_are_the_slots_one_by_one():
    """emblem() and identify() with the slots' vectors made together answer as each does alone."""
    from src.state.game_data import load_game_data
    reader = unit_bar.UnitItemReader(use_model=False, game=load_game_data("TFTSet19"))
    size, frame, regions = unit_bar._CFG["item_size"], picture(400, 1200), []
    for k, p in enumerate(ICONS):
        x, y = 20 + (k % 20) * 55, 20 + (k // 20) * 60
        frame[y:y + size, x:x + size] = cv2.imread(str(p))
        regions.append((x + k % 3 - 1, y + k % 2, size, size))
    regions += [(0, 0, size, size), (1190, 100, size, size), (700, 300, size, size)]          # two off the edge, one of noise
    together = reader.shifted_vecs(frame, regions)
    found = 0
    for region, vecs in zip(regions, together):
        assert reader.emblem(frame, region, vecs) == reader.emblem(frame, region)
        (a, s), (b, t) = reader.identify(frame, region, vecs), reader.identify(frame, region)
        assert a == b and s == pytest.approx(t, abs=2e-6)
        found += s > 0.9
    assert found >= 30


def test_trait_panel_scores_are_the_templates_correlations():
    from src.vision import trait_panel as tp
    folder = tp.FOLDER.with_name("trait_panel_set19")
    panel, z = tp.TraitPanel(folder), np.load(folder / "templates.npz")
    strip = np.zeros((tp.H, tp.W + 100), np.uint8)
    strip[:] = picture(tp.H, tp.W + 100)[..., 0] // 3
    a, b = tp.FIRST + tp.NAME_Y[0], tp.FIRST + tp.NAME_Y[1]
    for i in range(tp.ROWS):                                                              # real names in most rows
        strip[a + tp.PITCH * i:b + tp.PITCH * i, tp.NAME_X["on"]:tp.NAME_X["on"] + z["name"].shape[2]] = z["name"][i * 2]
    cuts = np.stack([panel._cut(strip, i, (tp.NAME_X["on"], tp.NAME_W, tp.NAME_Y), 0) for i in range(tp.ROWS)])
    got = panel.name_scores(cuts)
    for k, w in enumerate(z["width"]):
        plain = tp._norm(cuts[:, :, :w]) @ tp._norm(z["name"][k:k + 1][:, :, :w]).T
        assert np.allclose(got[:, k], plain[:, 0], atol=2e-5)
    assert (got.max(1) > 0.99).sum() >= 8
