"""What the planning / fight model learns from (scripts/train_frame_classifier.py)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from train_frame_classifier import sure_frames  # noqa: E402


def test_the_timer_decides_not_the_picture():
    """Planning frames the far-half rule fails (his tall front row) and fights it passes are the ones the model is for. A round's
    first second (units flying in) is neither."""
    base = {"stage": 3, "board_counter": None, "home_board": True, "combat_p": 0.99}
    def r(sec, fill, rnd=3, planning=True):
        return {**base, "round_num": rnd, "timer_fill": fill, "planning": planning, "frame": sec * 2, "time_sec": sec}
    rows = [r(90, .5, 2), r(98, .3, 2), r(100, .95, planning=False), r(110, .5), r(118, .2, planning=False), r(121, .05),
            r(124, .95, planning=False), r(130, .8, planning=True), r(140, .4, planning=False)]
    planning, combat = sure_frames(rows, [True] * len(rows))
    assert planning == [196, 220, 236, 242] and combat == [248, 260, 280]      # the round's last seconds count too


def test_training_shifts_the_colours_not_the_picture():
    """A stage never seen has other colours: each training picture gets its own tint, the shapes stay where they are."""
    import torch
    from train_frame_classifier import colour_shift
    torch.manual_seed(0)
    x = torch.zeros(16, 3, 8, 8)
    x[:, 0, :, :4], x[:, 1, :, 4:] = .6, .5                     # left half red, right half green
    y = colour_shift(x)
    assert y.shape == x.shape and 0 <= float(y.min()) and float(y.max()) <= 1
    left, right = y[:, :, 0, 0], y[:, :, 0, 7]
    assert torch.allclose(y[:, :, :, :4], left[:, :, None, None].expand(16, 3, 8, 4))      # each half still one colour
    assert len({tuple(c) for c in left.round(decimals=2).tolist()}) >= 12                  # another tint per picture
    assert int(((left - right).abs().sum(1) > .02).sum()) >= 10                            # the halves mostly stay apart
