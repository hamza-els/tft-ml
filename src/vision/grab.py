"""
The bench slot the game frames in white while a unit is in his hand: the one under the cursor. On the first frame of
the sell panel that is the slot the unit was picked up from, so what stood there is what he holds (src/state/in_hand.py).
"""

import numpy as np

LEFT, PITCH, WIDTH = 372, 118, 104           # x of the first slot's box, from slot to slot, a box's width
BOTTOM = (796, 832)                          # rows the lower edge lies in
SIDES = (742, 814)                           # rows the left and right edges cross
SLACK = 15                                   # px an edge may lie beside its place
LINE = 8                                     # px a slanted side edge may spread over
WHITE = (130, 200, 215)                      # B, G, R at least (the frame is white to pale yellow; the cushions' blue is ~80)
SHARE = 0.6                                  # of an edge that must be white, for the middle one of the three edges
LEAD = 0.25                                  # more than any other slot (a bright effect lights up several)


def _edges(white: np.ndarray, x: int) -> float:
    """Median share of the lower, left and right edge of the box at x that is white."""
    lower = white[BOTTOM[0]:BOTTOM[1], x:x + WIDTH]
    shares = [max(lower[k:k + 4].any(0).mean() for k in range(len(lower) - 3))]
    for at in (x, x + WIDTH):
        side = white[SIDES[0]:SIDES[1], at - SLACK:at + SLACK]
        shares.append(max(side[:, k:k + LINE].any(1).mean() for k in range(side.shape[1] - LINE + 1)))
    return float(np.median(shares))


def grab_slot(frame: np.ndarray, dx: float = 0.0, slots: int = 9) -> int | None:
    """The framed slot (0 = left), None when none is. dx: how far this arena's bench sits right of the usual place."""
    white = (frame >= np.array(WHITE, np.uint8)).all(2) if frame.ndim == 3 else None
    if white is None or white[BOTTOM[0]:BOTTOM[1]].mean() > 0.5:
        return None
    scores = [_edges(white, int(round(LEFT + dx + PITCH * s))) for s in range(slots)]
    order = np.argsort(scores)[::-1]
    best = int(order[0])
    return best if scores[best] >= SHARE and scores[best] - scores[int(order[1])] >= LEAD else None
