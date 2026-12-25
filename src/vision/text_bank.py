"""
Read HUD text by picture instead of OCR, where the picture was seen before.

The HUD numbers (stage, gold, level, streak, XP) and the shop card names are
drawn on solid panels, so one value draws almost the same bright pixels every
time. A bank keeps a few typical text masks (grey > LEVEL) per value, cut from
footage whose OCR reading agreed with the cleaned value
(scripts/build_text_bank.py). A crop is read from the bank when its nearest
mask is within the field's tolerance (pixels that differ) and no mask of
another value is; otherwise None and the caller runs OCR as before.

A crop with almost no text (< INK pixels) is left to OCR, except a shop card
with no text even at grey DIM: an empty (bought) slot.

Held out by VOD (2026-11-23, 14 full-frame VODs, 150 frames a game, scored
against OCR): answered 75-96% of crops per field, 99.85-100% the same as OCR.

Rebuilt 2026-12-03 from the 11 re-read VODs (gold cut from the gold icon), plus the
player list: hp_own (the own row's big number; the row it matches on, one of 8, is the
own row) and hp_row (another player's number). Not used for reading any more since
2026-12-25: HP is read digit by digit (hp_digits.py).
Held out by VOD against the stored readings: stage/gold/level/streak/xp/shop answered
77/87/96/88/80/78%, 1 wrong in 54k answers; hp_own 57% (99.85%), hp_row 59% (99.92%; the
12 disagreements looked at were all the stored OCR's misreads). read_hp on 120 held-out
round-start frames: 126 -> 73 ms, 118 the same as OCR only.

Rebuilt 2026-12-24 from the 24 Set 19 games of 3 VODs (Set 18's answered ~20% there). Held out by VOD, on 1,350
frames: every state the same as read with Set 18's bank and OCR, in about half the time. The old bank:
~/tft_data/backup/text_bank_2026-12-24_before_set19.
"""

from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
BANK_DIR = _ROOT / "assets" / "templates" / "text_bank"
LEVEL = 170           # grey level of text pixels (as ocr_pipeline.OcrCache)
INK = 20              # fewer text pixels than this: not read from the bank
DIM = 80              # a shop card is empty only if it has no text at this grey level either: cards fading in
                      # show their names dimmer than LEVEL (empty slots: 0 pixels above 80 on 95%; fading names ~150)
EMPTY = ""            # a shop card with no text: an empty slot
# A picture farther off than its field's tolerance still counts up to the first number when every other value's
# masks are at least the second number farther still (2026-12-24). Checked on random Set 19 crops: held out by VOD
# (~1,500 a field) none wrong, and none answered when their own value was taken out of the bank (~2,500 a field). Not
# for gold and XP, whose values are many and alike: there a missing value was taken for its neighbour (51 for 31).
WIDER = {"stage": (12, 8), "level": (20, 14), "streak": (20, 14), "shop": (30, 20)}
_POP = np.array([bin(i).count("1") for i in range(256)], np.uint16)


class TextBank:
    def __init__(self, folder: Path = BANK_DIR):
        self.fields: dict[str, dict] = {}
        for path in sorted(folder.glob("*.npz")):
            z = np.load(path, allow_pickle=False)
            packed = z["packed"]
            self.fields[path.stem] = {"packed": packed, "values": [str(v) for v in z["values"]],
                                      "ink": _POP[packed].sum(axis=1).astype(np.int32),
                                      "shape": tuple(int(x) for x in z["shape"]), "tol": int(z["tol"])}
        self.hits = self.misses = 0

    def lookup(self, field: str, gray: np.ndarray) -> str | None:
        """The value the crop shows, EMPTY for an empty shop card, or None (run OCR)."""
        bank = self.fields.get(field)
        if bank is None or gray.shape != bank["shape"]:
            return None
        mask = gray > LEVEL
        ink = int(mask.sum())
        if ink < INK:
            if field == "shop" and int((gray > DIM).sum()) < INK:
                self.hits += 1
                return EMPTY
            return None
        # masks whose pixel count differs by more than this can't be as near
        tol, (far, lead) = bank["tol"], WIDER.get(field, (0, 0))
        cand = np.flatnonzero(np.abs(bank["ink"] - ink) <= max(tol, far + lead))
        if len(cand) == 0:
            self.misses += 1
            return None
        d = _POP[np.bitwise_xor(bank["packed"][cand], np.packbits(mask.ravel())[None, :])].sum(axis=1)
        close = cand[d <= tol]
        if len(close) == 0 and far and d.min() <= far:
            close = cand[d < d.min() + lead]
        if len(close) == 0:
            self.misses += 1
            return None
        values = {bank["values"][k] for k in close}
        if len(values) > 1:                  # two values look alike here: OCR decides
            self.misses += 1
            return None
        self.hits += 1
        return values.pop()


_BANK: TextBank | None = None


def text_bank() -> TextBank | None:
    """The bank, if built (None: OCR only)."""
    global _BANK
    if _BANK is None:
        _BANK = TextBank() if BANK_DIR.exists() and any(BANK_DIR.glob("*.npz")) else False
    return _BANK or None
