"""
Pictures as model input: (RGB / 255 - ImageNet mean) / std, channels first, float32.

Looked up in a table of the 256 values per channel, computed once with the same float32 steps, so the
result is the same to the last bit at a fraction of the time (tests/test_vision/test_bulk_reading.py).
"""

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# one row per value, BGR order (the pictures are OpenCV's)
_TABLE = ((np.repeat(np.arange(256, dtype=np.float32)[:, None], 3, axis=1) / 255.0 - MEAN) / STD)[:, ::-1]
_TABLE = np.ascontiguousarray(_TABLE).reshape(1, 256, 3)


def model_input(imgs_bgr: list[np.ndarray]) -> np.ndarray:
    """(N, 3, H, W) from N pictures of one size."""
    h, w = imgs_bgr[0].shape[:2]
    out = np.empty((len(imgs_bgr), 3, h, w), np.float32)
    for k, img in enumerate(imgs_bgr):
        b, g, r = cv2.split(cv2.LUT(img, _TABLE))
        out[k, 0], out[k, 1], out[k, 2] = r, g, b
    return out
