"""Clothing colour: a histogram for matching, and plain names for searching."""

import cv2
import numpy as np

COLOURS = ("black", "white", "grey", "red", "orange", "yellow", "green",
           "blue", "purple", "pink", "brown")


def _band(crop, mask, top, bottom):
    """HSV pixels (N, 3) of one horizontal band of the person, background removed."""
    h = crop.shape[0]
    part = crop[int(h * top):int(h * bottom)]
    pixels = cv2.cvtColor(part, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    if mask is not None:
        pixels = pixels[mask[int(h * top):int(h * bottom)].reshape(-1)]
    return pixels


def _colour_name(hsv: np.ndarray) -> str | None:
    if len(hsv) < 100:
        return None
    h, s, v = (hsv[:, i].astype(int) for i in range(3))
    names = np.full(len(hsv), "red", dtype=object)      # hue wraps around at red
    for low, high, name in ((8, 20, "orange"), (20, 34, "yellow"), (34, 86, "green"),
                            (86, 128, "blue"), (128, 150, "purple"), (150, 170, "pink")):
        names[(h >= low) & (h < high)] = name
    names[(h < 20) & (v < 150)] = "brown"
    names[((h < 8) | (h >= 170)) & (s >= 150) & (v >= 60)] = "red"
    names[((h < 8) | (h >= 170)) & (s < 120) & (v >= 150)] = "pink"
    names[s < 45] = "grey"
    names[(s < 45) & (v > 185)] = "white"
    names[v < 50] = "black"
    values, counts = np.unique(names.astype(str), return_counts=True)
    return str(values[counts.argmax()])


def clothing_colours(crop, mask=None) -> tuple[str | None, str | None]:
    """(upper, lower). lower is None when the legs are not in view."""
    if crop is None or crop.size == 0 or crop.shape[0] < 80:
        return None, None
    h, w = crop.shape[:2]
    if h < 1.7 * w:         # seated, or cut off at the waist
        return _colour_name(_band(crop, mask, 0.50, 0.90)), None
    return (_colour_name(_band(crop, mask, 0.20, 0.45)),
            _colour_name(_band(crop, mask, 0.55, 0.85)))


def clothing_histogram(crop, mask=None, bins=32) -> np.ndarray | None:
    if crop is None or crop.size == 0 or crop.shape[0] < 40 or crop.shape[1] < 20:
        return None
    hsv = _band(crop, mask, 0.20, 0.80)
    if len(hsv) < 100:
        return None
    hists = [np.histogram(hsv[:, ch], bins=bins, range=(0, 180 if ch == 0 else 256))[0]
             for ch in range(3)]
    out = np.concatenate(hists).astype(np.float32)
    return out / np.linalg.norm(out)
