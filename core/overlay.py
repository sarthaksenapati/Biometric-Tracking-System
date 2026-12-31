"""Draws the tracker's video window: name tags, boxes and camera status."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# BGR, matching the dashboard.
GROUND, TEXT, SOFT = (45, 36, 15), (242, 244, 238), (193, 190, 169)
KNOWN, UNKNOWN, UNSURE = (176, 220, 125), (84, 183, 240), (228, 226, 212)
ALERT = (114, 134, 255)

FONTS = ("bahnschrift.ttf", "DejaVuSans.ttf")


@lru_cache(maxsize=8)
def _font(size):
    for name in FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


@lru_cache(maxsize=256)
def _text_mask(text: str, size: int) -> np.ndarray:
    """Text as a 0..1 mask. Cached, because the same names are drawn every frame."""
    font = _font(size)
    ascent, descent = font.getmetrics()
    image = Image.new("L", (max(1, int(font.getlength(text)) + 2), ascent + descent))
    ImageDraw.Draw(image).text((0, 0), text, fill=255, font=font)
    return (np.asarray(image, dtype=np.float32) / 255)[..., None]


def put_text(img, text, x, y, size, colour):
    """Draws text with its top left corner at (x, y), clipped to the image."""
    mask = _text_mask(text, size)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + mask.shape[1], img.shape[1]), min(y + mask.shape[0], img.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    mask = mask[y0 - y:y1 - y, x0 - x:x1 - x]
    area = img[y0:y1, x0:x1]
    area[:] = (area * (1 - mask) + np.array(colour, np.float32) * mask).astype(np.uint8)


def _corners(img, x1, y1, x2, y2, colour):
    arm = max(10, min(x2 - x1, y2 - y1) // 6)
    for x, dx in ((x1, arm), (x2, -arm)):
        for y, dy in ((y1, arm), (y2, -arm)):
            cv2.line(img, (x, y), (x + dx, y), colour, 3, cv2.LINE_AA)
            cv2.line(img, (x, y), (x, y + dy), colour, 3, cv2.LINE_AA)


def _tag(img, x, y, text, colour):
    """A solid name tag sitting on top of the box, or inside it at the top edge."""
    h, w = _text_mask(text, 20).shape[:2]
    x = max(0, min(x - 1, img.shape[1] - w - 20))
    y = y - h - 14 if y - h - 14 >= 40 else y + 8
    cv2.rectangle(img, (x, y), (x + w + 20, y + h + 6), colour, -1, cv2.LINE_AA)
    put_text(img, text, x + 10, y + 3, 20, GROUND)


def _bar(img, location, status, colour):
    img[:36] = (img[:36] * 0.25 + np.array(GROUND) * 0.75).astype(np.uint8)
    put_text(img, location, 14, 6, 20, TEXT)
    width = _text_mask(status, 17).shape[1]
    x = img.shape[1] - width - 14
    put_text(img, status, x, 8, 17, SOFT)
    cv2.circle(img, (x - 14, 18), 5, colour, -1, cv2.LINE_AA)


def fit(frame, width, height):
    """(panel, scale, left, top): the frame scaled to fit without stretching it."""
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = round(w * scale), round(h * scale)
    panel = np.full((height, width, 3), GROUND, np.uint8)
    left, top = (width - nw) // 2, (height - nh) // 2
    panel[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh))
    return panel, scale, left, top


def camera_panel(frame, results, location, width, height):
    panel, scale, left, top = fit(frame, width, height)
    for r in results:
        x1, y1, x2, y2 = (round(v * scale) + (left, top)[i % 2] for i, v in enumerate(r["bbox"]))
        colour = KNOWN if r["known"] else UNSURE if r["name"] == "Unknown" else UNKNOWN
        _corners(panel, x1, y1, x2, y2, colour)
        _tag(panel, x1, y1, r["name"], colour)
    count = sum(r["track_id"] is not None for r in results)
    _bar(panel, location, f"{count} in view" if count else "Nobody in view", KNOWN)
    return panel


def offline_panel(location, width, height):
    panel = np.full((height, width, 3), GROUND, np.uint8)
    for text, size, dy, colour in (("No picture from this camera", 30, -30, TEXT),
                                   ("Trying to reconnect", 19, 16, SOFT)):
        put_text(panel, text, (width - _text_mask(text, size).shape[1]) // 2,
                 height // 2 + dy, size, colour)
    _bar(panel, location, "Offline", ALERT)
    return panel
