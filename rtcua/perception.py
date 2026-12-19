"""Cheap local perception: change detection, visual anchoring, model images.

Nothing in here calls a model.  These are the pieces that let the agent stay
"continuously aware" at 30 FPS for the price of a few milliseconds of CPU per
frame, and only spend inference when something relevant changed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

THUMB_W, THUMB_H = 96, 60


# --------------------------------------------------------------------- decode
def decode_gray(jpeg: bytes, width: int, height: int) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise ValueError("undecodable frame")
    if arr.shape[1] != width or arr.shape[0] != height:
        arr = cv2.resize(arr, (width, height), interpolation=cv2.INTER_AREA)
    return arr


def thumbnail(jpeg: bytes) -> np.ndarray:
    """~1 ms thumbnail: libjpeg DCT-domain downscale (1/8) then a tiny resize."""
    arr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    return cv2.resize(arr, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA).astype(np.int16)


# ----------------------------------------------------------- change detection
@dataclass
class Change:
    score: float          # fraction of thumbnail cells that changed (0..1)
    bbox: Optional[tuple[int, int, int, int]]  # changed region in screen px (x0,y0,x1,y1)


def diff(a: np.ndarray, b: np.ndarray, width: int, height: int, level: int = 12) -> Change:
    d = np.abs(a - b) > level
    score = float(d.mean())
    if not d.any():
        return Change(0.0, None)
    ys, xs = np.nonzero(d)
    sx, sy = width / THUMB_W, height / THUMB_H
    bbox = (int(xs.min() * sx), int(ys.min() * sy), int((xs.max() + 1) * sx), int((ys.max() + 1) * sy))
    return Change(score, bbox)


# ------------------------------------------------------------ visual anchors
@dataclass
class AnchorResult:
    ok: bool
    x: float
    y: float
    how: str              # 'unchanged' | 'relocated' | 'lost' | 'unverifiable'
    score: float = 0.0


def _patch(img: np.ndarray, x: float, y: float, hw: int, hh: int) -> tuple[np.ndarray, int, int]:
    h, w = img.shape
    x0, y0 = max(0, int(x) - hw), max(0, int(y) - hh)
    x1, y1 = min(w, int(x) + hw), min(h, int(y) + hh)
    return img[y0:y1, x0:x1], x0, y0


def anchor(grounded: np.ndarray, latest: np.ndarray, x: float, y: float,
           search: int = 260, same_mad: float = 4.0, min_corr: float = 0.86) -> AnchorResult:
    """Is the thing the model aimed at (x,y) in the *grounding* frame still at
    (x,y) in the *latest* frame?  If not, where did it go?

    1. Compare the patch around the target in both frames (mean abs diff).
    2. If it changed, template-match the old patch in a window of the latest
       frame (normalised cross-correlation) and require a unique, strong peak.
    """
    for hw, hh in ((56, 28), (110, 56)):
        tpl, tx0, ty0 = _patch(grounded, x, y, hw, hh)
        if tpl.size and tpl.std() >= 12:          # enough texture to anchor on
            break
    else:
        tpl, tx0, ty0 = _patch(grounded, x, y, 110, 56)
        cur, _, _ = _patch(latest, x, y, 110, 56)
        if cur.shape == tpl.shape and np.abs(cur.astype(np.int16) - tpl).mean() <= same_mad:
            return AnchorResult(True, x, y, "unchanged")
        return AnchorResult(False, x, y, "unverifiable")

    cur = latest[ty0:ty0 + tpl.shape[0], tx0:tx0 + tpl.shape[1]]
    mad = float(np.abs(cur.astype(np.int16) - tpl.astype(np.int16)).mean())
    if mad <= same_mad:
        return AnchorResult(True, x, y, "unchanged", 1.0)

    h, w = latest.shape
    sx0, sy0 = max(0, tx0 - search), max(0, ty0 - search)
    sx1, sy1 = min(w, tx0 + tpl.shape[1] + search), min(h, ty0 + tpl.shape[0] + search)
    window = latest[sy0:sy1, sx0:sx1]
    if window.shape[0] < tpl.shape[0] or window.shape[1] < tpl.shape[1]:
        return AnchorResult(False, x, y, "lost")
    res = cv2.matchTemplate(window, tpl, cv2.TM_CCOEFF_NORMED)
    _, best, _, loc = cv2.minMaxLoc(res)
    if best < min_corr:
        return AnchorResult(False, x, y, "lost", float(best))
    # uniqueness: suppress the peak and look for a runner-up
    th, tw = tpl.shape
    res2 = res.copy()
    cv2.rectangle(res2, (loc[0] - tw // 2, loc[1] - th // 2), (loc[0] + tw // 2, loc[1] + th // 2), -1.0, -1)
    second = float(res2.max()) if res2.size else -1.0
    if second > best - 0.04:
        return AnchorResult(False, x, y, "lost", float(best))   # ambiguous (e.g. repeated tiles)
    nx = sx0 + loc[0] + (x - tx0)
    ny = sy0 + loc[1] + (y - ty0)
    # the context matched; the exact spot we are about to click must match too
    inner_old, _, _ = _patch(grounded, x, y, 16, 10)
    inner_new, _, _ = _patch(latest, nx, ny, 16, 10)
    if inner_old.shape != inner_new.shape or \
            np.abs(inner_old.astype(np.int16) - inner_new.astype(np.int16)).mean() > 2 * same_mad:
        return AnchorResult(False, x, y, "lost", float(best))
    return AnchorResult(True, nx, ny, "relocated", float(best))


# --------------------------------------------------------------- model input
def model_image(jpeg: bytes, max_side: int = 768, quality: int = 70) -> tuple[bytes, int, int]:
    """Downscale a frame for the model.  Fewer pixels -> fewer image tokens ->
    shorter prefill -> lower time-to-first-token.  768 px fits a single tile
    for Gemini-class models (258 tokens) while keeping 14px UI text legible."""
    buf = np.frombuffer(jpeg, np.uint8)
    probe = cv2.imdecode(buf, cv2.IMREAD_REDUCED_COLOR_8)        # cheap size probe
    if probe is None:
        raise ValueError("undecodable frame")
    w, h = probe.shape[1] * 8, probe.shape[0] * 8
    s = min(1.0, max_side / max(w, h))
    # let libjpeg do most of the downscale in the DCT domain when it can
    flag = cv2.IMREAD_REDUCED_COLOR_2 if s <= 0.5 else cv2.IMREAD_COLOR
    im = cv2.imdecode(buf, flag)
    w, h = (im.shape[1] * 2, im.shape[0] * 2) if flag != cv2.IMREAD_COLOR else (im.shape[1], im.shape[0])
    tw, th = max(1, round(w * s)), max(1, round(h * s))
    if (im.shape[1], im.shape[0]) != (tw, th):
        im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return enc.tobytes(), tw, th
