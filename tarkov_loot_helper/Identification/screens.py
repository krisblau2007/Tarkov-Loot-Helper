"""Recognises the game screens that end a stash or raid session, from their titles.

  "DEPLOYING TO LOCATION" with a BACK button   -> raid loading, can still go back
  "DEPLOYING TO LOCATION" without BACK         -> raid loading, no return (stash session over)
  "RAID ENDED" (or an exit status title)       -> end of raid (raid session over)

Only two small strips are read (the title band at the top centre and the
button band at the bottom centre), so a check costs a few milliseconds.
"""
from __future__ import annotations

import numpy as np

from tarkov_loot_helper.Identification.ocr import read_lines
from tarkov_loot_helper.Identification.textmatch import normalise

DEPLOY_BACK = "deploy_back"           # raid loading, BACK still possible
DEPLOY_NO_RETURN = "deploy_no_return"  # raid loading, BACK gone
RAID_ENDED = "raid_ended"

_DEPLOYING = normalise("DEPLOYING TO LOCATION")
_RAID_ENDED = [normalise(t) for t in ("RAID ENDED", "KILLED IN ACTION", "MISSING IN ACTION",
                                      "RUN THROUGH", "LEFT THE ACTION", "SURVIVED")]
_BACK = normalise("BACK")


def _read(bgr: np.ndarray, x0: float, y0: float, x1: float, y1: float, scale: float = 1.0) -> str:
    h, w = bgr.shape[:2]
    crop = bgr[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    if crop.size == 0:
        return ""
    if crop.shape[0] < 120:  # small (e.g. low-resolution) captures: magnify for OCR
        scale = max(scale, 120 / crop.shape[0])
    return normalise(" ".join(line.text for line in read_lines(crop, scale)))


def detect_screen(bgr: np.ndarray) -> str | None:
    """One of DEPLOY_BACK, DEPLOY_NO_RETURN, RAID_ENDED, or None for any other screen."""
    title = _read(bgr, 0.25, 0.0, 0.75, 0.12)
    if not title:
        return None
    if _DEPLOYING in title:
        button = _read(bgr, 0.38, 0.88, 0.62, 0.97)
        return DEPLOY_BACK if _BACK in button else DEPLOY_NO_RETURN
    if any(t in title for t in _RAID_ENDED):
        return RAID_ENDED
    return None
