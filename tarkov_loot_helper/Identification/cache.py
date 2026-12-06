"""Remembers which item each inventory tile was identified as, so repeated scans
(auto-scan after every scroll or change) don't identify the same tiles again.

A tile is looked up by its size, the text OCR read on it, and a small picture of
it: a tile that reads and looks the same is the same item. Tiles partly hidden
(e.g. under a tooltip) are never cached.

There are two caches: one for the stash (cleared when the raid loading screen
can no longer be left) and one for raids (cleared on the end-of-raid screen).
Which one a scan uses depends on whether the main menu bar (Flea Market,
Traders...) is on screen: it is shown in the stash but not in a raid.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from tarkov_loot_helper.Identification.textmatch import normalise

THUMB = 12             # thumbnail pixels per cell
SAME_TILE = 0.92       # min thumbnail correlation to count as the same tile
MAX_ENTRIES = 6000     # per cache (thumbnails are ~1-3 KB each)
_MENU_BAR = {normalise(t) for t in ("FLEA MARKET", "TRADERS", "MAIN MENU", "HIDEOUT", "HANDBOOK")}


def thumbnail(crop: np.ndarray, w: int, h: int) -> np.ndarray:
    """Zero-mean, unit-length vector of a small colour copy of the tile."""
    t = cv2.resize(crop, (w * THUMB, h * THUMB), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean()
    return t / (float(np.linalg.norm(t)) + 1e-6)


@dataclass
class CachedTile:
    thumb: np.ndarray
    name_text: str     # final name text (after any magnified re-read)
    guess: object      # Item | None
    score: float
    method: str


class TileCache:
    def __init__(self, name: str):
        self.name = name
        self._tiles: dict[tuple, list[CachedTile]] = {}
        self._count = 0
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    @staticmethod
    def key(w: int, h: int, name_text: str, caliber_text: str, capacity: int) -> tuple:
        return w, h, normalise(name_text), normalise(caliber_text), capacity

    def get(self, key: tuple, thumb: np.ndarray) -> CachedTile | None:
        with self._lock:
            for entry in self._tiles.get(key, ()):
                if float(entry.thumb @ thumb) >= SAME_TILE:
                    self.hits += 1
                    return entry
            self.misses += 1
            return None

    def put(self, key: tuple, entry: CachedTile) -> None:
        with self._lock:
            if self._count >= MAX_ENTRIES:
                self._tiles.clear()  # rare: start over rather than grow without limit
                self._count = 0
            self._tiles.setdefault(key, []).append(entry)
            self._count += 1

    def clear(self) -> None:
        with self._lock:
            self._tiles.clear()
            self._count = 0
            self.hits = self.misses = 0

    def __len__(self) -> int:
        return self._count


class ScanCaches:
    """The stash and raid tile caches."""

    def __init__(self):
        self.stash = TileCache("stash")
        self.raid = TileCache("raid")

    def for_screen(self, lines) -> TileCache:
        """The stash cache if the main menu bar is visible, else the raid cache."""
        texts = {normalise(line.text) for line in lines}
        found = sum(1 for t in _MENU_BAR if any(t in x for x in texts))
        return self.stash if found >= 2 else self.raid
