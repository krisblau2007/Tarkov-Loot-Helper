"""Keeps overlay boxes on their items while the player scrolls.

After a scan the screen is re-captured several times a second. Each scrolling
panel ("column": the stash, the gear containers, the equipment slots, a loot
container...) is tracked on its own:

  1. Each column keeps a "content map": a tall grayscale picture of everything
     seen in that panel so far, starting with the scan. It is extended whenever
     new rows scroll into view.
  2. A frame-to-frame comparison gives a quick guess of how far the panel moved.
     The guess is then checked against the content map, which fixes small
     errors and the classic "one cell off" mistake (empty cells all look alike).
  3. If the guess doesn't fit (a very fast scroll moved further than the
     frame-to-frame search reaches), the whole content map is searched. If the
     position still can't be found, the column is "lost" and its boxes are
     hidden until the position is found again. A box is never shown in a place
     the tracker isn't sure about.
  4. Optionally (on by default) boxes are hidden while their panel is moving and
     shown again once it has stopped, so they can never trail behind their
     items. The overlay also reports mouse-wheel input (see Overlay) so a
     panel's boxes vanish as soon as the wheel turns, before the next capture.
  5. The rest of the screen (tab bar, panel headers, background) doesn't scroll.
     If it stops looking like the scan (inventory closed, tab switched), the
     tracker reports the screen as "lost".

The overlay window is excluded from screen captures (see Overlay), so its boxes
never show up in the frames compared here.

ScrollTracker is plain numpy/OpenCV and can be tested on saved screenshots;
TrackerThread runs it on live captures in a background thread.

Memory: one capture is held at a time (plus the previous frame for comparison).
Each content map is capped at MAX_MAP_ROWS rows. Nothing is written to disk.
Everything is released when tracking stops (overlay hidden or a new scan).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

Rect = tuple[int, int, int, int]

MIN_STRIP = 48       # px: shorter strips are too small to track reliably
MATCH_MIN = 0.5      # min correlation for a frame-to-frame shift to be trusted
VERIFY_MIN = 0.8     # min correlation of the strip with the content map to accept a position
STRONG = 0.95        # a nearby match this good is accepted without searching the whole map
WRONG_MAX = 0.5      # a settled strip matching the map worse than this is mispositioned
AMBIGUOUS = 0.02     # map-search peaks this close to the best are treated as ties
VISIBLE_MIN = 0.5    # min correlation for an item outside the scanned area to count as visible
LOST_MAX = 0.35      # if the non-scrolling UI correlates worse than this with the scan...
LOST_SECONDS = 0.7   # ...for this long, the inventory is gone
STATIC_SCALE = 4     # downscale factor for that check
SETTLE_SECONDS = 0.12  # a column that hasn't moved for this long is "settled"
MAX_MAP_ROWS = 16000   # cap on a content map's height (about 13 MB for a 1440p stash)


@dataclass
class Column:
    """One scrolling panel. The strip is the panel's scrolling area as seen in the
    scan (screen px). offset = how far its content has moved down since the scan.
    Content y = screen y - offset (so the scan's own rows have content y = screen y)."""
    x0: int
    y0: int
    x1: int
    y1: int
    offset: int = 0
    pitch: float = 0.0          # grid cell height in px (0 = unknown)
    map: np.ndarray | None = field(default=None, repr=False)  # content map rows
    map_top: int = 0            # content y of map row 0
    lost: bool = False          # position unknown: boxes hidden until found again
    unchecked: bool = False     # moved since its position was last checked at rest
    last_motion: float = float("-inf")  # time of the last move (or wheel input)

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def map_bottom(self) -> int:
        return self.map_top + (self.map.shape[0] if self.map is not None else 0)


def _inside_any(boxes, x: float, y: float) -> bool:
    return any(bx <= x <= bx + bw and by <= y <= by + bh for bx, by, bw, bh in boxes)


def build_columns(result, size: tuple[int, int]) -> tuple[list[Column], list[int]]:
    """Group the scanned grids and items into vertical columns: panels side by
    side scroll independently, and anything stacked in the same x range is
    assumed to be one scrolling panel. Returns the columns and, per detection,
    its column index (-1 = never moves, e.g. inside an inspect window)."""
    h, w = size
    windows = getattr(result, "windows", [])
    spans = []
    for g in result.grids:
        x, y, gw, gh = g.rect
        if not _inside_any(windows, x + gw / 2, y + gh / 2):
            spans.append((x, y, x + gw, y + gh, getattr(g, "pitch_y", 0) or 0))
    for d in result.detections:
        x, y, dw, dh = d.rect
        if not _inside_any(windows, x + dw / 2, y + dh / 2):
            spans.append((x, y, x + dw, y + dh, 0))
    spans.sort()
    merged: list[list[float]] = []
    for x0, y0, x1, y1, pitch in spans:
        if merged and x0 <= merged[-1][2] + 8:  # overlaps / touches the previous column in x
            m = merged[-1]
            m[1], m[2], m[3], m[4] = min(m[1], y0), max(m[2], x1), max(m[3], y1), max(m[4], pitch)
        else:
            merged.append([x0, y0, x1, y1, pitch])
    columns = [Column(int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1)), pitch=float(p))
               for x0, y0, x1, y1, p in merged]

    det_col = []
    for d in result.detections:
        x, y, dw, dh = d.rect
        cx, cy = x + dw / 2, y + dh / 2
        idx = -1
        if not _inside_any(windows, cx, cy):
            for i, c in enumerate(columns):
                if c.x0 <= cx <= c.x1 and c.height >= MIN_STRIP:
                    idx = i
                    break
        det_col.append(idx)
    return columns, det_col


def column_at(columns, x: float, y: float | None = None) -> int:
    """Index of the column containing screen point (x, y), or -1."""
    for i, c in enumerate(columns):
        if c.height >= MIN_STRIP and c.x0 <= x <= c.x1 and (y is None or c.y0 - 60 <= y <= c.y1 + 60):
            return i
    return -1


def _best_row(res: np.ndarray, centre: float) -> tuple[int, float]:
    """Best row of a 1-column matchTemplate result; near-ties go to the row closest
    to `centre` (empty grid cells repeat every cell, so far peaks can tie)."""
    res = res[:, 0]
    penalty = 1e-4 * np.abs(np.arange(len(res)) - centre)
    i = int(np.argmax(res - penalty))
    return i, float(res[i])


def _shrink(img: np.ndarray, f: int) -> np.ndarray:
    if f == 1:
        return img
    return cv2.resize(img, (max(1, img.shape[1] // f), max(1, img.shape[0] // f)), interpolation=cv2.INTER_AREA)


def frame_shift(prev: np.ndarray, cur: np.ndarray, max_shift: int) -> int | None:
    """How far the content of strip `prev` moved down in `cur` (both grayscale, same
    size), or None if it can't be told (no texture, or the content changed)."""
    h = prev.shape[0]
    m = min(max_shift, int(h * 0.4))
    # coarse search at reduced resolution...
    f = 4 if h >= 400 else 2
    p2, c2 = _shrink(prev, f), _shrink(cur, f)
    m2 = m // f
    tmpl = p2[m2:p2.shape[0] - m2]
    if tmpl.shape[0] < 8 or float(tmpl.std()) < 2.0:
        return None
    i, score = _best_row(cv2.matchTemplate(c2, tmpl, cv2.TM_CCOEFF_NORMED), m2)
    if score < MATCH_MIN:
        return None
    dy = f * (i - m2)
    # ...then refine to the exact pixel
    lo, hi = dy - f, dy + f
    r = max(abs(lo), abs(hi))
    if h - 2 * r < 16:
        return dy
    tmpl = prev[r:h - r]
    i, _ = _best_row(cv2.matchTemplate(cur[r + lo:h - r + hi], tmpl, cv2.TM_CCOEFF_NORMED), -lo)
    return lo + i


def _ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    """Normalised correlation of two same-size patches (only where mask is set);
    None if either is flat."""
    if mask is not None:
        a, b = a[mask], b[mask]
    a = a.astype(np.float32) - a.mean()
    b = b.astype(np.float32) - b.mean()
    na, nb = float(np.sqrt((a * a).sum())), float(np.sqrt((b * b).sum()))
    if na < 1e-3 * a.size or nb < 1e-3 * b.size:
        return None
    return float((a * b).sum() / (na * nb))


class ScrollTracker:
    """Follows the scanned items through later screenshots of the same monitor."""

    def __init__(self, result, fps: float = 15.0, hide_moving: bool = False, verify_boxes: bool = False):
        # verify_boxes: hide a box whenever its tile no longer looks like the scanned
        # item (moved away, picked up, covered). Used by auto-scan, which rescans soon after.
        self.ref = cv2.cvtColor(result.image, cv2.COLOR_BGR2GRAY)
        self.size = self.ref.shape[:2]
        self.detections = result.detections
        self.columns, self.det_col = build_columns(result, self.size)
        for c in self.columns:
            c.map = self.ref[c.y0:c.y1, c.x0:c.x1].copy()
            c.map_top = c.y0
        self.hide_moving = hide_moving
        self.verify_boxes = verify_boxes
        self.prev = self.ref     # last capture that showed the inventory
        self.ui_gone = False     # the latest capture doesn't show the inventory
        self.lost_ticks = 0
        self._verified: dict[int, tuple] = {}  # detection -> (position, pixels, visible)
        self.lost_limit = max(3, int(LOST_SECONDS * fps))
        self.rects: list[Rect | None] = [d.rect for d in self.detections]
        # The non-scrolling part of the screen: everything outside the panels.
        h, w = self.size
        static = np.ones(self.size, np.uint8)
        for c in self.columns:
            static[c.y0:c.y1, c.x0:c.x1] = 0
        small = (w // STATIC_SCALE, h // STATIC_SCALE)
        self.static_mask = cv2.resize(static, small, interpolation=cv2.INTER_NEAREST) > 0
        self.static_ref = cv2.resize(self.ref, small, interpolation=cv2.INTER_AREA)

    # ---- input -------------------------------------------------------------
    def wheel(self, x: float, y: float, now: float) -> None:
        """Mouse-wheel input at screen point (x, y): the panel under the cursor is
        about to move, so treat it as moving from now on."""
        i = column_at(self.columns, x, y)
        if i >= 0:
            self.columns[i].last_motion = now
            self.columns[i].unchecked = True

    def still_open(self, gray: np.ndarray) -> bool:
        """Does the non-scrolling UI still look like it did in the scan?"""
        if self.static_mask.sum() < 1000:
            return True  # panels cover (nearly) everything: can't tell
        small = cv2.resize(gray, self.static_ref.shape[::-1], interpolation=cv2.INTER_AREA)
        score = _ncc(self.static_ref, small, self.static_mask)
        return score is None or score >= LOST_MAX

    def update(self, gray: np.ndarray, now: float | None = None) -> list[Rect | None] | None:
        """Process one grayscale capture. Returns each detection's rect on screen now
        (None = not visible), or None if the inventory is no longer on screen."""
        if now is None:
            now = time.monotonic()
        if gray.shape[:2] != self.size:
            return None
        if cv2.norm(gray, self.prev, cv2.NORM_INF) != 0:
            self.ui_gone = not self.still_open(gray)
            if not self.ui_gone:
                for c in self.columns:
                    if c.height >= MIN_STRIP:
                        self._track(c, self.prev[c.y0:c.y1, c.x0:c.x1], gray[c.y0:c.y1, c.x0:c.x1], now)
                self.prev = gray
        if self.ui_gone:
            # Inventory closed, or a transition: hide every box at once (don't track
            # garbage); after LOST_SECONDS of this it is gone for good.
            self.lost_ticks += 1
            if self.lost_ticks >= self.lost_limit:
                return None
            self.rects = [None] * len(self.detections)
            return self.rects
        self.lost_ticks = 0
        # Check positions of columns that have come to rest (also when nothing changed).
        for c in self.columns:
            if c.unchecked and not c.lost and now - c.last_motion >= SETTLE_SECONDS:
                self._check_at_rest(c, gray[c.y0:c.y1, c.x0:c.x1])
        self.rects = self._place(gray, now)
        return self.rects

    # ---- tracking ----------------------------------------------------------
    def _track(self, c: Column, prev: np.ndarray, cur: np.ndarray, now: float) -> None:
        if cv2.norm(cur, prev, cv2.NORM_INF) == 0:
            return  # this panel didn't change
        if c.lost:
            found = self._search_map(c, cur, c.offset)
            if found is not None:
                self._moved(c, found[0], cur, now)
            return
        dy = frame_shift(prev, cur, max_shift=int(c.height * 0.4))
        if dy == 0:
            return  # changed in place (hover highlight, tooltip, item moved)
        guess = c.offset + (dy or 0)
        # Check the guess against the content map (within a little over a cell).
        reach = int(max(8, 1.25 * c.pitch if c.pitch else 0.1 * c.height))
        verified = self._match_map(c, cur, guess, reach)
        if verified is not None and verified[1] >= STRONG:
            self._moved(c, verified[0], cur, now)
            return
        # Not a clear fit: rows of identical items can make a wrong position look
        # good, so also search the whole map and keep whichever fits best.
        found = self._search_map(c, cur, guess)
        if verified is not None and verified[1] >= VERIFY_MIN and (found is None or found[1] <= verified[1]):
            found = verified
        if found is not None:
            self._moved(c, found[0], cur, now)
        elif verified is None and dy is not None:
            # Too little of the strip overlaps the map to check: trust the frame match.
            self._moved(c, guess, cur, now)
        else:
            c.lost = True  # don't show boxes in a place we aren't sure about
            c.last_motion = now

    def _moved(self, c: Column, offset: int, cur: np.ndarray, now: float) -> None:
        if offset != c.offset or c.lost:
            c.last_motion = now
            c.unchecked = True
        c.offset = offset
        c.lost = False
        self._extend_map(c, cur)

    def _check_at_rest(self, c: Column, cur: np.ndarray) -> None:
        """The column has stopped: line it up with the content map exactly, so small
        errors can't add up."""
        c.unchecked = False
        reach = int(max(8, 0.6 * c.pitch if c.pitch else 0.05 * c.height))
        m = self._match_map(c, cur, c.offset, reach, coarse=1 if reach <= 12 else 2)
        if m is None:
            return
        offset, score = m
        if score >= VERIFY_MIN:
            c.offset = offset
            self._extend_map(c, cur)
            return
        found = self._search_map(c, cur, c.offset)
        if found is not None:
            c.offset = found[0]
            self._extend_map(c, cur)
        elif score < WRONG_MAX:
            c.lost = True  # clearly not where we think it is

    def _match_map(self, c: Column, cur: np.ndarray, guess: int, reach: int,
                   coarse: int = 4) -> tuple[int, float] | None:
        """Best offset within guess +- reach, matching the content map against the
        current strip. None if too little of the strip is covered by the map."""
        h = c.height
        # content rows that are on screen at offset `guess` and present in the map,
        # shrunk by `reach` so they stay on screen for every offset searched
        a = max(c.y0 - guess, c.map_top) + reach
        b = min(c.y1 - guess, c.map_bottom) - reach
        if b - a < max(32, h // 5):
            return None
        tmpl = c.map[a - c.map_top:b - c.map_top]
        if float(tmpl.std()) < 2.0:
            return None
        s0 = a + guess - reach - c.y0  # strip row where the search window starts
        window = cur[s0:s0 + (b - a) + 2 * reach]
        f = coarse if reach >= 2 * coarse else 1
        i, score = _best_row(cv2.matchTemplate(_shrink(window, f), _shrink(tmpl, f), cv2.TM_CCOEFF_NORMED),
                             reach / f)
        if f > 1:  # refine to the exact pixel
            lo = max(0, i * f - f)
            hi = min(window.shape[0] - tmpl.shape[0], i * f + f)
            j, score = _best_row(cv2.matchTemplate(window[lo:hi + tmpl.shape[0]], tmpl, cv2.TM_CCOEFF_NORMED),
                                 i * f - lo)
            i = lo + j
        return guess + i - reach, score

    def _search_map(self, c: Column, cur: np.ndarray, guess: int) -> tuple[int, float] | None:
        """Find the strip anywhere in the content map. The strip is cut into four
        bands, each searched on its own: after a big jump only part of the strip may
        still show content the map has seen. Returns (offset, score), or None if not
        found or ambiguous."""
        h = c.height
        band_h = max(32, h // 4)
        if c.map.shape[0] < band_h + 8:
            return None
        f = 4 if band_h >= 160 else 2
        small_map = _shrink(c.map, f)
        limit = max(c.pitch / 2, 8)
        candidates: set[int] = set()
        for s in range(0, h - band_h + 1, max(1, (h - band_h) // 3)):
            band = cur[s:s + band_h]
            if float(band.std()) < 2.0:
                continue
            res = cv2.matchTemplate(small_map, _shrink(band, f), cv2.TM_CCOEFF_NORMED)[:, 0]
            best = float(res.max())
            if best < VERIFY_MIN - 0.1:
                continue  # this band shows content the map hasn't seen
            # Rows tied with the best (more than a few rows apart) make a band ambiguous
            # (e.g. a band of empty cells); then only a tie close to the guess is used.
            near = np.flatnonzero(res >= best - AMBIGUOUS)
            peaks = [int(near[0])]
            for r in near[1:]:
                if r - peaks[-1] > 2:
                    peaks.append(int(r))
                elif res[r] > res[peaks[-1]]:
                    peaks[-1] = int(r)
            offsets = [c.y0 + s - (c.map_top + p * f) for p in peaks]
            if len(offsets) > 1:
                offsets = [o for o in offsets if abs(o - guess) <= limit]
                if len(offsets) != 1:
                    continue
            candidates.add(offsets[0])
        # Check each candidate against everything the strip and the map share.
        best = None
        for o in sorted(candidates, key=lambda o: abs(o - guess)):
            m = self._match_map(c, cur, o, 2 * f, coarse=2)
            if m is not None and m[1] >= VERIFY_MIN and (best is None or m[1] > best[1] + 1e-3):
                best = m
        return best

    def _extend_map(self, c: Column, cur: np.ndarray) -> None:
        """Add rows of the strip that scrolled in from beyond the content map."""
        top, bottom = c.y0 - c.offset, c.y1 - c.offset  # content rows on screen now
        if c.map.shape[0] >= MAX_MAP_ROWS or bottom < c.map_top or top > c.map_bottom:
            return  # map full, or no overlap (the map must stay one continuous picture)
        parts = []
        if top < c.map_top:
            parts.append(cur[:c.map_top - top])
        parts.append(c.map)
        if bottom > c.map_bottom:
            parts.append(cur[c.map_bottom - top:])
        if len(parts) > 1:
            c.map_top = min(c.map_top, top)
            c.map = np.vstack(parts)

    def _place(self, gray: np.ndarray, now: float) -> list[Rect | None]:
        """Where each detection is now (None = not visible)."""
        h, _ = self.size
        rects: list[Rect | None] = []
        for i, (d, ci) in enumerate(zip(self.detections, self.det_col)):
            x, y, w, dh = d.rect
            if ci < 0:  # doesn't scroll
                if self.verify_boxes:
                    rects.append(d.rect if self._visible(i, d.rect, gray, y) else None)
                else:
                    rects.append(d.rect)
                continue
            c = self.columns[ci]
            if c.lost or (self.hide_moving and now - c.last_motion < SETTLE_SECONDS):
                rects.append(None)  # moving, or position unknown
                continue
            ny = y + c.offset
            if ny < 0 or ny + dh > h:
                rects.append(None)  # (partly) off the screen
                continue
            if not self.verify_boxes and (c.offset == 0 or (c.y0 <= ny and ny + dh <= c.y1)):
                # Unmoved, or moved within the area known to scroll: the item is
                # there. (Not checked: a tooltip or hover highlight over it would
                # make the box flicker.)
                rects.append((x, ny, w, dh))
                continue
            # Moved past the scanned area (or verify_boxes): shown only while the item
            # can still be seen (the panel may reach further than the scan showed).
            rects.append((x, ny, w, dh) if self._visible(i, d.rect, gray, ny) else None)
        return rects

    def _visible(self, i: int, rect: Rect, gray: np.ndarray, ny: int) -> bool:
        """Does detection i's scanned tile still look like the screen at height ny?
        Remembered until those screen pixels change."""
        x, y, w, h = rect
        patch = gray[ny:ny + h, x:x + w]
        cached = self._verified.get(i)
        if cached is not None and cached[0] == ny and np.array_equal(cached[1], patch):
            return cached[2]
        score = _ncc(self.ref[y:y + h, x:x + w], patch)
        ok = score is not None and score >= VISIBLE_MIN  # flat (e.g. empty, black): not there
        self._verified[i] = (ny, patch.copy(), ok)
        return ok


class TrackerThread(QObject):
    """Runs a ScrollTracker on live captures until stopped. Signals carry the
    generation passed to start(), so results from an older scan can be ignored.
    `moved` also carries the number of the last wheel event the tracker has taken
    into account, so the overlay knows when its own instant hiding can end."""
    moved = pyqtSignal(int, object, int)  # generation, list[Rect | None], wheel seq seen
    lost = pyqtSignal(int)                # generation

    def __init__(self):
        super().__init__()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._wheel: list[tuple[float, float, float, int]] = []  # (x, y, time, seq)

    def start(self, result, monitor: dict, fps: float, generation: int, hide_moving: bool) -> None:
        self.stop(wait=True)
        self._stop = threading.Event()
        with self._lock:
            self._wheel.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="scroll-tracker",
            args=(result, dict(monitor), max(1.0, fps), generation, hide_moving, self._stop))
        self._thread.start()

    def stop(self, wait: bool = False) -> None:
        """Stop tracking. With wait, also wait (briefly) for the thread to exit so
        two trackers (and their screenshots) never exist at once."""
        self._stop.set()
        t = self._thread
        if wait and t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        if t is not None and not t.is_alive():
            self._thread = None

    def notify_wheel(self, x: float, y: float, seq: int) -> None:
        """Mouse wheel turned at monitor-relative physical pixel (x, y). Thread-safe."""
        with self._lock:
            self._wheel.append((x, y, time.monotonic(), seq))

    def _run(self, result, monitor: dict, fps: float, generation: int, hide_moving: bool,
             stop: threading.Event) -> None:
        import mss
        try:
            tracker = ScrollTracker(result, fps, hide_moving)
            region = {k: monitor[k] for k in ("left", "top", "width", "height")}
            period = 1.0 / fps
            last, seen = tracker.rects, 0
            with (getattr(mss, "MSS", None) or mss.mss)() as sct:
                while not stop.is_set():
                    t0 = time.perf_counter()
                    with self._lock:
                        wheel, self._wheel = self._wheel, []
                    for x, y, when, seq in wheel:
                        tracker.wheel(x, y, when)
                        seen = max(seen, seq)
                    shot = sct.grab(region)
                    gray = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2GRAY)
                    del shot  # free the raw BGRA capture now; only the gray copy is kept
                    rects = tracker.update(gray)
                    if stop.is_set():
                        break
                    if rects is None:
                        self.lost.emit(generation)
                        break
                    if rects != last or wheel:
                        last = list(rects)
                        self.moved.emit(generation, last, seen)
                    stop.wait(max(0.0, period - (time.perf_counter() - t0)))
        except Exception:  # noqa: BLE001 - tracking is optional; the static overlay still works
            import traceback
            traceback.print_exc()
