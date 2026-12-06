"""Auto-scan: keeps scanning the inventory by itself (toggled with the scan hotkey).

One background loop captures the screen several times a second and:

  1. Follows the current scan with a ScrollTracker, so boxes move with scrolling
     (and are hidden while a panel moves, like after a manual scan).
  2. Starts a new scan whenever the screen has stopped changing and looks
     different from the last scan (scrolled to new items, an item moved,
     a container opened...). Scans run in a separate thread so tracking carries
     on meanwhile, and use the tile caches (see cache.py), so only tiles that
     haven't been seen before are identified from scratch.
  3. While no inventory is on screen, checks a few times a second for the
     screens that clear the caches (see screens.py), at a lower capture rate.

Nothing is saved to disk. At most one capture and one scan image are held.
"""
from __future__ import annotations

import threading
import time
import traceback

import cv2
import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from tarkov_loot_helper.Configuration.config import Settings
from tarkov_loot_helper.Identification.cache import ScanCaches
from tarkov_loot_helper.Identification.screens import DEPLOY_NO_RETURN, RAID_ENDED, detect_screen
from tarkov_loot_helper.Identification.tracking import ScrollTracker

SMALL = 8              # downscale factor for change detection
PIXEL_DIFF = 12        # grey levels: smaller differences are noise
CHANGE_CELLS = 0.4     # changed area (in cells) that counts as "the screen changed"
SETTLE_SECONDS = 0.3   # the screen must be still this long before a scan starts
MIN_SCAN_GAP = 0.5     # s between the end of one scan and the start of the next
IDLE_FPS = 4.0         # capture rate while no inventory is shown
SCREEN_CHECK_SECONDS = 1.0  # how often to look for the cache-clearing screens


class _Scan:
    """One scan running in its own thread."""

    def __init__(self, bgr: np.ndarray, small: np.ndarray, settings: Settings, identifier, caches: ScanCaches):
        self.small = small
        self.result = None
        self.done = threading.Event()
        threading.Thread(target=self._run, args=(bgr, settings, identifier, caches),
                         daemon=True, name="auto-scan").start()

    def _run(self, bgr, settings, identifier, caches) -> None:
        from tarkov_loot_helper.Identification.scanner import scan_image
        try:
            self.result = scan_image(bgr, settings, identifier, caches)
        except Exception:  # noqa: BLE001 - a failed scan just means no new boxes
            traceback.print_exc()
        finally:
            self.done.set()


def _changed_pixels(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(cv2.absdiff(a, b) > PIXEL_DIFF))


class AutoScanner(QObject):
    """Signals carry a serial number per scan result, so the overlay can ignore
    updates meant for an older result."""
    result = pyqtSignal(int, object, object)  # serial, ScanResult, monitor dict
    moved = pyqtSignal(int, object, int)      # serial, list[Rect | None], wheel seq seen
    cleared = pyqtSignal()                    # no inventory on screen any more
    message = pyqtSignal(str)

    def __init__(self, settings: Settings, caches: ScanCaches):
        super().__init__()
        self.settings = settings
        self.caches = caches
        self.identifier = None  # may be replaced while running (prices reloaded)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._wheel: list[tuple[float, float, float, int]] = []

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def start(self, identifier) -> None:
        self.stop()
        self.identifier = identifier
        self._stop = threading.Event()
        with self._lock:
            self._wheel.clear()
        self._thread = threading.Thread(target=self._run, args=(self._stop,), daemon=True, name="auto-scanner")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.0)
        self._thread = None

    def notify_wheel(self, x: float, y: float, seq: int) -> None:
        """Mouse wheel turned at monitor-relative physical pixel (x, y). Thread-safe."""
        with self._lock:
            self._wheel.append((x, y, time.monotonic(), seq))

    # ---- the loop ------------------------------------------------------------
    def _run(self, stop: threading.Event) -> None:
        import mss
        try:
            with (getattr(mss, "MSS", None) or mss.mss)() as sct:
                monitors = sct.monitors
                idx = self.settings.monitor if self.settings.monitor < len(monitors) else 1
                monitor = dict(monitors[idx])
                region = {k: monitor[k] for k in ("left", "top", "width", "height")}
                self._loop(sct, region, monitor, stop)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self.message.emit("Auto-scan stopped after an error - see console for details.")
        finally:
            self.cleared.emit()

    def _loop(self, sct, region: dict, monitor: dict, stop: threading.Event) -> None:
        s = self.settings
        h, w = region["height"], region["width"]
        cell = s.cell_px(h)
        change_px = max(8, int(CHANGE_CELLS * (cell / SMALL) ** 2))
        tracker: ScrollTracker | None = None
        serial = 0
        last_rects, seen = None, 0
        prev_small = scanned_small = None
        still_since = time.monotonic()
        scan: _Scan | None = None
        last_scan_end = float("-inf")
        last_screen_check = float("-inf")
        last_screen = None
        no_return_count = 0

        while not stop.is_set():
            t0 = time.perf_counter()
            now = time.monotonic()
            with self._lock:
                wheel, self._wheel = self._wheel, []
            for x, y, when, seq in wheel:
                if tracker is not None:
                    tracker.wheel(x, y, when)
                seen = max(seen, seq)

            shot = sct.grab(region)
            bgra = np.asarray(shot)
            gray = cv2.cvtColor(bgra, cv2.COLOR_BGRA2GRAY)
            small = cv2.resize(gray, (w // SMALL, h // SMALL), interpolation=cv2.INTER_AREA)
            if prev_small is None or _changed_pixels(small, prev_small) >= change_px:
                still_since = now
            prev_small = small
            bgr = None

            # 1. keep the current boxes on their items
            if tracker is not None:
                rects = tracker.update(gray, now)
                if rects is None:  # inventory closed / switched away
                    tracker, last_rects = None, None
                    scanned_small = None  # scan it again when it reopens, even if unchanged
                    self.cleared.emit()
                elif rects != last_rects or wheel:
                    last_rects = list(rects)
                    self.moved.emit(serial, last_rects, seen)

            # 2. a scan has finished
            if scan is not None and scan.done.is_set():
                res, scanned_small, scan = scan.result, scan.small, None
                last_scan_end = now
                fresh = None
                if res is not None and res.grids:
                    fresh = ScrollTracker(res, s.tracking_fps, s.hide_while_scrolling, verify_boxes=True)
                    rects = fresh.update(gray, now)  # catch up with anything that moved during the scan
                    if rects is None or fresh.ui_gone:
                        fresh = None  # the inventory closed while the scan ran: don't show it
                        scanned_small = None
                if fresh is not None:
                    serial += 1
                    tracker = fresh
                    self.result.emit(serial, res, monitor)
                    last_rects = list(rects)
                    self.moved.emit(serial, last_rects, seen)
                elif tracker is not None:
                    tracker, last_rects = None, None
                    self.cleared.emit()
                res = None

            # 3. scan again once the screen has settled on something new
            if (scan is None and self.identifier is not None
                    and now - still_since >= SETTLE_SECONDS and now - last_scan_end >= MIN_SCAN_GAP
                    and (scanned_small is None or _changed_pixels(small, scanned_small) >= change_px)):
                bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
                scan = _Scan(bgr, small, s, self.identifier, self.caches)

            # 4. no inventory: watch for the screens that clear the caches
            if tracker is None and scan is None and now - last_screen_check >= SCREEN_CHECK_SECONDS:
                last_screen_check = now
                if bgr is None:
                    bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
                screen = detect_screen(bgr)
                no_return_count = no_return_count + 1 if screen == DEPLOY_NO_RETURN else 0
                if no_return_count == 2:  # seen twice in a row: not an OCR slip
                    self.caches.stash.clear()
                    print("Raid loading (no return): stash cache cleared.")
                if screen == RAID_ENDED and last_screen != RAID_ENDED:
                    self.caches.raid.clear()
                    print("Raid ended: raid cache cleared.")
                last_screen = screen

            del shot, bgra, bgr
            fps = s.tracking_fps if (tracker is not None or scan is not None) else min(IDLE_FPS, s.tracking_fps)
            stop.wait(max(0.0, 1.0 / max(1.0, fps) - (time.perf_counter() - t0)))
