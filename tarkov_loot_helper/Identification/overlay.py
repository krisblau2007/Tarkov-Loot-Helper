"""Transparent, click-through, always-on-top overlay that labels items.

After a one-time scan, a TrackerThread follows the inventory as it scrolls and
moves the boxes with their items. With auto-scan on, an AutoScanner feeds the
overlay instead (show_live / on_live_moved / on_live_cleared). The overlay also listens for mouse-wheel input (raw
input, which only observes the mouse and never delays it) so the boxes of the
panel under the cursor can be hidden the moment the wheel turns, instead of
waiting for the next screen capture to notice the move."""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

from PyQt6.QtCore import QRect, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from tarkov_loot_helper.Configuration.config import Settings
from tarkov_loot_helper.Identification.scanner import ScanResult
from tarkov_loot_helper.Identification.tracking import TrackerThread, build_columns, column_at

WDA_EXCLUDEFROMCAPTURE = 0x11  # Windows 10 2004+: window is left out of screenshots

# Raw input (mouse wheel)
WM_INPUT = 0x00FF
RID_INPUT = 0x10000003
RIM_TYPEMOUSE = 0
RIDEV_REMOVE = 0x00000001
RIDEV_INPUTSINK = 0x00000100  # receive input even when we aren't the foreground window
RI_MOUSE_WHEEL = 0x0400


class _RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [("usUsagePage", wintypes.USHORT), ("usUsage", wintypes.USHORT),
                ("dwFlags", wintypes.DWORD), ("hwndTarget", wintypes.HWND)]


class _RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [("dwType", wintypes.DWORD), ("dwSize", wintypes.DWORD),
                ("hDevice", wintypes.HANDLE), ("wParam", wintypes.WPARAM)]


class _RAWMOUSE(ctypes.Structure):
    _fields_ = [("usFlags", wintypes.USHORT), ("_pad", wintypes.USHORT),
                ("usButtonFlags", wintypes.USHORT), ("usButtonData", wintypes.USHORT),
                ("ulRawButtons", wintypes.ULONG), ("lLastX", wintypes.LONG), ("lLastY", wintypes.LONG),
                ("ulExtraInformation", wintypes.ULONG)]


class _RAWINPUT(ctypes.Structure):
    _fields_ = [("header", _RAWINPUTHEADER), ("mouse", _RAWMOUSE)]


def fmt_rub(v: int) -> str:
    if v >= 1_000_000:
        return f"{v / 1_000_000:.1f}M"
    if v >= 1000:
        return f"{v // 1000}k"
    return str(v)


class Overlay(QWidget):
    def __init__(self, settings: Settings):
        super().__init__()
        self.settings = settings
        self.result: ScanResult | None = None
        self.monitor: dict | None = None
        self.scale = 1.0  # physical px -> Qt logical px
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                            | Qt.WindowType.Tool | Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.timer = QTimer(self, singleShot=True, timeout=self.hide)
        # Current on-screen rect of each detection (None = scrolled out of view);
        # None until the tracker reports a move.
        self.rects: list | None = None
        self.capture_safe = False  # overlay excluded from screenshots?
        self.generation = 0        # bumped per shown result; drops stale tracker signals
        self.tracker = TrackerThread()
        self.tracker.moved.connect(self._on_moved)
        self.tracker.lost.connect(self._on_lost)
        # Instant hiding on mouse wheel: column layout of the current result, and
        # per column the number of the last wheel event over it. A column stays
        # hidden here until the tracker has seen that wheel event.
        self.columns: list = []
        self.det_col: list[int] = []
        self.wheel_seq = 0  # never reset, so old acknowledgements can't end a new hiding
        self.wheel_hidden: dict[int, int] = {}
        self.tracker_seen = 0
        self.raw_input = False
        # Auto-scan: the AutoScanner feeding this overlay (None = one-time scan mode)
        # and the serial number of the result shown.
        self.live = None
        self.live_serial = 0

    def can_exclude_from_capture(self) -> bool:
        """Can this window be left out of screen captures? (Needed for auto-scan.)"""
        return self._exclude_from_capture()

    # ---- window setup --------------------------------------------------------
    def _exclude_from_capture(self) -> bool:
        """Leave this window out of screen captures, so scans and scroll tracking
        never see our own boxes."""
        if sys.platform != "win32":
            return False
        try:
            return bool(ctypes.windll.user32.SetWindowDisplayAffinity(int(self.winId()), WDA_EXCLUDEFROMCAPTURE))
        except (AttributeError, OSError):
            return False

    def _set_raw_input(self, on: bool) -> None:
        """Start/stop receiving mouse raw input (WM_INPUT) on this window."""
        if sys.platform != "win32" or on == self.raw_input:
            return
        dev = _RAWINPUTDEVICE(0x01, 0x02,  # generic desktop / mouse
                              RIDEV_INPUTSINK if on else RIDEV_REMOVE,
                              int(self.winId()) if on else None)
        try:
            ok = ctypes.windll.user32.RegisterRawInputDevices(ctypes.byref(dev), 1, ctypes.sizeof(dev))
        except (AttributeError, OSError):
            ok = False
        self.raw_input = bool(ok) and on

    def nativeEvent(self, event_type, message):
        if self.raw_input and bytes(event_type) == b"windows_generic_MSG":
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_INPUT:
                self._on_raw_input(msg.lParam)
        # Never consumed: Qt handles the message as usual. (Returning the result of
        # super().nativeEvent() crashes PyQt6 when the window is created.)
        return False, 0

    def _on_raw_input(self, handle) -> None:
        data = _RAWINPUT()
        size = wintypes.UINT(ctypes.sizeof(data))
        got = ctypes.windll.user32.GetRawInputData(
            ctypes.c_void_p(handle), RID_INPUT, ctypes.byref(data), ctypes.byref(size),
            ctypes.sizeof(_RAWINPUTHEADER))
        if got in (0, -1, 0xFFFFFFFF) or data.header.dwType != RIM_TYPEMOUSE:
            return
        if data.mouse.usButtonFlags & RI_MOUSE_WHEEL:
            self._on_wheel()

    def _on_wheel(self) -> None:
        """The mouse wheel turned: hide the boxes of the panel under the cursor right
        away (the game is about to scroll it) and let the tracker know."""
        if not self.isVisible() or self.monitor is None:
            return
        pt = wintypes.POINT()
        if not ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return
        x, y = pt.x - self.monitor["left"], pt.y - self.monitor["top"]  # physical px, like the captures
        self.wheel_seq += 1
        (self.live or self.tracker).notify_wheel(x, y, self.wheel_seq)
        col = column_at(self.columns, x, y)
        if col >= 0 and self.settings.hide_while_scrolling:
            first = col not in self.wheel_hidden
            self.wheel_hidden[col] = self.wheel_seq
            if first:
                self.update()

    # ---- showing -------------------------------------------------------------
    def _display(self, result: ScanResult, monitor: dict) -> None:
        self.result = result
        self.monitor = dict(monitor)
        self.rects = None
        self.generation += 1
        self.wheel_hidden.clear()
        screen = self.screen()
        self.scale = 1.0 / (screen.devicePixelRatio() if screen else 1.0)
        self.setGeometry(int(monitor["left"] * self.scale), int(monitor["top"] * self.scale),
                         int(monitor["width"] * self.scale), int(monitor["height"] * self.scale))
        self.show()
        self.raise_()
        self.capture_safe = self._exclude_from_capture()
        self.update()

    def show_result(self, result: ScanResult, monitor: dict) -> None:
        """Show a one-time scan (and follow scrolling with our own tracker)."""
        self.live = None
        self._display(result, monitor)
        self._restart_timer()
        self.columns, self.det_col = [], []
        if self.settings.track_scrolling:
            if self.capture_safe:
                self.columns, self.det_col = build_columns(result, result.image.shape[:2])
                self.tracker.start(result, monitor, self.settings.tracking_fps, self.generation,
                                   self.settings.hide_while_scrolling)
                self._set_raw_input(self.settings.hide_while_scrolling)
            else:
                print("Scroll tracking disabled: the overlay can't be excluded from screen "
                      "captures on this system (needs Windows 10 version 2004 or newer).")

    def show_live(self, source, serial: int, result: ScanResult, monitor: dict) -> None:
        """Show a result from auto-scan. The AutoScanner does the tracking; the
        overlay stays up (no timer) until it reports the inventory gone."""
        self.tracker.stop()
        self.timer.stop()
        self.live, self.live_serial = source, serial
        self._display(result, monitor)
        self.columns, self.det_col = build_columns(result, result.image.shape[:2])
        self._set_raw_input(self.settings.hide_while_scrolling)

    def on_live_moved(self, serial: int, rects: list, wheel_seen: int) -> None:
        if self.live is None or serial != self.live_serial or not self.isVisible():
            return
        self._apply_rects(rects, wheel_seen)

    def on_live_cleared(self) -> None:
        if self.live is not None:
            self.live = None
            self.hide()

    def _restart_timer(self) -> None:
        if self.settings.overlay_seconds > 0 and self.live is None:
            self.timer.start(self.settings.overlay_seconds * 1000)

    def _on_moved(self, generation: int, rects: list, wheel_seen: int) -> None:
        if self.live is not None or generation != self.generation or not self.isVisible():
            return
        self._apply_rects(rects, wheel_seen)

    def _apply_rects(self, rects: list, wheel_seen: int) -> None:
        self.rects = rects
        self.tracker_seen = max(self.tracker_seen, wheel_seen)
        # the tracker now knows about these wheel events and hides/shows the boxes itself
        self.wheel_hidden = {c: s for c, s in self.wheel_hidden.items() if s > self.tracker_seen}
        self._restart_timer()  # the player is using the overlay: keep it up
        self.update()

    def _on_lost(self, generation: int) -> None:
        if self.live is None and generation == self.generation:
            self.hide()  # inventory closed or switched away

    def hideEvent(self, event) -> None:
        self.tracker.stop()
        self.timer.stop()
        self._set_raw_input(False)
        self.wheel_hidden.clear()
        super().hideEvent(event)

    def paintEvent(self, _event) -> None:
        if not self.result:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont("Segoe UI", 8, QFont.Weight.Bold)
        p.setFont(font)
        s = self.scale
        dets = self.result.detections
        # confident items first, then the uncertain guesses drawn on top
        order = [i for i, d in enumerate(dets) if d.item is not None]
        if self.settings.show_uncertain:
            order += [i for i, d in enumerate(dets) if d.item is None and d.guess is not None]
        for i in order:
            d = dets[i]
            if self.wheel_hidden and i < len(self.det_col) and self.det_col[i] in self.wheel_hidden:
                continue  # its panel is scrolling
            r = self.rects[i] if self.rects is not None else d.rect
            if r is None:
                continue  # scrolled out of view
            it = d.item or d.guess
            x, y, w, h = r
            rect = QRect(int(x * s), int(y * s), int(w * s), int(h * s))
            per_slot = d.price_per_slot if d.item else it.best_price // max(1, d.width * d.height)
            if d.item is None:
                color = QColor(150, 150, 150, 140)
            elif it.quest_needs:
                color = QColor(255, 200, 0)
            elif it.hideout_needs:
                color = QColor(80, 200, 255)
            elif per_slot >= self.settings.valuable_per_slot:
                color = QColor(60, 230, 90)
            else:
                color = QColor(200, 200, 200, 160)
            pen = QPen(color, 2)
            if d.item is None:
                pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawRect(rect.adjusted(1, 1, -1, -1))

            tags = ("Q " if it.quest_needs else "") + ("H " if it.hideout_needs else "")
            if d.item is None:
                label = f"? {it.short_name}"
            elif d.kind == "equipped":
                label = f"{tags}{it.short_name} {fmt_rub(it.best_price)}"
            else:
                label = f"{tags}{fmt_rub(per_slot)}/slot"
            band = QRect(rect.left() + 2, rect.bottom() - 15, rect.width() - 4, 14)
            p.fillRect(band, QColor(0, 0, 0, 190))
            p.setPen(color)
            p.drawText(band, Qt.AlignmentFlag.AlignCenter, label)
        p.end()
