"""System-tray application: the scan hotkey turns auto-scan on/off; the overlay shows the results."""
from __future__ import annotations

import sys
import threading
import traceback
from datetime import datetime

import cv2
import keyboard
from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtGui import QAction, QActionGroup, QColor, QIcon, QPixmap
from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from tarkov_loot_helper.Application import api

from tarkov_loot_helper.Identification import export
from tarkov_loot_helper.Identification.autoscan import AutoScanner
from tarkov_loot_helper.Identification.cache import ScanCaches
from tarkov_loot_helper.Identification.capture import grab
from tarkov_loot_helper.Configuration.config import DEBUG_DIR, Settings
from tarkov_loot_helper.Identification.identify import Identifier
from tarkov_loot_helper.Identification.overlay import Overlay
from tarkov_loot_helper.Identification.scanner import render_debug, scan_image
from tarkov_loot_helper.Configuration.settings_dialog import SettingsDialog

UI_SCALE_PRESETS = [0.75, 0.85, 1.0, 1.1, 1.25, 1.5]


class Bridge(QObject):
    scan_requested = pyqtSignal()
    debug_requested = pyqtSignal()
    scan_done = pyqtSignal(object, object)
    message = pyqtSignal(str)


class App:
    def __init__(self):
        self.qt = QApplication(sys.argv)
        # Hand the interpreter between threads every 0.5 ms (default 5 ms). A running
        # scan is pure-Python heavy; with the default it starves the capture loop and
        # boxes lag (or linger after the inventory closes) for up to a few seconds.
        sys.setswitchinterval(0.0005)
        self.qt.setQuitOnLastWindowClosed(False)
        self.settings = Settings.load()
        self.identifier: Identifier | None = None
        self.last_result = None
        self.scanning = False

        # Tiles identified so far (stash and raid), shared by auto-scan and one-time scans.
        self.caches = ScanCaches()

        self.bridge = Bridge()
        self.bridge.scan_requested.connect(self.toggle_auto)
        self.bridge.debug_requested.connect(self.save_debug_images)
        self.bridge.scan_done.connect(self.on_scan_done)
        self.bridge.message.connect(lambda m: self.tray.showMessage("Tarkov Loot Helper", m))

        self.overlay = Overlay(self.settings)
        self.auto = AutoScanner(self.settings, self.caches)
        self.auto.result.connect(self.on_auto_result)
        self.auto.moved.connect(self.overlay.on_live_moved)
        self.auto.cleared.connect(self.overlay.on_live_cleared)
        self.auto.message.connect(lambda m: self.tray.showMessage("Tarkov Loot Helper", m))
        self.qt.aboutToQuit.connect(self.auto.stop)
        self._build_tray()
        self._bind_hotkeys()
        threading.Thread(target=self._load_data, daemon=True).start()

    # ---- setup -------------------------------------------------------------
    def _build_tray(self):
        pix = QPixmap(32, 32)
        pix.fill(QColor(200, 170, 60))
        self.tray = QSystemTrayIcon(QIcon(pix))
        menu = QMenu()
        self.auto_action = QAction(f"Auto-scan ({self.settings.scan_hotkey.upper()})", menu, checkable=True)
        self.auto_action.triggered.connect(lambda on: self.set_auto(on))
        menu.addAction(self.auto_action)
        menu.addAction("Scan once", self.start_scan)
        menu.addAction("Export last scan", self.export_last)

        scale_menu = menu.addMenu("UI scale")
        self.scale_group = QActionGroup(scale_menu)
        for v in UI_SCALE_PRESETS:
            act = QAction(f"{v:.2f}", scale_menu, checkable=True)
            act.setChecked(abs(v - self.settings.ui_scale) < 1e-3)
            act.triggered.connect(lambda _=False, v=v: self.set_ui_scale(v))
            self.scale_group.addAction(act)
            scale_menu.addAction(act)

        menu.addAction("Hide overlay", self.overlay.hide)
        self.debug_action = menu.addAction(f"Save debug images ({self.settings.debug_hotkey.upper()})",
                                           self.save_debug_images)
        menu.addAction("Refresh prices", lambda: threading.Thread(
            target=self._load_data, args=(True,), daemon=True).start())
        menu.addAction("Settings...", self.open_settings)
        menu.addSeparator()
        menu.addAction("Quit", self.qt.quit)
        self.tray.setContextMenu(menu)
        self.tray.setToolTip("Tarkov Loot Helper")
        self.tray.show()

    def _bind_hotkeys(self):
        # Remove only hotkeys we registered: keyboard.unhook_all_hotkeys() crashes
        # (no 'blocking_hotkeys' attribute) if called before any hotkey exists.
        for handle in getattr(self, "_hotkeys", []):
            try:
                keyboard.remove_hotkey(handle)
            except (KeyError, ValueError):
                pass
        self._hotkeys = [
            keyboard.add_hotkey(self.settings.scan_hotkey, self.bridge.scan_requested.emit),
            keyboard.add_hotkey(self.settings.debug_hotkey, self.bridge.debug_requested.emit),
        ]

    def _load_data(self, force: bool = False):
        try:
            self.bridge.message.emit("Loading item data from tarkov.dev...")
            try:
                self.settings.refresh_api_options(force)
            except Exception:  # noqa: BLE001 - keep using saved options
                pass
            items = api.load_items(self.settings.game_mode, force=force, language=self.settings.language)
            self.identifier = Identifier(items)
            # cached tiles point at the old item objects (old prices): start over
            self.caches.stash.clear()
            self.caches.raid.clear()
            self.auto.identifier = self.identifier
            self.bridge.message.emit(
                f"Ready: {len(items)} items. Press {self.settings.scan_hotkey.upper()} to turn auto-scan on.")
        except Exception as e:  # noqa: BLE001
            self.bridge.message.emit(f"Failed to load item data: {e}")

    # ---- actions -----------------------------------------------------------
    def set_ui_scale(self, v: float):
        self.settings.ui_scale = v
        self.settings.save()
        self.bridge.message.emit(f"UI scale set to {v:.2f}")

    def toggle_auto(self):
        self.set_auto(not self.auto.running)

    def set_auto(self, on: bool):
        """Turn auto-scan on or off."""
        if on == self.auto.running:
            self.auto_action.setChecked(on)
            return
        if on:
            if self.identifier is None:
                self.bridge.message.emit("Item data is still loading, try again in a moment.")
                on = False
            elif not self.overlay.can_exclude_from_capture():
                self.bridge.message.emit("Auto-scan needs Windows 10 version 2004 or newer.")
                on = False
            else:
                self.overlay.hide()
                self.auto.start(self.identifier)
                self.bridge.message.emit("Auto-scan on: open your inventory. "
                                         f"Press {self.settings.scan_hotkey.upper()} again to stop.")
        else:
            self.auto.stop()
            self.overlay.on_live_cleared()
            self.overlay.hide()
            self.bridge.message.emit("Auto-scan off.")
        self.auto_action.setChecked(on)

    def on_auto_result(self, serial, result, monitor):
        self.last_result = result
        self.overlay.show_live(self.auto, serial, result, monitor)

    def open_settings(self):
        old_mode = (self.settings.game_mode, self.settings.language)
        if SettingsDialog(self.settings).exec():
            self._bind_hotkeys()
            self.auto_action.setText(f"Auto-scan ({self.settings.scan_hotkey.upper()})")
            self.debug_action.setText(f"Save debug images ({self.settings.debug_hotkey.upper()})")
            for act in self.scale_group.actions():
                act.setChecked(abs(float(act.text()) - self.settings.ui_scale) < 1e-3)
            if (self.settings.game_mode, self.settings.language) != old_mode:
                threading.Thread(target=self._load_data, daemon=True).start()

    def start_scan(self):
        """One scan now (tray menu). Not needed while auto-scan is on."""
        if self.scanning or self.auto.running:
            return
        if self.identifier is None:
            self.bridge.message.emit("Item data is still loading, try again in a moment.")
            return
        self.scanning = True
        self.overlay.hide()  # don't capture our own overlay
        threading.Thread(target=self._scan_worker, daemon=True).start()

    def _scan_worker(self):
        try:
            img, mon = grab(self.settings.monitor)
            result = scan_image(img, self.settings, self.identifier, self.caches)
            self.bridge.scan_done.emit(result, mon)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self.bridge.message.emit("Scan failed - see console for details.")
            self.bridge.scan_done.emit(None, None)

    def save_debug_images(self):
        """Save the screen as it is now plus an annotated scan of it to debug/ (hotkey)."""
        if self.identifier is None:
            self.bridge.message.emit("Item data is still loading, try again in a moment.")
            return
        threading.Thread(target=self._debug_worker, daemon=True).start()

    def _debug_worker(self):
        try:
            img, _ = grab(self.settings.monitor)  # the overlay is left out of captures
            DEBUG_DIR.mkdir(exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(str(DEBUG_DIR / f"{stamp}_raw.png"), img)  # first, in case the scan fails
            result = scan_image(img, self.settings, self.identifier, self.caches)
            cv2.imwrite(str(DEBUG_DIR / f"{stamp}_annotated.png"), render_debug(result))
            print(f"Debug images saved: debug/{stamp}_raw.png, debug/{stamp}_annotated.png")
            self.bridge.message.emit(f"Debug images saved (debug/{stamp}_*.png)")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self.bridge.message.emit("Saving debug images failed - see console for details.")

    def on_scan_done(self, result, mon):
        self.scanning = False
        if result is None:
            return
        self.last_result = result
        if not result.grids:
            self.bridge.message.emit("No inventory grid found. Check the UI scale setting.")
            return
        self.overlay.show_result(result, mon)
        total = sum(d.item.best_price for d in result.identified)
        print(f"Scan: {len(result.grids)} grids, {len(result.detections)} items, "
              f"{len(result.identified)} identified, ~{total:,} RUB")

    def export_last(self):
        if not self.last_result:
            self.bridge.message.emit("Nothing scanned yet.")
            return
        csv_path, _ = export.export(self.last_result)
        self.bridge.message.emit(f"Exported to {csv_path}")

    def run(self) -> int:
        return self.qt.exec()
