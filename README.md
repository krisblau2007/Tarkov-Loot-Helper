# Tarkov Loot Helper

Screen-based inventory scanner for Escape From Tarkov. Turn on auto-scan with a
hotkey, and whenever an inventory is open (stash, backpack, rig, pockets,
containers, loot screens) an overlay labels each recognised item with its value
per slot and marks items needed for quests or the hideout.

It only takes screenshots. It never reads or modifies game memory or files.

## Quick start

Double-click **`Launch Tarkov Loot Helper.bat`**. On the first run it sets
everything up, then it starts the app in the system tray.

## Manual setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python -m tarkov_loot_helper setup   # item data + ~4k icons (one-time)
```

## Use

```powershell
.\.venv\Scripts\python -m tarkov_loot_helper
```

Run Tarkov in **Borderless Windowed** mode so the overlay can draw on top of it.

| Key | Action |
|-----|--------|
| F8  | Turn auto-scan on / off |
| F9  | Save debug images of the screen (`debug/`) |

With auto-scan on, the screen is scanned again by itself whenever it settles
on something new: after you scroll, move an item, open a container, or open
the inventory. While a panel scrolls its boxes are hidden; they come back
when it stops. Items already identified are remembered, so later scans only
work on new tiles (a repeat scan takes well under a second). The stash memory
is cleared on the raid loading screen once you can no longer go back, and the
raid memory on the end-of-raid screen. *Scan once* in the tray menu still does
a single scan.

Overlay colours: **yellow** = quest item (Q), **blue** = hideout item (H),
**green** = above the valuable threshold, grey = other.

The boxes follow their items when you scroll the stash or your containers, and
disappear while an item is scrolled out of view (they come back when you scroll
back). By default a panel's boxes are hidden while it scrolls and reappear as
soon as it stops, so they never trail behind their items. Untick *Hide boxes
while a panel is scrolling* in Settings to have them follow the scroll instead.
The overlay hides itself when you close the inventory. Scrolling resets the
overlay timer. Turn tracking off, or change how often the screen is checked,
under Settings (*Follow scrolling*). It needs Windows 10 version 2004 or newer.

Open the tray icon menu to change the **UI scale** (quick presets or exact
value under Settings), export the last scan to CSV/JSON (`exports/`), refresh
prices, switch between PvP and PvE prices, hide the overlay (it comes back
with the next change), or save debug images.

## Tuning

If grids aren't found, the cell size is probably wrong for your display:
1. Press **F9** with the inventory open (saves the screen and an annotated scan).
2. Check `debug/*_annotated.png`: orange = detected grid, green = identified
   item, yellow = equipped item, red = low-confidence guess.
3. Adjust UI scale or *Cell size @1080p* in Settings. You can also re-test a
   saved screenshot offline:
   `python -m tarkov_loot_helper scan debug/XXXX_raw.png --ui-scale 1.0`

Items whose IDs are listed under `blacklist` in `settings.json` are never shown
(the WI-FI Camera in the special slots is blacklisted by default).

## Project layout

- `tarkov_loot_helper/Application`: tray app, tarkov.dev API connector, item model
- `tarkov_loot_helper/Configuration`: settings and the settings dialog
- `tarkov_loot_helper/Identification`: screen capture, grid detection, icon matching, overlay, export

## How it works

1. `Identification/grid.py`: finds thin, bright grid lines, links the points where they
   cross into lattices (one per container), then merges cells whose shared
   border is hidden by an item image into multi-cell items.
2. `Identification/identify.py`: works out each tile's footprint (cols x rows)
   first, then reads its short name with Windows OCR (`ocr.py`) and matches it to
   items of that size. Guns are matched by name and caliber at any size and are
   valued as the base weapon. Icon comparison breaks ties and is the fallback.
   `equipment.py` does the same for equipped items in the gear slot panels.
3. `Application/TarkovDevAPIConnector.py`: all requests to the tarkov.dev JSON API
   (`https://json.tarkov.dev/{gameMode}/items`, `/tasks`, `/hideout`,
   `/traders`, plus `_{lang}` translations), cached for an hour in `data/`.
   The game modes come from `/endpoints` and are saved in `settings.json`.
   `Application/api.py` turns that raw data into `Item` objects.
4. `Identification/autoscan.py`: the auto-scan loop. Captures the screen,
   keeps boxes on their items (tracking.py), rescans when the screen settles
   on something new, and watches for the raid loading / raid ended screens
   (`screens.py`, which reads only the title and button strips).
   `cache.py` remembers identified tiles by size, OCR text and a small
   thumbnail, in a stash cache and a raid cache. (The stash cache is used
   when the main menu bar is on screen.)
5. `Identification/tracking.py`: after a scan, re-captures the screen several
   times a second (the overlay is excluded from captures; frames are kept in
   memory only, one at a time, and never saved). Each scrolling panel keeps a
   "content map" of everything seen in it so far. A quick frame-to-frame match
   guesses how far the panel moved, and the guess is checked against the map
   (or the whole map is searched after a very fast scroll), so errors can't
   build up. If the position can't be confirmed, that panel's boxes are hidden
   until it can. The overlay watches the mouse wheel (raw input, read-only) to
   hide a panel's boxes the instant it starts scrolling. Boxes that leave the
   scanned area stay visible only while their item can still be seen. If the
   non-scrolling part of the UI stops matching the scan, the inventory is
   treated as closed.
