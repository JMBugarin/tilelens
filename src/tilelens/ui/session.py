from __future__ import annotations

import contextlib
import json
import math
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPoint, QRectF, QSocketNotifier, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication

from tilelens.capture.source import PermissionGate, ScreenSource
from tilelens.paths import calibration_dir, debug_dump_dir
from tilelens.placing.hand import PRESSED, Hand
from tilelens.placing.placer import MAYBE_SELECTED, Placer, named
from tilelens.placing.plan import astray, view_of
from tilelens.platforms import PlatformAdapter, Region
from tilelens.rules.board import Board, Tile
from tilelens.rules.lexicon import Lexicon, WordListError, lexicon_for
from tilelens.rules.profile import Profile, ProfileError, demo_profile_dir, load_profile
from tilelens.state.controller import SOLVE_INTERVAL, LiveController, Snapshot, Status
from tilelens.state.worker import InlineSolver, ProcessSolver
from tilelens.ui import notify
from tilelens.ui.design import Appearance
from tilelens.ui.glass import OverlayScene
from tilelens.ui.glass_dialog import GlassDialog
from tilelens.ui.glass_panel import GlassPanel
from tilelens.ui.overlay import OverlayWindow
from tilelens.ui.preview import CellMapper
from tilelens.ui.settings import Settings
from tilelens.vision.autoread import NeedsLetters, ViewReader, calibrate_unaided
from tilelens.vision.recognizer import Calibration, CalibrationError, Recognizer

BACKDROP_EVERY = 1.0
PANEL_SAVE_MS = 600
MIN_REST = 0.5
FAILED_LOOKS = 5  # in a row: then a held play is dropped too
FAILED_FOR = 0.5  # but not before this many seconds: the looks can come faster than usual
PLACING_LOOK = 0.04  # while tiles move, the next one waits for a look at the last one
CLICKED = "Stopped"
DOUBLE_CLICK_MS = 250  # the panel takes the second click, not the game under it


class SuppressingSource:
    """Hides the overlay's drawing around each capture when it cannot be excluded."""

    def __init__(self, inner, overlay: OverlayWindow):
        self.inner = inner
        self.overlay = overlay

    def grab(self):
        self.overlay.begin_capture()
        try:
            return self.inner.grab()
        finally:
            self.overlay.end_capture()


def _same_turn(board: Board, before: Board, laid: list[Tile]) -> bool:
    """This is the board from before, also if some of these laid tiles count as a part of it: a
    loop that starts again reads them so."""
    if board == before:
        return True
    now, was = ({(t.row, t.col): t.letter for t in b.tiles()} for b in (board, before))
    return was.items() <= now.items() <= was.items() | {((t.row, t.col), t.letter) for t in laid}


class LiveSession(QObject):
    updated = Signal(object)
    message = Signal(str)
    selection_changed = Signal(int)
    settings_changed = Signal(str)

    def __init__(
        self,
        settings: Settings,
        adapter: PlatformAdapter | None = None,
        source=None,
        region_provider: Callable[[], Region | None] | None = None,
        use_process: bool = True,
        overlay: OverlayWindow | None = None,
        panel: GlassPanel | None = None,
        appearance: Appearance | None = None,
        hand: Hand | None = None,
    ):
        super().__init__()
        self.settings = settings
        self.hand = hand
        self.placer: Placer | None = None
        self._starting = False  # a play was clicked, and the hand waits for a second click
        self._clicked = None  # that play, and the position that it is for
        self._done_play: int | None = None  # the held play that the hand is done with
        self._laid_play: int | None = None  # the held play whose tiles all lie on the board
        # a rack tile the hand clicked last, the board then, and the other tiles of the play
        self._left_selected = None
        self._asked_at: float | None = None  # when the panel first asked about that tile
        self._clicked_off = -math.inf  # when a click stopped the hand
        self._told_why_not = False
        self._noted = False  # the panel's note is about placing
        self.hovered = -1
        self._release_timer = QTimer(self)
        self._release_timer.setInterval(250)
        self._release_timer.timeout.connect(self._retry_release)
        self._hand_timer = QTimer(self)
        self._hand_timer.setSingleShot(True)
        self._hand_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._hand_timer.timeout.connect(self._move_hand)
        self.adapter = adapter
        self._custom_source = source
        self.region_provider = region_provider or self.capture_region
        self.use_process = use_process
        self.profile: Profile = load_profile(
            settings.profile or demo_profile_dir() / "demo_garden.toml"
        )
        self.lexicon: Lexicon | None = None
        self.solver = None
        self.controller: LiveController | None = None
        self.recognizer: Recognizer | None = None
        self.overlay = overlay if overlay is not None else OverlayWindow()
        self.panel = panel if panel is not None else GlassPanel()
        self.panel.card_clicked.connect(self.choose)
        self.panel.card_hovered.connect(self._hover)
        self.panel.play_stepped.connect(self.select)
        self.panel.accessibility_clicked.connect(self._open_accessibility)
        self.panel.page_turned.connect(self._page_turned)
        self.panel.pause_clicked.connect(self.toggle_pause)
        self.panel.rescan_clicked.connect(self.rescan)
        self.panel.release_clicked.connect(self.release_hold)
        self.panel.chip_clicked.connect(self.confirm_tile)
        self.panel.moved_by_user.connect(self._panel_moved)
        self.panel.position_reset.connect(self._panel_reset)
        self.panel.compact_changed.connect(self._compact_changed)
        self.panel.set_compact(settings.panel_compact)
        self.panel.set_shortcuts(settings.shortcuts)
        self.preview_hidden = False
        self._appearance: Appearance | None = None
        self._sampled_at = 0.0
        self._outline: tuple[QRectF | None, QRectF | None] | None = None
        self._capture_mode: str | None = None
        self._offset_timer = QTimer(self)
        self._offset_timer.setSingleShot(True)
        self._offset_timer.setInterval(PANEL_SAVE_MS)
        self._offset_timer.timeout.connect(lambda: self.settings_changed.emit("panel_offset"))
        self._grid_key = None
        self._saved_at = 0.0
        self._failed = 0  # looks in a row
        self._words_seen = None
        self.needs_letters = None
        self._saved_mark = None
        # the reader whose calibration is in a file, that file, and the calibration it has
        self._kept: tuple = (None, None, None)
        self._pending: dict[tuple[Path, str], tuple[Calibration, str | None]] = {}
        self._refused: set[tuple[Path, str]] = set()  # the player knows that these can not be saved
        self.selected = 0
        self._shown_pid: str | None = None
        self._later: QSocketNotifier | None = None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._tick)
        self._load_words()
        self._load_calibration()
        self._screens: list = []
        app = QGuiApplication.instance()
        if app is not None:
            app.screenAdded.connect(self._screens_changed)
            app.screenRemoved.connect(self._screens_changed)
            for screen in app.screens():
                self._watch_screen(screen)
        if appearance is not None:
            self.appearance = appearance

    # appearance

    @property
    def appearance(self) -> Appearance | None:
        return self._appearance

    @appearance.setter
    def appearance(self, value: Appearance | None) -> None:
        self._appearance = value
        if value is not None:
            self.panel.bind_appearance(value)
            self.overlay.bind(value)

    def _sample_backdrop(self) -> None:
        """Tell the appearance how bright and busy the game is behind the panel, once a second."""
        appearance, ctrl = self._appearance, self.controller
        if appearance is None or ctrl is None or ctrl.last_frame is None:
            return
        now = time.monotonic()
        if now - self._sampled_at < BACKDROP_EVERY:
            return
        self._sampled_at = now
        region = self.region_provider()
        if region is None or region.width <= 0 or region.height <= 0 or not self.panel.isVisible():
            return
        frame = ctrl.last_frame
        fh, fw = frame.shape[:2]
        sx, sy = fw / region.width, fh / region.height
        glass = self.panel.glass_geometry()
        x0, y0 = (glass.left() - region.x) * sx, (glass.top() - region.y) * sy
        x1, y1 = x0 + glass.width() * sx, y0 + glass.height() * sy
        seen = max(0.0, min(x1, fw) - max(x0, 0.0)) * max(0.0, min(y1, fh) - max(y0, 0.0))
        if seen < 0.25 * max(1.0, (x1 - x0) * (y1 - y0)):
            return
        appearance.sample(frame, (round(x0), round(y0), round(x1 - x0), round(y1 - y0)))

    # windows

    def _exclusion_wanted(self) -> bool:
        return self.settings.overlay_mode == "exclude" and not os.environ.get(
            "TILELENS_SCREENSHOT_MODE"
        )

    def _shown(self, win_id: int) -> None:
        """Every window of ours, each time it appears: over the game on every Space and, when
        the overlay mode says so, out of the screen capture. Runs before the blur is asked."""
        adapter = self.adapter
        if adapter is None:
            return
        adapter.show_on_all_spaces(win_id)
        if self._exclusion_wanted():
            adapter.exclude_from_capture(win_id)

    def _install_window_hooks(self) -> None:
        for window in (self.overlay, self.panel):
            window.on_shown = self._shown
        notify.manager().on_shown = self._shown
        GlassDialog.on_shown = self._shown

    def _apply_capture_mode(self) -> None:
        mode = self.settings.overlay_mode
        if mode == self._capture_mode:
            return
        self._capture_mode = mode
        if self.adapter is not None and self._exclusion_wanted():
            for window in (self.overlay, self.panel):
                if window.isVisible():
                    self.adapter.exclude_from_capture(int(window.winId()))

    def toast(self, text: str, kind: str = "success", ms: int = 2500) -> None:
        """A confirmation that leaves by itself, under the panel so the board stays clear."""
        anchor = ("below", self.panel.glass_geometry()) if self.panel.isVisible() else None
        notify.show(text, kind, ms, anchor)

    # setup

    def _watch_screen(self, screen) -> None:
        if screen in self._screens:
            return
        self._screens.append(screen)
        screen.geometryChanged.connect(self._screens_changed)
        screen.logicalDotsPerInchChanged.connect(self._screens_changed)

    def _screens_changed(self, *args) -> None:
        screens = QGuiApplication.instance().screens()
        self._screens = [s for s in self._screens if s in screens]
        for screen in screens:
            with contextlib.suppress(RuntimeError):
                self._watch_screen(screen)
        self._renew_source()
        self.refresh_overlay()

    def _load_words(self) -> None:
        try:
            self.lexicon = lexicon_for(self.profile, self.settings.words)
        except WordListError as exc:
            self.lexicon = None
            self.message.emit(str(exc))

    def calibration_path(self) -> Path:
        if self.settings.calibration:
            return Path(self.settings.calibration)
        return calibration_dir() / f"{self.profile.fingerprint()}.json"

    def _load_calibration(self) -> None:
        path = self.calibration_path()
        key = path, self.profile.fingerprint()
        if key in self._pending:
            cal, before = self._pending[key]
            if not self._retry_calibration(key):
                self.recognizer = self._make_reader(cal)
                self._kept = (self.recognizer, path, before)
                return
        if not path.is_file():
            return
        try:
            cal = Calibration.load(path)
        except (OSError, ValueError, KeyError):
            self.message.emit("Saved calibration could not be read; please recalibrate.")
            return
        if cal.profile_fingerprint != self.profile.fingerprint():
            self.message.emit("Saved calibration is for a different profile; please recalibrate.")
            return
        self._read_with(cal, path)

    def _retry_calibration(self, key: tuple[Path, str]) -> bool:
        path, fingerprint = key
        cal, before = self._pending[key]
        try:
            try:
                disk = Calibration.load(path) if path.is_file() else None
            except ValueError:
                disk = None  # the file is damaged, so nothing in it is lost
            if disk is not None:
                if disk.profile_fingerprint != fingerprint:
                    if key not in self._refused:
                        self._refused.add(key)
                        self.message.emit(f"Calibration changed profile. Could not save {path}.")
                    return False
                if before is not None:
                    original = json.loads(before)
                    current = json.loads(cal.to_json())
                    for field, value in json.loads(disk.to_json()).items():
                        if value != original[field] and current[field] == original[field]:
                            setattr(cal, field, getattr(disk, field))
            cal.save(path)
        except (OSError, ValueError):
            return False
        del self._pending[key]
        self._refused.discard(key)
        return True

    def _make_reader(self, cal: Calibration):
        if cal.auto and self.profile.appearance is not None:
            return ViewReader(cal, self.profile)
        return Recognizer(cal, self.profile)

    def _read_with(self, cal: Calibration, path: Path) -> None:
        """Use a calibration that this file has."""
        text = cal.to_json()  # a new reader can change it
        self.recognizer = self._make_reader(cal)
        self._kept = (self.recognizer, path, text)

    def set_calibration(self, cal: Calibration) -> None:
        path = self.calibration_path()
        cal.save(path)
        self._pending.pop((path, cal.profile_fingerprint), None)
        self._refused.discard((path, cal.profile_fingerprint))
        self.settings.calibration = str(path)
        self._read_with(cal, path)
        if self.controller is not None:
            self.controller.set_recognizer(self.recognizer)
        else:
            self.start()

    def auto_calibrate(self) -> bool:
        """Learn the game's look from the screen as it is, reading the rack without typing.

        Returns True when tracking can start. When tiles need a human, needs_letters holds
        the best guess and which tiles are unsure.
        """
        self.needs_letters = None
        if self.profile.appearance is None or self.adapter is None:
            return False
        frame = self.find_board_screen()
        if frame is None:
            self.note("Nothing captured. Check the Screen Recording permission.")
            return False
        previous = self.recognizer.cal if self.recognizer is not None else None
        try:
            cal = calibrate_unaided(frame, self.profile, previous)
        except NeedsLetters as exc:
            self.needs_letters = exc
            tiles = ", ".join(str(i + 1) for i in exc.unsure)
            self.note(f"Confirm rack tile {tiles}: open Calibrate and check the letters")
            return False
        except CalibrationError as exc:
            self.note(str(exc))
            return False
        self.set_calibration(cal)
        self.note("")
        return True

    def setup_state(self) -> tuple[bool | None, bool | None, bool | None]:
        """Screen capture allowed, word list loaded, game learned: True done, False a problem,
        None still to do."""
        permission = self.adapter.screen_permission() if self.adapter is not None else True
        return (
            None if permission is None else bool(permission),
            self.lexicon is not None,
            True if self.recognizer is not None else None,
        )

    def show_setup_panel(self) -> None:
        self._install_window_hooks()
        self.panel.show_snapshot(None, 0)
        self.panel.set_setup(*self.setup_state())
        self._place_panel()
        self.panel.show()
        self._shown(int(self.panel.winId()))

    def note(self, text: str) -> None:
        self._noted = False
        self.panel.set_note(text)
        self.message.emit(text)

    def set_region(self, region: Region) -> None:
        self.settings.region = region.to_dict()
        if self.controller is not None:
            self._renew_source()
            self.controller.rescan()
        self.refresh_overlay()

    def capture_region(self) -> Region | None:
        """The selected region, or for a profile that finds the board by color, the whole
        display that shows it (the board can then sit anywhere and be zoomed or panned)."""
        if self.profile.appearance is None:
            return self.settings.region_obj
        screens = self.screen_regions()
        if not screens:
            return None
        index = self.settings.board_screen
        return screens[index] if index is not None and 0 <= index < len(screens) else screens[0]

    @staticmethod
    def screen_regions() -> list[Region]:
        """Every display, the main one first."""
        app = QGuiApplication.instance()
        if app is None:
            return []
        screens = [app.primaryScreen()] + [s for s in app.screens() if s != app.primaryScreen()]
        out = []
        for screen in screens:
            if screen is not None:
                g = screen.geometry()
                out.append(Region(g.x(), g.y(), g.width(), g.height()))
        return out

    def find_board_screen(self) -> np.ndarray | None:
        """Capture each display and keep the first one where the board is found."""
        from tilelens.vision.locate import BoardNotFound, locate_board

        if self.profile.appearance is None or self._custom_source is not None:
            return self.source_frame()
        first, before = None, self.settings.board_screen
        for index in range(len(self.screen_regions())):
            self.settings.board_screen = index
            frame = self.source_frame()
            if frame is None:
                continue
            first = frame if first is None else first
            try:
                locate_board(frame, self.profile)
            except BoardNotFound:
                continue
            self._renew_source()
            self.refresh_overlay()
            return frame
        self.settings.board_screen = before
        return first

    def _renew_source(self) -> None:
        if self.controller is not None:
            self.controller.source = self._make_source()

    def source_frame(self) -> np.ndarray | None:
        return self._make_source().grab()

    def _make_source(self):
        if self._custom_source is not None:
            src = self._custom_source
        else:
            region = self.capture_region()
            if region is None or self.adapter is None:
                return _NullSource()
            src = PermissionGate(ScreenSource(self.adapter, region), self.adapter)
        if self.settings.overlay_mode == "suppress":
            return SuppressingSource(src, self.overlay)
        return src

    @property
    def ready_to_run(self) -> bool:
        return self.lexicon is not None and self.recognizer is not None

    def start(self) -> bool:
        if not self.ready_to_run:
            return False
        cal = getattr(self.recognizer, "cal", None)
        if self._kept[0] is not self.recognizer and isinstance(cal, Calibration):
            # no file gave this reader: only what it learns from now on is saved
            self._kept = (self.recognizer, self.calibration_path(), cal.to_json())
        if self.solver is None:
            if self.use_process and self.profile.source is not None:
                self.solver = ProcessSolver(self.profile.source, self.settings.words)
            else:
                from tilelens.solver.movegen import MoveGenerator

                self.solver = InlineSolver(
                    MoveGenerator(self.profile, self.lexicon, use_cache=True)
                )
        self.controller = LiveController(
            self._make_source(),
            self.recognizer,
            self.solver,
            self.profile,
            self.lexicon.version,
            hz=self.settings.hz,
            on_update=self._on_update,
            lexicon=self.lexicon,
        )
        self.controller.on_misaligned = self._clear_preview
        self.controller.on_event = self._log_event
        self.controller.on_answers = self._save_calibration
        self._install_window_hooks()
        if self.adapter is not None:
            # stay over the game, on every Space, also after another app is clicked
            for window in (self.overlay, self.panel):
                self.adapter.show_on_all_spaces(int(window.winId()))
        if self.settings.overlay_mode == "exclude" and self.adapter is not None:
            region = self.region_provider()
            if region:
                self.overlay.place(region)
            self._place_panel()
            self.panel.show()
            if not os.environ.get("TILELENS_SCREENSHOT_MODE") and (
                not self.overlay.try_exclude_from_capture(self.adapter)
            ):
                self.message.emit(
                    "The preview window could not be hidden from screen capture; "
                    "switching to hiding it during each capture."
                )
                self.settings.overlay_mode = "suppress"
                self.controller.source = self._make_source()
        self.timer.start(0)
        return True

    def reload(self) -> None:
        """Re-read the profile, word list and calibration after a settings change."""
        self._end_placing("The settings changed")
        self.timer.stop()
        self._save_calibration()
        if self.solver is not None:
            self._stop_watching()
            self.solver.close()
            self.solver = None
        self.controller = None
        self._outline = None
        self.overlay.clear()
        self.overlay.hide()
        try:
            self.profile = load_profile(
                self.settings.profile or demo_profile_dir() / "demo_garden.toml"
            )
        except ProfileError as exc:
            self.message.emit(f"Profile problem: {exc}")
            return
        self.recognizer = None
        self._load_words()
        self._load_calibration()
        self.start()
        self.updated.emit(self.snapshot)

    def stop(self) -> None:
        self._end_placing("TileLens is closing")
        self._release_timer.stop()
        self.timer.stop()
        self._save_calibration()
        for key in list(self._pending):
            if not self._retry_calibration(key):
                self.message.emit(f"Could not save calibration to {key[0]}.")
        if self.solver is not None:
            self._stop_watching()
            self.solver.close()
            self.solver = None
        self._offset_timer.stop()
        manager = notify.manager()
        if getattr(manager.on_shown, "__self__", None) is self:
            manager.on_shown = None
        if getattr(GlassDialog.on_shown, "__self__", None) is self:
            GlassDialog.on_shown = None
        self.overlay.close()
        self.panel.close()
        if self.adapter is not None:
            self.adapter.close()

    # loop

    def _tick(self) -> None:
        controller = self.controller
        if controller is None or self.solver is None:
            return
        started = time.monotonic()
        try:
            self._look()
        finally:  # an error in one look does not stop the loop
            if self.controller is controller and self.solver is not None:
                self._schedule_look(started)

    def _schedule_look(self, started: float) -> None:
        # Count capture and recognition toward the frame period, but after a slow frame still
        # leave this thread free for painting and clicks.
        spent = time.monotonic() - started
        interval = self.controller.interval()
        if self.placing:
            interval = min(interval, PLACING_LOOK)
        pause = max(interval - spent, spent * MIN_REST)
        if self._later is not None:
            if getattr(self.solver, "fatal", None):
                self._stop_watching()
            elif not self._failed:  # a failed look read no result: it would wake the loop at once
                self._later.setEnabled(True)
        elif self.snapshot.result and self.snapshot.result.more and self.solver.busy:
            pause = min(pause, SOLVE_INTERVAL)
        self.timer.start(max(1, round(pause * 1000)))

    def _look(self) -> None:
        controller, started = self.controller, time.monotonic()
        hold = controller.hold
        if self.placing and hold is not None:
            hold.other_frames = hold.clear_frames = 0  # the hand checks the position itself
        try:
            controller.tick()
            if self._hand_works:
                self.placer.look(self._game_view())
        except Exception:
            if self.controller is controller and self.solver is not None:
                self._failed += 1
                if self._failed == 1:
                    self._failing_since = started
                try:
                    if self._hand_works:  # before it starts, it waits for the next good look
                        self.stop_placing("A look at the game failed")
                finally:
                    long = time.monotonic() - self._failing_since >= FAILED_FOR
                    if controller.hold is None or (long and self._failed > FAILED_LOOKS):
                        controller.rescan()  # the frame counts as seen, but nothing read it
            raise
        if self.controller is not controller or self.solver is None:
            return
        self._failed = 0
        self._sample_backdrop()
        self._check_values()
        self._check_words()
        self._save_learning()
        snap = self.controller.snapshot
        grid = self.controller.last_grid
        key = None if grid is None else (round(grid.x0), round(grid.y0), round(grid.pitch_x))
        if key != self._grid_key:
            # the board moved or was lost: redraw (or clear) the preview at once
            self._grid_key = key
            self.refresh_overlay()
        if self.panel.isVisible() and snap.published_at is not None:
            self.panel.set_age(self.controller.clock() - snap.published_at)

    def adopt_values(self, learned: dict[str, int]) -> None:
        """Use tile values read from the game itself: save them beside the profile and
        restart the search so every score follows them."""
        from tilelens.rules.profile import learned_values, save_learned_values

        path = self.profile.source
        if path is None or self.controller is None:
            return
        merged = learned_values(path)
        merged.update(learned)
        save_learned_values(path, merged)
        self.profile.letter_values.update(learned)
        reader = self.recognizer
        if hasattr(reader, "learn_values"):
            reader.learn_values(learned)
        self._restart_solver()
        ctrl = self.controller
        ctrl.solver = self.solver
        ctrl.cache.clear()
        ctrl.memory.forget()  # its numbers were read with the old values
        ctrl.rescan()
        text = ", ".join(f"{k}={v}" for k, v in sorted(learned.items()))
        self.toast(f"Learned tile values from the game: {text}")

    def _save_learning(self) -> None:
        """Keep what was learned from play (letter shapes, tile colors) across restarts."""
        now = time.monotonic()
        if now - self._saved_at < 5.0:
            return
        self._saved_at = now
        cal = getattr(self.recognizer, "cal", None)
        if cal is None:
            return
        mark = (
            sum(len(v) for v in cal.templates.values()),
            sum(len(v) for v in cal.rack_templates.values()),
            len(cal.tile_backgrounds),
            sum(len(v) for v in cal.empty_glyphs.values()),
            [n.spot for n in cal.no_tiles],
            len(cal.blanks),
            [(square, len(fixes)) for square, fixes in cal.board_fixes.items()],
            list(cal.known_tiles),
        )
        if mark != self._saved_mark and self._save_calibration():
            self._saved_mark = mark

    def _save_calibration(self) -> bool:
        """Write the calibration in use to its file, unless the file has it as it is. The loop
        calls this for each answer of the player and for each one taken back. False: the file
        does not have it."""
        cal = getattr(self.recognizer, "cal", None)
        if not isinstance(cal, Calibration):
            return True
        if self._kept[0] is not self.recognizer:
            self._kept = (self.recognizer, self.calibration_path(), None)
        _, path, on_file = self._kept
        key = path, cal.profile_fingerprint
        text = cal.to_json()
        if key in self._pending:
            self._pending[key] = cal, on_file
            if not self._retry_calibration(key):
                self._saved_mark = None
                return False
            self._kept = self.recognizer, path, cal.to_json()
        elif text != on_file:
            try:
                cal.save(path)
            except OSError:
                self._pending[key] = cal, on_file
                self._saved_mark = None  # the next look that saves tries again
                return False
            self._kept = (self.recognizer, path, text)
        return True

    def _restart_solver(self) -> None:
        if self.solver is not None:
            self._stop_watching()
            self.solver.close()
        self.solver = None
        if self.use_process and self.profile.source is not None:
            self.solver = ProcessSolver(self.profile.source, self.settings.words)
        else:
            from tilelens.solver.movegen import MoveGenerator

            self.solver = InlineSolver(MoveGenerator(self.profile, self.lexicon, use_cache=True))

    def _words_stamp(self) -> tuple:
        from tilelens.rules.overrides import default_path

        out = []
        for path in (
            default_path(self.profile.source),
            self.settings.words or self.profile.word_list,
        ):
            try:
                st = Path(path).stat()
                out.append((st.st_mtime_ns, st.st_size))
            except (OSError, TypeError):
                out.append(None)
        return tuple(out)

    def _check_words(self) -> None:
        """Pick up a word recorded with `tilelens words allow|block` while TileLens runs."""
        stamp = self._words_stamp()
        if stamp == self._words_seen:
            return
        self._words_seen = stamp
        before = self.lexicon.version if self.lexicon is not None else None
        self._load_words()
        if self.lexicon is None or self.controller is None or self.lexicon.version == before:
            return
        self._restart_solver()
        ctrl = self.controller
        ctrl.solver, ctrl.lexicon, ctrl.lexicon_version = (
            self.solver,
            self.lexicon,
            self.lexicon.version,
        )
        ctrl.cache.clear()  # results made under the old words are never shown again
        ctrl.rescan()
        ctrl.event(f"words changed: now {self.lexicon.version}")
        self.toast("Word list changed. Suggestions refreshed.")

    def _check_values(self) -> None:
        reader = self.recognizer
        values = getattr(reader, "values", None)
        if values is None or self.controller.hold is not None:
            return
        known = getattr(reader, "known_values", {})
        learned = {k: v for k, v in values.trusted().items() if known.get(k) != v}
        if learned:
            self.adopt_values(learned)

    def _on_update(self, snap: Snapshot) -> None:
        if snap.held is not None:
            self.selected = snap.held
        elif snap.result is None or snap.status != Status.READY or snap.pid != self._shown_pid:
            self.selected = 0
        self._shown_pid = snap.pid
        if snap.held is None:
            self.stop_placing("The position changed")
            self._done_play = self._laid_play = None
            self._keep_rack(None)
            self._say("")
        self.refresh_overlay(snap)
        self._watch_later(snap)
        self.updated.emit(snap)

    def _stop_watching(self) -> None:
        if self._later is not None:
            self._later.setEnabled(False)
            self._later.deleteLater()
            self._later = None

    def _watch_later(self, snap: Snapshot) -> None:
        self._stop_watching()
        if snap.result is None or not snap.result.more:
            return
        fd = getattr(self.solver, "result_fd", None)
        if fd is not None:
            self._later = QSocketNotifier(fd, QSocketNotifier.Type.Read, self)
            self._later.activated.connect(self._later_ready)

    def _later_ready(self) -> None:
        self._later.setEnabled(False)
        self.wake()

    # actions

    def wake(self) -> None:
        """The player did something: look now, not at the end of a quiet interval."""
        if self.timer.isActive():
            self.timer.start(0)

    def save_debug_dump(self) -> Path | None:
        """Write the latest frame and what was read from it. Only ever called by the user."""
        import json
        import time

        import cv2

        ctrl = self.controller
        if ctrl is None or ctrl.last_frame is None:
            return None
        folder = debug_dump_dir()
        folder.mkdir(parents=True, exist_ok=True)
        stem = folder / time.strftime("dump-%Y%m%d-%H%M%S")
        cv2.imwrite(str(stem.with_suffix(".png")), ctrl.last_frame)
        reading = self.recognizer.read(ctrl.last_frame)
        info = {
            "status": ctrl.snapshot.status.value,
            "detail": ctrl.snapshot.detail,
            "board": [
                "".join(
                    "!"
                    if c.uncertain
                    else "."
                    if not c.letter
                    else (c.letter.lower() if c.blank else c.letter)
                    for c in row
                )
                for row in reading.cells
            ],
            "rack": [t.letter or ("?" if t.blank else "") for t in reading.rack],
            "uncertain": [
                {"row": r, "col": c, "reason": reading.cells[r][c].reason}
                for r, c in reading.uncertain_cells
            ],
            "warnings": reading.warnings,
        }
        stem.with_suffix(".json").write_text(json.dumps(info, indent=2))
        return stem.with_suffix(".png")

    def toggle_pause(self) -> bool:
        if self.controller is None:
            return False
        if self.controller.paused:
            self.controller.resume()
            self.wake()
        else:
            self.controller.pause()
        return self.controller.paused

    def rescan(self) -> None:
        if self.controller is not None:
            self.controller.rescan(take_back=True)
            self.wake()

    def set_preview_hidden(self, hidden: bool) -> None:
        self.preview_hidden = hidden
        self.refresh_overlay()

    def select(self, index: int, hold: bool = True) -> None:
        """Clicking a card shows that play on the board and holds it still while the player
        places the tiles; clicking the held card again lets go. Nothing changes while tiles
        move."""
        if self.placing:
            return
        ctrl = self.controller
        if ctrl is not None:
            if not self._playable(index):
                return
            if ctrl.hold is not None and ctrl.hold.index == index and self.selected == index:
                ctrl.release_hold()
                self.wake()
                self.refresh_overlay()
                self.selection_changed.emit(index)
                return
            self.selected = index
            if hold or ctrl.hold is not None:
                ctrl.hold_move(index)
        else:
            self.selected = index
        self.refresh_overlay()
        self.selection_changed.emit(index)

    # placing

    @property
    def placing(self) -> bool:
        return self._starting or self._hand_works

    @property
    def _hand_works(self) -> bool:
        return self.placer is not None and self.placer.running

    def choose(self, index: int) -> None:
        """A click on a card holds that play and moves its tiles to the game's board, or goes on
        where the hand stopped. A click on the held card lets go if there is nothing to move."""
        if self.placer is not None and self.placer.pending_release is not None:
            self._warn_release()
            return
        if self._hand_works:
            self.stop_placing(CLICKED)
            return
        try:
            self._choose(index)
        except Exception as exc:
            self._hand_failed(exc)

    def _choose(self, index: int) -> None:
        if (time.monotonic() - self._clicked_off) * 1000 < DOUBLE_CLICK_MS:
            return  # the second half of a double click that stopped the hand
        hold = self.controller.hold if self.controller is not None else None
        held = hold is not None and hold.index == index == self.selected
        if self._starting and held:
            return
        self.stop_placing("")  # another click counts now
        if not held or index == self._done_play or not self._can_place():
            self.select(index)
        hold = self.controller.hold if self.controller is not None else None
        if hold is not None and hold.index == index:
            self._place()

    def _can_place(self) -> bool:
        hand = self.hand
        return bool(self.settings.place_on_click and hand and hand.available and hand.allowed())

    def _place(self) -> None:
        self._done_play = self._laid_play = None
        self._hand_timer.stop()
        if not self.settings.place_on_click or self.hand is None:
            return
        self._say("")
        if not self.hand.available or not self.hand.allowed():
            self._tell_why_not()
            return
        snap, hold = self.snapshot, self.controller.hold
        if hold is None or snap is None or snap.result is None:
            return
        if (left := self._left_selected) is not None and _same_turn(snap.board, *left[1:]):
            now = time.monotonic()
            self._asked_at = now if self._asked_at is None else self._asked_at
            if (now - self._asked_at) * 1000 < DOUBLE_CLICK_MS:
                self._say(f"{MAYBE_SELECTED.format(left[0])}.")
                return
        self._left_selected = None
        self._clicked = (snap.result.moves[hold.index], snap.board, snap.rack)
        self.placer = Placer(
            self.hand,
            self.profile.placing,
            self._placed,
            clock=self.controller.clock,
            covered=self._panel_covers,
        )
        self.placer.watch()  # Escape, a mouse button or a moved mouse stop it from here on
        self._starting = True
        self._hand_timer.start(DOUBLE_CLICK_MS)

    def _start_hand(self) -> None:
        self._starting = False
        snap, hold = self.snapshot, self.controller.hold
        play, board, rack = self._clicked
        if hold is None or snap.result is None:
            self.placer.stop("")
            return
        held = snap.result.moves[hold.index : hold.index + 1]
        if held != [play] or snap.board != board or snap.rack != rack:
            self.placer.stop("")
            self._say("The plays changed after your click. Click the play again.")
            return
        if strays := self._strays(play):
            self.placer.stop("")
            self._say(f"{astray(strays[0])}. Click the play again to go on.")
            return
        unread = sum(1 for kind, *_ in snap.unsure if kind == "rack")
        self._keep_rack(self.controller.last_reading)
        self.hand.let_through(int(self.panel.winId()), True)
        self.placer.start(play, board, rack, unread, self.controller.rack_covered)
        self._draw_overlay()
        self._hand_timer.start(0)
        self.wake()

    def _keep_rack(self, reading) -> None:
        if (keep := getattr(self.recognizer, "keep_rack", None)) is not None:
            keep(reading, self.controller.last_frame_size)

    def _strays(self, play) -> list[tuple[int, int]]:
        """Tiles that the player laid so long ago that they count as gone from the rack. A played
        tile that the panel asks about is none."""
        ctrl, snap = self.controller, self.snapshot
        known = {(t.row, t.col) for t in (*play.tiles, *snap.board.tiles())}
        known |= {where for kind, where, *_ in snap.unsure if kind == "cell"}
        reading = ctrl.last_reading
        look = getattr(self.recognizer, "strays", None)
        if look is None or reading is None or not reading.visible:
            return []
        return [sq for sq in look(ctrl.last_frame, reading) if sq not in known]

    def _panel_covers(self, at: tuple[float, float]) -> bool:
        glass = self.panel.glass_geometry()
        return self.panel.isVisible() and glass.contains(QPoint(round(at[0]), round(at[1])))

    def _tell_why_not(self) -> None:
        if self._told_why_not:
            return
        self._told_why_not = True
        if not self.hand.available:
            self._say("TileLens cannot place tiles on this system. Move them yourself.")
            return
        self.hand.ask()
        self._say(
            "To place tiles, TileLens needs the Accessibility permission. Until then, move them "
            "yourself.",
            "Open Settings",
            "accessibility",
        )

    def _open_accessibility(self) -> None:
        if self.hand is not None:
            self.hand.open_settings()

    def _say(self, text: str, action: str = "Resume tracking", do: str = "release") -> None:
        if not text and self.placer is not None and self.placer.pending_release is not None:
            return
        if not text and not self._noted:
            return  # the note on show is about something else
        self._noted = bool(text)
        self.panel.set_note(text, action, do)

    def _hand_failed(self, exc: Exception) -> None:
        self._hand_timer.stop()
        self._end_placing("Placing failed")
        if self.hand is not None:
            with contextlib.suppress(Exception):
                self.hand.let_through(int(self.panel.winId()), False)
        if self.placer is None or self.placer.pending_release is None:
            self._say("Placing failed. Click the play again to retry.")
        self._log_event(f"placing failed: {exc!r}")

    def _move_hand(self) -> None:
        starting = self._starting
        try:
            self._advance_hand()
        except Exception as exc:
            if starting or self.placing:
                self._hand_failed(exc)
            else:
                self._log_event(f"placing ended with an error: {exc!r}")

    def _advance_hand(self) -> None:
        if self._starting:
            self._start_hand()
        elif self._hand_works:
            # the hand acts on the next look: it must read the picture, also one that seems the same
            self.controller.read_next()
            pause = self.placer.step()
            if self._hand_works:
                self._hand_timer.start(max(1, round(pause * 1000)))

    def _game_view(self):
        """What the newest frame shows, or None if the board is not in view."""
        ctrl, region = self.controller, self.region_provider()
        reading = ctrl.last_reading
        if region is None or ctrl.last_frame is None or reading is None or not reading.visible:
            return None
        laid, look = None, getattr(self.recognizer, "laid", None)
        own = [(t.row, t.col) for t in self.placer.play.tiles]
        if look is not None:
            found = look(ctrl.last_frame, reading, own)
            laid = {square: found.get(square) for square in own}
        view = view_of(reading, ctrl.last_frame_size, region, laid)
        for square, cell in ctrl.as_confirmed(reading, own).items():
            if square not in own:
                view.tiles.pop(square, None)
                if cell is not None:
                    view.tiles[square] = cell[0].lower() if cell[1] else cell[0]
        return view

    def stop_placing(self, why: str, now: bool = False) -> None:
        if self._starting:
            self._starting = False
            self._hand_timer.stop()
        if self.placer is not None:
            retrying = self.placer.pending_release is not None
            try:
                self.placer.stop(why, now)
            except Exception:
                if self.placer.pending_release is None:
                    raise
            if retrying and self.placer.pending_release is None:
                self._released()

    def _released(self) -> None:
        self._release_timer.stop()
        self._say("Placing stopped. Check the rack before you continue.")

    def _warn_release(self) -> None:
        self._say("The mouse button may still be down. TileLens will try to release it again.")

    def _retry_release(self) -> None:
        try:
            self.placer.retry_release()
        finally:
            if self.placer.pending_release is None:
                self._released()

    def _end_placing(self, why: str) -> None:
        """The session ends: an event of the hand that fails must not keep the rest from ending."""
        try:
            self.stop_placing(why, now=True)
        except Exception as exc:
            self._log_event(f"the hand did not stop cleanly: {exc!r}")

    def turn_placing_off(self) -> None:
        self.stop_placing("Placing is off")
        self._say("")

    def _placed(self, why: str) -> None:
        self._hand_timer.stop()
        if self.placer.pending_release is not None:
            self._release_timer.start()
            self._warn_release()
        self.hand.let_through(int(self.panel.winId()), False)
        ctrl, left, picked = self.controller, self.placer.left, self.placer.picked
        if why.startswith((CLICKED, PRESSED)):
            self._clicked_off = time.monotonic()
        if why and picked is not None:
            others = [t for t in self.placer.play.tiles if (t.row, t.col) != picked.square]
            self._left_selected, self._asked_at = (named(picked), self.placer.board, others), None
        if ctrl is not None:
            ctrl.event(f"placing ended: {why or 'every tile is on the board'}")
        if ctrl is not None and ctrl.hold is not None and not (why and left):
            self._laid_play = ctrl.hold.index
        if self.placer.pending_release is not None:
            self._draw_overlay()
            return
        if not why:
            self._done_play = None if ctrl is None or ctrl.hold is None else ctrl.hold.index
            self.toast(f"{self.placer.play.word} is on the board. Press the game's play button.")
        elif ctrl is None or ctrl.hold is None:
            self.toast(f"{why}. Placing stopped.", "warning")
        else:
            go_on = left and self.settings.place_on_click
            self._done_play = None if go_on else ctrl.hold.index
            self._say(f"{why}. Click the play again to go on." if go_on else f"{why}.")
        self._draw_overlay()

    def _hover(self, index: int) -> None:
        """The play under the pointer is on show until the pointer leaves the cards."""
        self.hovered = index
        self._draw_overlay()

    @property
    def previewed(self) -> int:
        """The play that the board shows. The hand crosses the cards on its way."""
        return self.selected if self.hovered < 0 or self.placing else self.hovered

    def _laid_by_hand(self, index: int) -> bool:
        """The hand lays this play now, or it is done: the game shows the tiles themselves."""
        hold = self.controller.hold
        done = hold is not None and hold.index == index == self._laid_play
        return self._hand_works or done

    def _playable(self, index: int) -> bool:
        """A shortcut or click can name a play that does not exist; that changes nothing."""
        snap = self.snapshot
        if snap is None or snap.result is None or snap.status != Status.READY:
            return True
        return 0 <= index < len(snap.result.moves)

    def _page_turned(self, first: int) -> None:
        """The board shows the first play of the new page, unless another play is held."""
        if self.controller is not None and self.controller.hold is None:
            self.select(first, hold=False)
        else:
            self._place_panel()

    def release_hold(self) -> None:
        if self.controller is not None:
            self.controller.release_hold()
            self.wake()
        self.refresh_overlay()

    def confirm_tile(self, kind: str, where, answer: str) -> bool:
        if self.controller is None or not self.controller.confirm_tile(kind, where, answer):
            return False
        self.wake()
        return True

    def next_card(self) -> None:
        snap = self.snapshot
        if snap and snap.result and snap.result.moves:
            self.select((self.selected + 1) % len(snap.result.moves), hold=False)

    @property
    def snapshot(self) -> Snapshot | None:
        return None if self.controller is None else self.controller.snapshot

    def selected_move(self):
        return self._play(self.selected)

    def _play(self, index: int):
        snap = self.snapshot
        if snap is None or snap.status != Status.READY or snap.result is None:
            return None
        moves = snap.result.moves
        return moves[index] if 0 <= index < len(moves) else None

    def overlay_mapper(self) -> CellMapper | None:
        ctrl = self.controller
        region = self.region_provider()
        if ctrl is None or region is None or ctrl.last_grid is None or not ctrl.last_frame_size:
            return None
        return CellMapper.for_overlay(ctrl.last_grid, ctrl.last_frame_size, region)

    def board_framed(self) -> bool:
        """The whole board is inside the game's canvas; any unseen squares are under its panels."""
        reading = self.controller.last_reading if self.controller is not None else None
        view = getattr(reading, "view", None)
        return view is not None and view.full

    def _outlines(
        self, mapper: CellMapper, reading, region: Region
    ) -> tuple[QRectF, QRectF | None]:
        """The visible board and the rack, in overlay points."""
        ctrl = self.controller
        view = getattr(reading, "view", None)
        if view is not None and view.visible.any():
            rows, cols = np.nonzero(view.visible)
            r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
        else:
            r0, r1, c0, c1 = 0, self.profile.height - 1, 0, self.profile.width - 1
        board = mapper.rect(int(r0), int(c0), 0).united(mapper.rect(int(r1), int(c1), 0))
        rack = None
        rects = [t.rect for t in reading.rack if t.rect is not None]
        if rects:
            fw, fh = ctrl.last_frame_size
            sx, sy = region.width / fw, region.height / fh
            x0 = min(x for x, _, _, _ in rects)
            y0 = min(y for _, y, _, _ in rects)
            x1 = max(x + w for x, _, w, _ in rects)
            y1 = max(y + h for _, y, _, h in rects)
            rack = QRectF(x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy)
        return board, rack

    def _asking(self, snap: Snapshot, mapper: CellMapper, reading, region: Region):
        """The one tile the panel asks about, as a rectangle; nothing while a play is held."""
        if snap.held is not None or not snap.unsure or snap.result is None:
            return ()
        kind, where = snap.unsure[0][0], snap.unsure[0][1]
        if kind == "cell":
            return (mapper.rect(where[0], where[1], 0.03),)
        if kind == "rack" and 0 <= where < len(reading.rack) and reading.rack[where].rect:
            fw, fh = self.controller.last_frame_size
            x, y, w, h = reading.rack[where].rect
            sx, sy = region.width / fw, region.height / fh
            return (QRectF(x * sx, y * sy, w * sx, h * sy),)
        return ()

    @staticmethod
    def _occupied(reading) -> Callable[[int, int], bool]:
        cells = reading.cells
        rows = len(cells)
        cols = len(cells[0]) if rows else 0

        def occupied(row: int, col: int) -> bool:
            if not (0 <= row < rows and 0 <= col < cols):
                return False
            cell = cells[row][col]
            return bool(cell.letter or cell.blank or cell.uncertain)

        return occupied

    def overlay_scene(self) -> OverlayScene:
        """The suggested play, the guides and the rack outline for the newest reading, in
        overlay points. Nothing here marks tiles that were read."""
        ctrl, snap = self.controller, self.snapshot
        region = self.region_provider()
        mapper = self.overlay_mapper()
        if ctrl is None or snap is None or region is None or mapper is None:
            return OverlayScene()
        reading = ctrl.last_reading
        if snap.status in (Status.PAUSED, Status.NOT_VISIBLE) or reading is None:
            return OverlayScene()
        board, rack = self._outlines(mapper, reading, region)
        known = sum(1 for t in reading.rack if not t.uncertain and (t.letter or t.blank))
        index = self.previewed
        move = None if self.preview_hidden or self._laid_by_hand(index) else self._play(index)
        total = None
        if move is not None and snap.result is not None:
            total = len(snap.result.moves)
        steps = (round(v / 8) for v in (board.x(), board.y(), board.width(), board.height()))
        lock = (region.width, region.height, *steps)
        return OverlayScene(
            move=move,
            rect_of=mapper.rect,
            board=board,
            coverage=snap.coverage,
            rack=rack,
            rack_read=(known, len(reading.rack)),
            value_of=self.profile.tile_value,
            framed=self.board_framed(),
            rank=None if move is None else index + 1,
            total=total,
            asking=self._asking(snap, mapper, reading, region),
            guides_mode=self.settings.guides,
            lock=lock,
            occupied=self._occupied(reading),
        )

    def _log_event(self, text: str) -> None:
        """Append what the tracker decided to a small log, for finding out why it did it."""
        from tilelens.paths import data_dir

        path = data_dir() / "events.log"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > 200_000:
                path.write_text(path.read_text()[-50_000:])
            with path.open("a") as f:
                f.write(f"{time.strftime('%H:%M:%S')} {text}\n")
        except OSError:
            pass

    def _clear_preview(self) -> None:
        self._grid_key = None
        self.overlay.clear()
        self.overlay.hide()

    def refresh_overlay(self, snap: Snapshot | None = None) -> None:
        self.refresh_panel()
        self._apply_capture_mode()
        self._draw_overlay()

    def _draw_overlay(self) -> None:
        if self.settings.overlay_mode == "panel_only":
            self.overlay.clear()
            self.overlay.hide()
            return
        scene = self.overlay_scene()
        region = self.region_provider()
        if scene.empty or region is None:
            self.overlay.clear()
            self.overlay.hide()
            return
        self.overlay.place(region)
        self.overlay.show_scene(scene)
        if not self.overlay.isVisible():
            self.overlay.show()

    def refresh_panel(self) -> None:
        panel = self.panel
        if panel is None:
            return
        if self.settings.overlay_mode == "panel_only" or self.controller is None:
            panel.hide()
            return
        panel.set_compact(self.settings.panel_compact)
        snap = self.snapshot
        age = None
        if snap is not None and snap.published_at is not None and snap.status == Status.READY:
            age = self.controller.clock() - snap.published_at
        panel.show_snapshot(snap, self.selected, age, self.board_framed())
        if snap is None:
            panel.set_setup(*self.setup_state())
        self._place_panel()
        if not panel.isVisible():
            panel.show()
            self._place_panel()

    def _placement_rects(self, region: Region) -> tuple[QRectF | None, QRectF | None]:
        """Board and rack in screen points. They stay at the last place they were seen while
        the game is paused or out of view, so the panel does not jump."""
        ctrl = self.controller
        mapper = self.overlay_mapper()
        reading = ctrl.last_reading if ctrl is not None else None
        if mapper is not None and reading is not None:
            self._outline = self._outlines(mapper, reading, region)
        board, rack = self._outline or (None, None)
        return (
            None if board is None else board.translated(region.x, region.y),
            None if rack is None else rack.translated(region.x, region.y),
        )

    def _place_panel(self) -> None:
        """Beside the board, or where the player put it (stored relative to the region)."""
        region = self.region_provider()
        if region is None:
            return
        offset = self.settings.panel_offset
        if offset is not None:
            want = QPoint(region.x + offset["x"], region.y + offset["y"])
            if self.panel.user_position != want:
                self.panel.set_user_position(want)
        board, rack = self._placement_rects(region)
        self.panel.auto_place(region, board, rack)

    def _panel_moved(self, glass_top_left: QPoint) -> None:
        region = self.region_provider()
        if region is None:
            return
        self.settings.panel_offset = {
            "x": round(glass_top_left.x() - region.x),
            "y": round(glass_top_left.y() - region.y),
        }
        self._offset_timer.start()

    def _panel_reset(self) -> None:
        self.settings.panel_offset = None
        self._offset_timer.stop()
        self.settings_changed.emit("panel_offset")
        self.refresh_panel()

    def _compact_changed(self, compact: bool) -> None:
        if self.settings.panel_compact == compact:
            return
        self.settings.panel_compact = compact
        self.settings_changed.emit("panel_compact")
        self.refresh_panel()


class _NullSource:
    def grab(self):
        return None
