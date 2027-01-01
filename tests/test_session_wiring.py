import copy
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import gameui
import numpy as np
import pytest

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

from PySide6.QtCore import QPoint, QRect  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from test_game_interface import NoSearch  # noqa: E402
from test_not_a_tile import ODD, SIDE, as_tile, copied, on_board, rack_screen, without  # noqa: E402

from tilelens.capture.source import CallableSource  # noqa: E402
from tilelens.paths import calibration_dir  # noqa: E402
from tilelens.platforms.base import Region  # noqa: E402
from tilelens.rules.profile import demo_profile_dir, load_profile  # noqa: E402
from tilelens.state.controller import NO_TILE, Status  # noqa: E402
from tilelens.synth.game import FakeGame, calibration_samples  # noqa: E402
from tilelens.ui import notify  # noqa: E402
from tilelens.ui.design import Appearance  # noqa: E402
from tilelens.ui.main_window import MainWindow  # noqa: E402
from tilelens.ui.session import FAILED_LOOKS, LiveSession  # noqa: E402
from tilelens.ui.settings import Settings  # noqa: E402
from tilelens.vision.autoread import add_screen  # noqa: E402
from tilelens.vision.recognizer import (  # noqa: E402
    MAX_TEMPLATES,
    Calibration,
    Recognizer,
    calibrate,
)

WORDS = Path(__file__).resolve().parents[1] / "profiles" / "demo_words.txt"


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def calibration():
    samples, hint = calibration_samples(range(71, 79), theme="meadow", cell=36)
    return calibrate(samples, FakeGame(seed=71).profile, board_hint=hint)


class Adapter:
    """Records what the session asks of the operating system."""

    name = "recording"

    def __init__(self):
        self.calls: list[tuple[str, int]] = []

    def show_on_all_spaces(self, win_id):
        self.calls.append(("spaces", win_id))
        return True

    def exclude_from_capture(self, win_id):
        self.calls.append(("exclude", win_id))
        return True

    def screen_permission(self):
        return True

    def request_permission(self):
        pass

    def close(self):
        pass


def make(qapp, calibration, tmp_path, *, offset=0, **settings):
    game = FakeGame(seed=5)
    cfg = Settings(calibration=str(tmp_path / "cal.json"), **settings)
    frame = {"img": game.frame()}
    h, w = frame["img"].shape[:2]
    region = {"r": Region(offset, offset, w, h)}
    session = LiveSession(
        cfg,
        source=CallableSource(lambda: frame["img"]),
        region_provider=lambda: region["r"],
        use_process=False,
    )
    session.set_calibration(copy.deepcopy(calibration))
    return session, game, frame, region


def until(qapp, session, statuses=(Status.READY,), limit=5.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        qapp.processEvents()
        snap = session.snapshot
        if snap is not None and snap.status in statuses:
            return snap
        time.sleep(0.01)
    return session.snapshot


def overlaps(a: QRect, b) -> bool:
    return a.intersects(QRect(round(b.x()), round(b.y()), round(b.width()), round(b.height())))


def test_scene_carries_the_rank_the_total_and_the_guides_mode(qapp, calibration, tmp_path):
    session, _, _, _ = make(qapp, calibration, tmp_path, guides="always")
    snap = until(qapp, session)
    assert snap.status == Status.READY
    scene = session.overlay_scene()
    assert scene.rank == 1 and scene.total == len(snap.result.moves)
    assert scene.guides_mode == "always"
    session.select(1, hold=False)
    assert session.overlay_scene().rank == 2
    session.stop()


def test_scene_marks_no_read_tile_and_knows_which_squares_hold_tiles(qapp, calibration, tmp_path):
    session, _, _, _ = make(qapp, calibration, tmp_path)
    until(qapp, session)
    scene = session.overlay_scene()
    assert not hasattr(scene, "seen") and not hasattr(session, "_seen_tiles")
    reading = session.controller.last_reading
    letters = [
        (r, c) for r, row in enumerate(reading.cells) for c, cell in enumerate(row) if cell.letter
    ]
    assert letters and all(scene.occupied(r, c) for r, c in letters)
    assert not scene.occupied(-1, 0) and not scene.occupied(0, 999)
    session.stop()


def test_scene_lock_follows_the_board_not_its_jitter(qapp, calibration, tmp_path):
    session, _, _, region = make(qapp, calibration, tmp_path)
    until(qapp, session)
    first = session.overlay_scene()
    assert session.overlay_scene().lock == first.lock
    old = region["r"]
    region["r"] = Region(old.x, old.y, old.width + 40, old.height)
    assert session.overlay_scene().lock != first.lock
    session.stop()


def test_scene_asks_about_one_tile_only_without_a_hold(qapp, calibration, tmp_path):
    session, _, _, _ = make(qapp, calibration, tmp_path)
    until(qapp, session)
    ctrl = session.controller
    snap = ctrl.snapshot
    reading = ctrl.last_reading
    rack_rect = next(i for i, t in enumerate(reading.rack) if t.rect is not None)
    ctrl._snapshot = replace(snap, unsure=(("rack", rack_rect, "A", ("A", "O")),))
    asked = session.overlay_scene().asking
    assert len(asked) == 1 and asked[0].width() > 0
    ctrl._snapshot = replace(snap, unsure=(("cell", (6, 6), "A", ("A", "O")),))
    cell = session.overlay_scene().asking[0]
    assert cell.width() > 0 and cell.height() > 0
    ctrl._snapshot = replace(snap, unsure=(("cell", (6, 6), "A", ()),), held=0)
    assert session.overlay_scene().asking == ()
    ctrl._snapshot = snap
    assert session.overlay_scene().asking == ()
    session.stop()


def test_select_keeps_hold_semantics_and_ignores_plays_that_are_not_on_show(
    qapp, calibration, tmp_path
):
    session, _, _, _ = make(qapp, calibration, tmp_path)
    snap = until(qapp, session)
    shown = len(snap.result.moves)
    session.select(shown + 4)
    assert session.selected == 0 and session.controller.hold is None
    session.select(1)
    assert session.selected == 1 and session.controller.hold.index == 1
    session.select(1)
    assert session.controller.hold is None
    until(qapp, session)
    session.select(0, hold=False)
    assert session.controller.hold is None
    session.next_card()
    assert session.selected == 1 % shown
    session.stop()


def test_ctrl_shift_digits_pick_the_plays(qapp, calibration, tmp_path):
    session, _, _, _ = make(qapp, calibration, tmp_path)
    snap = until(qapp, session)
    win = MainWindow(session)
    assert [win.shortcuts[f"select_{n}"].key().toString() for n in (1, 2, 3)] == [
        "Ctrl+Shift+1",
        "Ctrl+Shift+2",
        "Ctrl+Shift+3",
    ]
    win.shortcuts["select_2"].activated.emit()
    assert session.selected == 1
    assert session.overlay.scene.rank == 2
    win.shortcuts["select_1"].activated.emit()
    assert session.selected == 0
    if len(snap.result.moves) >= 3:
        win.shortcuts["select_3"].activated.emit()
        assert session.selected == 2 and session.controller.hold.index == 2
    win.close()
    session.stop()


def test_the_panel_sits_beside_the_board_and_not_over_it(qapp, calibration, tmp_path, monkeypatch):
    from PySide6.QtGui import QGuiApplication

    class Screen:
        def availableGeometry(self):
            return QRect(0, 0, 1600, 900)

    monkeypatch.setattr(QGuiApplication, "screenAt", staticmethod(lambda _pt: Screen()))
    session, _, frame, _ = make(qapp, calibration, tmp_path)
    until(qapp, session)
    session.refresh_panel()
    board, rack = session._placement_rects(session.region_provider())
    glass = session.panel.glass_geometry()
    assert board is not None
    assert not overlaps(glass, board), (glass, board)
    if rack is not None:
        assert not overlaps(glass, rack)
    session.stop()


def test_a_dragged_panel_is_saved_relative_to_the_region_and_followed(qapp, calibration, tmp_path):
    session, _, _, region = make(qapp, calibration, tmp_path, offset=100)
    until(qapp, session)
    saved = []
    session.settings_changed.connect(saved.append)
    session.panel.move_glass_to(300, 260)
    session.panel.user_moved = True
    session.panel.moved_by_user.emit(QPoint(300, 260))
    assert session.settings.panel_offset == {"x": 200, "y": 160}
    session._offset_timer.timeout.emit()
    assert saved == ["panel_offset"]
    session.refresh_panel()
    assert session.panel.glass_geometry().topLeft() == QPoint(300, 260)
    old = region["r"]
    region["r"] = Region(old.x + 40, old.y + 20, old.width, old.height)
    session.refresh_panel()
    assert session.panel.glass_geometry().topLeft() == QPoint(340, 280)
    session.panel.reset_user_position()
    assert session.settings.panel_offset is None
    session.refresh_panel()
    assert session.panel.user_position is None
    session.stop()


def test_a_saved_offset_places_the_panel_at_startup(qapp, calibration, tmp_path):
    session, _, _, _ = make(
        qapp, calibration, tmp_path, offset=50, panel_offset={"x": 120, "y": 90}
    )
    until(qapp, session)
    assert session.panel.glass_geometry().topLeft() == QPoint(170, 140)
    session.stop()


def test_the_compact_flag_round_trips_through_the_settings(qapp, calibration, tmp_path):
    session, _, _, _ = make(qapp, calibration, tmp_path, panel_compact=True)
    until(qapp, session)
    assert session.panel.is_compact()
    saved = []
    session.settings_changed.connect(saved.append)
    session.panel.set_compact(False)
    assert session.settings.panel_compact is False and saved == ["panel_compact"]
    session.settings.panel_compact = True
    session.refresh_panel()
    assert session.panel.is_compact()
    session.stop()


@pytest.mark.parametrize("work, pause", [(20, 80), (90, 45), (240, 120)])
def test_a_slow_frame_still_leaves_time_for_the_window(
    qapp, calibration, tmp_path, monkeypatch, work, pause
):
    session, _, _, _ = make(qapp, calibration, tmp_path)
    clock = [100.0]

    def tick():
        clock[0] += work / 1000

    session.controller.tick = tick
    fake_time = SimpleNamespace(monotonic=lambda: clock[0])
    monkeypatch.setattr("tilelens.ui.session.time", fake_time)
    session._tick()
    assert session.timer.interval() == pause
    session.stop()


def test_an_error_in_one_look_does_not_stop_the_loop(qapp, calibration, tmp_path, monkeypatch):
    """The picture that the look did not read stays still. The old plays must not stay with it."""
    session, game, frame, _ = make(qapp, calibration, tmp_path)
    until(qapp, session)

    def fail(picture):
        raise IndexError("one bad look")

    session.timer.stop()
    [*game.opponent_move()]
    frame["img"] = game.frame()
    with monkeypatch.context() as broken, pytest.raises(IndexError):
        broken.setattr(session.controller.recognizer, "read", fail)
        session._tick()
    assert session.timer.isActive() and session.snapshot.result is None
    assert [*until(qapp, session).board.tiles()] == [*game.board.tiles()]
    session.stop()


def test_a_failed_look_does_not_end_a_held_play(qapp, calibration, tmp_path, monkeypatch):
    monkeypatch.setattr("tilelens.ui.session.FAILED_FOR", 0)  # the looks here have no pause
    session, _, frame, _ = make(qapp, calibration, tmp_path)
    plays = until(qapp, session).result
    session.timer.stop()
    session.select(1)
    session._tick()
    reader, looks = session.controller.recognizer, []
    read = reader.read

    def show(color):
        frame["img"] = frame["img"].copy()
        h, w = frame["img"].shape[:2]
        frame["img"][h // 2 : h // 2 + 12, w // 2 : w // 2 + 12] = color

    def fail(picture):
        raise IndexError("one bad look")

    show(0)
    with monkeypatch.context() as broken:
        broken.setattr(reader, "read", fail)
        for _ in range(FAILED_LOOKS):
            with pytest.raises(IndexError):
                session._tick()
            assert session.snapshot.held == 1 and session.snapshot.result is plays
    monkeypatch.setattr(reader, "read", lambda img: looks.append(1) or read(img))
    session._tick()
    assert looks and session.snapshot.held == 1  # the picture that no look read is read now
    monkeypatch.setattr(reader, "read", fail)
    show(255)
    for _ in range(FAILED_LOOKS + 1):
        with pytest.raises(IndexError):
            session._tick()
    assert session.controller.hold is None and session.snapshot.result is None
    session.stop()


@pytest.mark.parametrize("act", ["rescan", "resume", "answer", "let go"])
def test_the_loop_answers_a_click_at_once(qapp, calibration, tmp_path, act):
    session, _, _, _ = make(qapp, calibration, tmp_path)
    until(qapp, session)
    session.controller.confirm_tile = lambda *a: True
    if act == "resume":
        session.toggle_pause()
    if act == "let go":
        session.select(0)
    session.timer.start(5000)
    {
        "rescan": session.rescan,
        "resume": session.toggle_pause,
        "answer": lambda: session.confirm_tile("rack", 0, "A"),
        "let go": lambda: session.select(0),
    }[act]()
    assert session.timer.interval() == 0
    session.timer.stop()
    session.rescan()
    assert not session.timer.isActive()
    session.stop()


def test_the_first_run_checklist_follows_the_session(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("TILELENS_HOME", str(tmp_path / "home"))
    session = LiveSession(
        Settings(), region_provider=lambda: Region(0, 0, 800, 600), use_process=False
    )
    capture, words, game = session.setup_state()
    assert capture is True and game is None
    assert words == (session.lexicon is not None)
    session.show_setup_panel()
    assert session.panel.view.setup
    session.stop()


def bright_frame(luma: int, size=(600, 800)):
    return np.full((*size, 3), luma, np.uint8)


def test_the_appearance_samples_the_backdrop_at_most_once_a_second(
    qapp, calibration, tmp_path, monkeypatch
):
    session, _, frame, _ = make(qapp, calibration, tmp_path, offset=0)
    until(qapp, session)
    appearance = Appearance("auto", qapp)
    session.appearance = appearance
    session.panel.show()
    assert session.panel.material is appearance.material
    fed = []
    monkeypatch.setattr(appearance, "sample", lambda bgr, rect: fed.append(rect))
    ctrl = session.controller
    ctrl.last_frame = frame["img"]
    clock = {"t": 1000.0}
    monkeypatch.setattr("tilelens.ui.session.time.monotonic", lambda: clock["t"])
    session._sampled_at = 0.0
    session._sample_backdrop()
    clock["t"] += 0.4
    session._sample_backdrop()
    assert len(fed) == 1
    clock["t"] += 0.7
    session._sample_backdrop()
    assert len(fed) == 2
    x, y, w, h = fed[0]
    assert w > 0 and h > 0
    session.stop()


def test_a_bright_backdrop_turns_an_auto_panel_light_after_a_few_readings(
    qapp, calibration, tmp_path
):
    session, _, frame, _ = make(qapp, calibration, tmp_path)
    until(qapp, session)
    appearance = Appearance("auto", qapp)
    session.appearance = appearance
    session.panel.show()
    assert appearance.material.dark
    frame["img"] = bright_frame(245, frame["img"].shape[:2])
    session.controller.last_frame = frame["img"]
    for _ in range(4):
        session._sampled_at = 0.0
        session._sample_backdrop()
    assert not appearance.material.dark
    assert not session.panel.material.dark
    assert not session.overlay.glass_material.dark
    session.stop()


def test_a_panel_outside_the_captured_frame_leaves_the_appearance_alone(
    qapp, calibration, tmp_path, monkeypatch
):
    session, _, _, region = make(qapp, calibration, tmp_path)
    until(qapp, session)
    appearance = Appearance("auto", qapp)
    session.appearance = appearance
    session.panel.show()
    region["r"] = Region(5000, 5000, 800, 600)
    fed = []
    monkeypatch.setattr(appearance, "sample", lambda bgr, rect: fed.append(rect))
    session._sampled_at = 0.0
    session._sample_backdrop()
    assert fed == []
    session.stop()


def test_learned_values_reach_the_reader_and_the_loop(qapp, calibration, tmp_path, monkeypatch):
    session, _, _, _ = make(qapp, calibration, tmp_path)
    until(qapp, session)
    monkeypatch.setattr("tilelens.rules.profile.save_learned_values", lambda *a, **k: None)
    monkeypatch.setattr(session, "toast", lambda *a: None)
    learned = []
    session.recognizer.learn_values = learned.append
    assert session.controller.memory.tiles
    session.adopt_values({"A": 2})
    assert learned == [{"A": 2}] and not session.controller.memory.tiles
    assert until(qapp, session).status == Status.READY and session.controller.memory.tiles
    session.stop()


def test_learned_values_wait_until_no_play_is_held(qapp, calibration, tmp_path, monkeypatch):
    """They change the order of the plays, and the hand lays the tiles of one of them."""
    session, _, _, _ = make(qapp, calibration, tmp_path)
    until(qapp, session)
    session.timer.stop()
    learned = []
    monkeypatch.setattr(session, "adopt_values", learned.append)
    session.recognizer.values = SimpleNamespace(trusted=lambda: {"A": 2})
    session.recognizer.known_values = {"A": 1}
    session.select(0)
    session._tick()
    assert session.snapshot.held == 0 and not learned
    session.select(0)
    session._tick()
    assert session.snapshot.held is None and learned == [{"A": 2}]
    session.stop()


def test_a_tile_that_the_player_named_a_blank_is_saved(play, writes):
    game = play(gameui.screen(bag_at=None))
    game.look(save_due=True)
    for named in (False, True):
        if named:
            game.cal.name_rack_tile(shape(0), "?")
        writes.clear()
        game.look(1, save_due=True)
        assert len(writes) == named
    assert len(Calibration.load(game.file).blanks) == 1


def test_confirmations_are_toasts_and_problems_stay_messages(
    qapp, calibration, tmp_path, monkeypatch
):
    session, _, _, _ = make(qapp, calibration, tmp_path)
    until(qapp, session)
    toasts, messages = [], []
    monkeypatch.setattr("tilelens.rules.profile.save_learned_values", lambda *a, **k: None)
    monkeypatch.setattr(notify, "show", lambda *a, **k: toasts.append(a))
    session.message.connect(messages.append)
    session.adopt_values({"A": 2})
    session.toast("Hello")
    assert [t[0] for t in toasts if t[0] == "Hello"] == ["Hello"]
    assert any("Learned tile values" in t[0] for t in toasts)
    assert not any("Learned" in m for m in messages)
    session.note("Confirm rack tile 2")
    assert messages == ["Confirm rack tile 2"]
    session.stop()


def test_a_toast_sits_under_the_panel_when_there_is_room(qapp, calibration, tmp_path):
    session, _, _, _ = make(qapp, calibration, tmp_path)
    until(qapp, session)
    session.panel.show()
    session.toast("Saved", ms=800)
    toast = notify.manager().toast
    assert toast is not None and toast.isVisible()
    panel, tg = session.panel.glass_geometry(), toast.glass_geometry()
    assert not tg.intersects(panel)
    notify.manager().clear()
    session.stop()


def test_windows_are_put_over_every_space_and_hidden_from_capture(qapp, calibration, tmp_path):
    game = FakeGame(seed=5)
    frame = game.frame()
    adapter = Adapter()
    session = LiveSession(
        Settings(calibration=str(tmp_path / "cal.json")),
        adapter=adapter,
        source=CallableSource(lambda: frame),
        region_provider=lambda: Region(0, 0, frame.shape[1], frame.shape[0]),
        use_process=False,
    )
    session.set_calibration(copy.deepcopy(calibration))
    until(qapp, session)
    ids = {int(session.panel.winId()), int(session.overlay.winId())}
    spaces = {w for kind, w in adapter.calls if kind == "spaces"}
    excluded = {w for kind, w in adapter.calls if kind == "exclude"}
    assert ids <= spaces and ids <= excluded
    adapter.calls.clear()
    session.panel.hide()
    session.panel.show()
    assert ("exclude", int(session.panel.winId())) in adapter.calls
    from tilelens.ui.glass_dialog import GlassDialog

    dialog = GlassDialog("Check")
    adapter.calls.clear()
    dialog.show()
    assert ("exclude", int(dialog.winId())) in adapter.calls
    dialog.close()
    session.settings.overlay_mode = "suppress"
    adapter.calls.clear()
    session.panel.hide()
    session.panel.show()
    assert ("spaces", int(session.panel.winId())) in adapter.calls
    assert not any(kind == "exclude" for kind, _ in adapter.calls)
    session.stop()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS window sharing")
def test_real_windows_stay_blurred_excluded_and_on_every_space():
    code = textwrap.dedent(
        """
        import copy, tempfile, time
        from pathlib import Path
        import objc
        from PySide6.QtWidgets import QApplication
        app = QApplication([])
        from AppKit import (
            NSStatusWindowLevel, NSWindowCollectionBehaviorCanJoinAllSpaces, NSWindowSharingNone,
        )
        from tilelens.capture.source import CallableSource
        from tilelens.platforms import get_adapter
        from tilelens.platforms.base import Region
        from tilelens.synth.game import FakeGame, calibration_samples
        from tilelens.ui import notify
        from tilelens.ui.design import Appearance
        from tilelens.ui.session import LiveSession
        from tilelens.ui.settings import Settings
        from tilelens.vision.recognizer import calibrate

        samples, hint = calibration_samples(range(71, 79), theme="meadow", cell=36)
        cal = calibrate(samples, FakeGame(seed=71).profile, board_hint=hint)
        frame = FakeGame(seed=5).frame()
        region = Region(60, 60, frame.shape[1], frame.shape[0])
        settings = Settings(calibration=str(Path(tempfile.mkdtemp()) / "cal.json"))
        session = LiveSession(
            settings, adapter=get_adapter(), source=CallableSource(lambda: frame),
            region_provider=lambda: region, use_process=False,
        )
        appearance = Appearance("dark", app)
        session.appearance = appearance
        session.set_calibration(copy.deepcopy(cal))

        def pump(n=15):
            for _ in range(n):
                app.processEvents()
                time.sleep(0.03)

        def native(w):
            return objc.objc_object(c_void_p=int(w.winId())).window()

        def effects(w):
            content = native(w).contentView()
            return [v for v in content.superview().subviews() if v.identifier()]

        def good(w, blur=True):
            win = native(w)
            ok = [
                win.sharingType() == NSWindowSharingNone,
                bool(win.collectionBehavior() & NSWindowCollectionBehaviorCanJoinAllSpaces),
                win.level() == NSStatusWindowLevel,
            ]
            if blur:
                ok += [len(effects(w)) == 1, w.native_blur]
            return all(ok)

        end = time.monotonic() + 8
        while time.monotonic() < end and not (session.snapshot and session.snapshot.result):
            pump(3)
        pump()
        out = [good(session.panel), good(session.overlay, blur=False)]
        session.panel.hide(); pump(); session.panel.show(); pump()
        out.append(good(session.panel))
        appearance.set_mode("light"); pump(25)
        out += [good(session.panel), not session.panel.material.dark]
        session.panel.set_compact(True); pump()
        out.append(good(session.panel))
        session.panel.set_compact(False); pump()
        out.append(good(session.panel))
        # the menu closes when another program takes the focus
        for _ in range(10):
            session.panel._open_menu(); pump()
            if session.panel.menu.isVisible():
                break
        out.append(session.panel.menu.isVisible() and good(session.panel.menu))
        session.panel.menu.hide()
        session.toast("Saved")
        pump(20)
        out.append(good(notify.manager().toast))
        print("RESULT", len(out), all(out), out)
        session.stop()
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "QT_QPA_PLATFORM": "cocoa"},
    )
    assert "RESULT 9 True" in proc.stdout, proc.stdout + proc.stderr


def displays(session, monkeypatch, regions):
    """Give the session these displays and a loop, without a real capture."""
    from tilelens.synth.views import with_appearance
    from tilelens.vision import locate

    def find(frame, profile):
        if not frame.any():
            raise locate.BoardNotFound("no board")

    monkeypatch.setattr(locate, "locate_board", find)
    monkeypatch.setattr(session, "screen_regions", lambda: regions)
    monkeypatch.setattr(session, "refresh_overlay", lambda *a: None)
    session.profile = with_appearance(session.profile, "apricot")
    session.controller = SimpleNamespace(source=None)
    session.settings.board_screen = 0


def test_the_loop_captures_the_display_where_the_board_was_found(qapp, tmp_path, monkeypatch):
    """The overlay is drawn for that display, so the pictures have to come from it too."""
    regions = [Region(0, 0, 100, 80), Region(100, 0, 200, 150)]
    adapter, board_on = Adapter(), [1]
    adapter.capture = lambda r: np.full((8, 8, 3), regions.index(r) == board_on[0], np.uint8)
    session = LiveSession(Settings(calibration=str(tmp_path / "none.json")), adapter=adapter)
    displays(session, monkeypatch, regions)
    session.find_board_screen()
    assert session.capture_region() == regions[1]
    assert session.controller.source.inner.region == regions[1]
    board_on[0] = None  # the player looks at something else
    session.find_board_screen()
    assert session.capture_region() == session.controller.source.inner.region == regions[1]


def test_a_display_with_another_resolution_is_captured_completely(qapp, tmp_path, monkeypatch):
    regions = [Region(0, 0, 100, 80)]
    session = LiveSession(Settings(calibration=str(tmp_path / "none.json")), adapter=Adapter())
    displays(session, monkeypatch, regions)
    calls = []
    monkeypatch.setattr(session, "refresh_overlay", lambda *a: calls.append(1))
    for width in range(110, 160, 10):
        regions[0] = Region(0, 0, width, 80)
        qapp.primaryScreen().geometryChanged.emit(QRect(0, 0, width, 80))
        assert session.controller.source.inner.region == regions[0]
    assert len(calls) == 5  # each change is handled once


def test_the_app_keeps_running_when_its_windows_close(qapp):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from tilelens.ui import app_main

    QTimer.singleShot(400, QApplication.quit)
    assert app_main.run(demo=True) == 0
    assert QApplication.quitOnLastWindowClosed() is False


def test_the_arrows_preview_the_next_plays_and_leave_a_held_play(qapp, calibration, tmp_path):
    session, game, frame, _ = make(qapp, calibration, tmp_path)
    snap = until(qapp, session)
    moves = snap.result.moves
    assert len(moves) > 6
    pager, cards = session.panel.pager, session.panel.cards
    pager.next.click()
    assert session.selected == 3 and session.controller.hold is None
    scene = session.overlay_scene()
    assert scene.move == moves[3] and (scene.rank, scene.total) == (4, len(moves))
    assert cards[0].move_shown == moves[3] and cards[0].selected

    cards[1].click()
    assert session.controller.hold.index == 4 and pager.range.text() == "4 to 6"
    pager.next.click()
    session.refresh_panel()
    assert session.controller.hold.index == session.selected == 4
    assert session.overlay_scene().move == moves[4]
    assert pager.range.text() != "4 to 6"
    first = cards[0].index
    cards[0].click()
    assert session.controller.hold.index == session.selected == first
    session.stop()


def test_shortcuts_and_the_next_play_use_the_whole_list(qapp, calibration, tmp_path):
    session, _, _, _ = make(qapp, calibration, tmp_path)
    n = len(until(qapp, session).result.moves)
    win = MainWindow(session)
    for want in (1, 2, 3):
        win.shortcuts["next_card"].activated.emit()
        assert session.selected == want
    assert session.panel.pager.range.text() == "4 to 6"
    win.shortcuts["select_2"].activated.emit()
    assert session.controller.hold.index == 1 and session.panel.pager.range.text() == "1 to 3"
    session.select(n - 1)
    win.shortcuts["next_card"].activated.emit()
    assert session.selected == 0
    win.close()
    session.stop()


def test_a_new_position_starts_on_the_first_page(qapp, calibration, tmp_path):
    session, _, _, _ = make(qapp, calibration, tmp_path)
    snap = until(qapp, session)
    session.panel.pager.next.click()
    fewer = replace(snap.result, moves=snap.result.moves[:5])
    session.controller._publish(replace(snap, result=fewer))
    assert session.selected == 3 and session.panel.pager.range.text() == "4 to 5"
    session.controller._publish(replace(snap, pid="another"))
    assert session.selected == 0 and session.panel.pager.range.text() == "1 to 3"
    session.stop()


class Idle(NoSearch):
    def close(self): ...


class Play:
    """A session over a picture of the real game. Its profile and its calibration are files in a
    folder, so the next session there starts as TileLens does after a quit."""

    def __init__(self, folder, frame):
        profile, self.file = folder / "growing-profile.toml", folder / "kept.json"
        if not profile.exists():
            shutil.copy(gameui.FIXTURES / profile.name, profile)
            cal = Calibration.load(gameui.FIXTURES / "calibration.json")
            cal.profile_fingerprint = load_profile(profile).fingerprint()
            cal.save(self.file)
        self.frame, self.now = frame, time.monotonic()
        h, w = frame.shape[:2]
        self.session = LiveSession(
            Settings(profile=str(profile), calibration=str(self.file), words=str(WORDS)),
            source=CallableSource(lambda: self.frame),
            region_provider=lambda: Region(0, 0, w, h),
            use_process=False,
        )
        self.session.solver = Idle()
        assert self.session.start()
        self.own_clock()

    def own_clock(self):
        """The loop looks only when the test does, at the test's time. A reload makes a new loop."""
        self.session.timer.stop()
        self.session.controller.clock = lambda: self.now

    @property
    def cal(self):
        return self.session.recognizer.cal

    def tile(self, square):
        """What the search takes for this square."""
        board = self.session.snapshot.board
        tile = "wall" if board.is_unknown(*square) else board.get(*square)
        return tile if tile in (None, "wall") else tuple(tile)

    def look(self, looks=12, save_due=False):
        """What the panel asks about after a while. save_due: each look is one that can save
        what was learned from play; if not, none is, as in the 5 seconds after such a look."""
        for _ in range(looks):
            self.now += 0.1
            self.session._saved_at = float("-inf" if save_due else "inf")
            self.session._look()
        return [question[:2] for question in self.session.snapshot.unsure]

    def on_file(self):
        return self.file.read_text() == self.cal.to_json()


@pytest.fixture
def play(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("TILELENS_HOME", str(tmp_path / "home"))
    games = []

    def start(frame):
        games.append(Play(tmp_path, frame))
        return games[-1]

    yield start
    for game in games:
        game.session.stop()


@pytest.fixture
def writes(monkeypatch):
    """Each time that a calibration is written to a file."""
    seen, save = [], Calibration.save
    monkeypatch.setattr(Calibration, "save", lambda cal, path: (seen.append(path), save(cal, path)))
    return seen


def full_disk(*what):
    raise OSError("no space left on device")


def cell_screen():
    return gameui.screen(bag_at=None, world=on_board(ODD))


def shape(n):
    """A picture of a letter that is like no other one."""
    return np.eye(1, 24 * 24, n, dtype=np.float32)[0]


def a_new_shape(cal):
    cal.add_template("Q", shape(1))


def a_shape_in_a_full_store(cal):
    """The oldest shape of the letter makes room, so the number of shapes stays."""
    for n in range(MAX_TEMPLATES + 1):
        cal.add_template("Q", shape(n), rack=True)


def a_tile_color(cal):
    assert cal.add_tile_background(np.float32([80, 60, -40]))


def an_empty_square(cal):
    cal.add_empty_glyph(".", shape(2))


def a_blank(cal):
    cal.name_rack_tile(shape(3), "?")


LEARNED = [a_new_shape, a_shape_in_a_full_store, a_tile_color, an_empty_square, a_blank]


def quit_(session):
    session.stop()


def new_words(session):
    session.reload()


def another_profile(session):
    """As the settings window does it."""
    session.settings.profile = str(demo_profile_dir() / "demo_garden.toml")
    session.settings.calibration = None
    session.reload()


ENDS = [quit_, new_words, another_profile]
ENDS_IDS = ["quit", "new words", "another profile"]


def ended(game, end):
    """End the session. True if the file then has the calibration as it was in the session. The
    session that goes on has it from there, and no other file got it."""
    text = game.cal.to_json()
    end(game.session)
    if end is new_words:
        assert game.cal.to_json() == Calibration.from_json(text).to_json()
    assert end is not another_profile or game.session.recognizer is None
    assert not list(calibration_dir().glob("*"))
    return game.file.read_text() == text


@pytest.mark.parametrize(
    "frame, kind, where, answer, save_due",
    [
        (rack_screen, "rack", 2, NO_TILE, False),
        (rack_screen, "rack", 2, NO_TILE, True),
        (rack_screen, "rack", 2, "?", False),
        (rack_screen, "rack", 2, "?", True),
        (rack_screen, "rack", 2, "X", False),
        (lambda: rack_screen(slot=0), "rack", 0, NO_TILE, False),
        (lambda: rack_screen(slot=5), "rack", 5, "?", True),
        (cell_screen, "cell", ODD, NO_TILE, False),
        (cell_screen, "cell", ODD, NO_TILE, True),
        (cell_screen, "cell", ODD, "E", True),
        (cell_screen, "cell", ODD, "e", False),
        (cell_screen, "cell", ODD, "q", True),
        (cell_screen, "cell", ODD, "Z", False),
    ],
)
def test_an_answer_is_in_the_file_at_once(play, frame, kind, where, answer, save_due):
    """The app can end at any moment after the answer, also without a clean quit."""
    game = play(frame())
    assert game.look(save_due=save_due) == [(kind, where)]
    before = game.cal.to_json()
    assert game.session.confirm_tile(kind, where, answer)
    assert game.on_file() and game.cal.to_json() != before
    later = play(frame())
    assert later.cal.to_json() == Calibration.from_json(game.cal.to_json()).to_json()
    assert later.look() == []
    snap = later.session.snapshot
    if kind == "rack":
        others = "".join(ch for i, ch in enumerate("ANJAIKW") if i != where)
        assert snap.rack == Counter(others + answer)
    else:
        assert game.look() == []
        assert later.tile(where) == game.tile(where) == as_tile(answer)


def in_the_panel(game, tile, square=ODD, others=()):
    """others: the squares that the panel asks about too."""
    assert sorted(game.look()) == sorted(("cell", sq) for sq in (square, *others))
    answer = NO_TILE if tile is None else tile[0].lower() if tile[1] else tile[0]
    assert game.session.confirm_tile("cell", square, answer)


def in_the_grid(game, tile):
    """The correction grid: the loop shows it if it may not leave an unclear tile out."""
    game.session.controller.soft = False
    game.look()
    snap = game.session.snapshot
    assert snap.status == Status.CHECK and ODD in snap.reading.uncertain_cells
    assert game.session.controller.apply_corrections({ODD: tile}, asked=snap.reading)


def no_end(session):
    """The app is killed: it gets no call at all."""


def a_closed_panel(session):
    session.panel.close()
    session.overlay.close()


def a_new_automatic_calibration(session):
    """As the calibration window does it for a calibration that was automatic."""
    cal = copy.deepcopy(session.recognizer.cal)
    add_screen(cal, gameui.screen(bag_at=None), session.profile, "ANJAIKW")
    session.set_calibration(cal)


def profile_and_back(session):
    was = session.settings.profile, session.settings.calibration
    another_profile(session)
    session.settings.profile, session.settings.calibration = was
    session.reload()


def a_rescan(session):
    """It takes back only what the player called no tile."""
    session.rescan()


GOES_ON = [
    no_end,
    a_closed_panel,
    a_rescan,
    new_words,
    profile_and_back,
    a_new_automatic_calibration,
]
ALL_ENDS = [quit_, another_profile, *GOES_ON]
BLANK_E, BLANK_Q = ("E", True), ("Q", True)


@pytest.mark.parametrize(
    "tile, how, looks, end",
    [
        *((BLANK_E, in_the_panel, 0, end) for end in ALL_ENDS),
        *((BLANK_E, in_the_grid, 0, end) for end in ALL_ENDS),
        *((BLANK_Q, in_the_panel, 3, end) for end in (no_end, new_words, profile_and_back)),
        *((BLANK_Q, in_the_grid, 3, end) for end in (quit_, a_rescan, a_new_automatic_calibration)),
        (("Z", False), in_the_panel, 3, new_words),
        (("E", False), in_the_grid, 0, no_end),
        (("Z", False), in_the_grid, 3, a_new_automatic_calibration),
        (None, in_the_grid, 0, no_end),
        (None, in_the_grid, 3, new_words),
    ],
    ids=lambda x: getattr(x, "__name__", None),
)
def test_what_a_square_was_named_stays_when_the_session_ends(play, tile, how, looks, end):
    """Also that its tile is a blank, which the picture does not show. The next session does not
    ask, and neither does the same one with its new loop or its new reader."""
    game = play(cell_screen())
    how(game, tile)
    assert (game.look(1 + looks), game.tile(ODD)) == ([], tile)
    end(game.session)
    if end in GOES_ON:
        game.own_clock()
        assert (game.look(), game.tile(ODD)) == ([], tile)
    for _ in range(2):  # the second start has what the first one left
        later = play(cell_screen())
        assert (later.look(), later.tile(ODD)) == ([], tile)


@pytest.mark.parametrize("end", [no_end, quit_, new_words, a_new_automatic_calibration])
@pytest.mark.parametrize(
    "named",
    [
        {ODD: BLANK_E, SIDE: BLANK_Q},
        {SIDE: BLANK_Q, ODD: BLANK_E},
        {SIDE: ("Z", False), ODD: BLANK_Q},
        {ODD: None, SIDE: BLANK_E},
    ],
    ids=["two blanks", "the other order", "a letter first", "no tile first"],
)
def test_each_named_square_stays_when_the_session_ends(play, named, end):
    """The panel asks about two squares. The answers come in two looks, in either order."""

    def signs():
        return gameui.screen(bag_at=None, world=on_board(ODD, on_board(SIDE, text="%")))

    def tiles(game):
        return game.look(), {square: game.tile(square) for square in named}

    game = play(signs())
    first, second = named
    in_the_panel(game, named[first], first, [second])
    in_the_panel(game, named[second], second)
    assert tiles(game) == ([], named)
    end(game.session)
    if end in GOES_ON:
        game.own_clock()
        assert tiles(game) == ([], named)
    assert tiles(play(signs())) == ([], named)


def tile_on(square, world=None):
    """A real tile of the game on the square: the E of DENIED."""
    return gameui.screen(bag_at=None, world=copied((22, 27), square, world))


VIEWS = [(1.0, 60, 90), (1.4, -300, -200), (0.8, 60, 250)]
LATER = {
    "the same": cell_screen,
    **{f"view {v}": lambda v=v: gameui.screen(*v, bag_at=None, world=on_board(ODD)) for v in VIEWS},
    "the sign is gone": lambda: gameui.screen(bag_at=None),
    "another sign": lambda: gameui.screen(bag_at=None, world=on_board(ODD, text="%")),
    "a real tile": lambda: tile_on(ODD),
    "another game": lambda: gameui.screen(bag_at=None, world=without((21, 23), on_board(ODD))),
    "another game, a real tile": lambda: tile_on(ODD, without((21, 23), gameui.board())),
}


def shown(game, frame):
    """What the session asks and takes for each square that it knows."""
    game.frame = frame
    asks, snap = game.look(), game.session.snapshot
    rows, cols = range(snap.board.height), range(snap.board.width)
    known = {(r, c): game.tile((r, c)) for r in rows for c in cols}
    return asks, snap.status, {sq: tile for sq, tile in known.items() if tile != "wall"}


@pytest.mark.parametrize(
    "tile, picture",
    [
        *((BLANK_E, picture) for picture in LATER),
        (BLANK_Q, f"view {VIEWS[1]}"),
        (BLANK_Q, "another game"),
        (("E", False), f"view {VIEWS[2]}"),
        (("E", False), "another sign"),
        (("E", False), "a real tile"),
    ],
)
def test_the_next_session_reads_as_the_session_of_the_answer(play, tile, picture):
    """Whatever the game shows then. The answer counts for its tile in each view, and it ends
    with the game. The first session knows more squares that are out of view, and no others."""
    game = play(cell_screen())
    in_the_panel(game, tile)
    later = play(cell_screen())
    frame = LATER[picture]()
    then, now = shown(game, frame), shown(later, frame)
    assert now[:2] == then[:2]
    assert len(now[2]) > 100 and now[2].items() <= then[2].items()
    if picture == "the same" or picture.startswith("view"):
        assert (then[0], then[2][ODD]) == ([], tile)
        assert shown(later, cell_screen())[2][ODD] == shown(later, frame)[2][ODD] == tile
    if picture.startswith("another game"):
        assert then[2][ODD] != BLANK_E


@pytest.mark.parametrize("then", [None, quit_, new_words], ids=["a look that saves", *ENDS_IDS[:2]])
@pytest.mark.parametrize("tile", [BLANK_E, ("Z", False)])
def test_what_a_square_was_named_leaves_the_file_with_its_game(play, writes, tile, then):
    game = play(cell_screen())
    writes.clear()
    in_the_panel(game, tile)
    game.look(3, save_due=True)
    assert writes == [game.file]  # for the answer, and none for a look after it
    kept = Calibration.load(game.file)
    assert list(kept.board_fixes) == [ODD] and ODD in kept.known_tiles
    game.frame = LATER["another game"]()
    game.look()
    assert writes == [game.file]
    if then is None:
        game.look(3, save_due=True)
    else:
        then(game.session)
    assert writes == [game.file] * 2
    kept = Calibration.load(game.file)
    assert not kept.board_fixes and not kept.known_tiles
    later = play(cell_screen())
    assert later.look() == [] and later.tile(ODD) == (tile[0], False)


@pytest.mark.parametrize("save_due", [False, True])
@pytest.mark.parametrize(
    "frame, kind, where", [(rack_screen, "rack", 2), (cell_screen, "cell", ODD)]
)
def test_a_rescan_is_in_the_file_at_once(play, frame, kind, where, save_due):
    game = play(frame())
    for again in (False, True):
        assert game.look() == [(kind, where)]
        assert game.session.confirm_tile(kind, where, NO_TILE)
        game.look(3, save_due)
        assert Calibration.load(game.file).no_tiles
        game.session.rescan()
        assert game.on_file() and not Calibration.load(game.file).no_tiles
        assert again or play(frame()).look() == [(kind, where)]


@pytest.mark.parametrize("end", ENDS, ids=ENDS_IDS)
@pytest.mark.parametrize(
    "answer, looks", [(NO_TILE, 0), (NO_TILE, 3), ("?", 3), ("rescan", 0), ("rescan", 3)]
)
def test_an_answer_stays_when_the_session_ends(play, end, answer, looks):
    game = play(rack_screen())
    game.look()
    assert game.session.confirm_tile("rack", 2, NO_TILE if answer == "rescan" else answer)
    if answer == "rescan":
        game.look(looks)
        game.session.rescan()
    game.look(looks)
    assert ended(game, end)
    kept = Calibration.load(game.file)
    assert (len(kept.no_tiles), len(kept.blanks)) == (answer == NO_TILE, answer == "?")
    if end is not another_profile:
        assert play(rack_screen()).look() == ([("rack", 2)] if answer == "rescan" else [])


@pytest.mark.parametrize("end", ENDS, ids=ENDS_IDS)
@pytest.mark.parametrize(
    "learn, looks, save_due",
    [
        *((learn, 2, True) for learn in LEARNED),
        (a_new_shape, 0, False),
        (a_shape_in_a_full_store, 0, False),
        (a_shape_in_a_full_store, 2, False),
        (a_blank, 2, False),
    ],
)
def test_what_was_learned_is_in_the_file_when_the_session_ends(play, end, learn, looks, save_due):
    """Also if no look came after it, or none that saves."""
    game = play(gameui.screen(bag_at=None))
    game.look(looks, save_due)
    before = game.cal.to_json()
    learn(game.cal)
    game.look(looks)
    assert game.cal.to_json() != before
    assert ended(game, end)


@pytest.mark.parametrize("then", [None, *ENDS], ids=["a look that saves", *ENDS_IDS])
@pytest.mark.parametrize("answer", [NO_TILE, "?", "rescan"])
def test_an_answer_that_could_not_be_written_is_written_later(play, monkeypatch, answer, then):
    game = play(rack_screen())
    game.look()
    if answer == "rescan":
        assert game.session.confirm_tile("rack", 2, NO_TILE)
    with monkeypatch.context() as disk:
        disk.setattr(Calibration, "save", full_disk)
        if answer == "rescan":
            game.session.rescan()
        else:
            assert game.session.confirm_tile("rack", 2, answer)
    assert not game.on_file()
    if then is None:
        game.look(1, save_due=True)
    else:
        then(game.session)
    kept = Calibration.load(game.file)
    assert (len(kept.no_tiles), len(kept.blanks)) == (answer == NO_TILE, answer == "?")


@pytest.mark.parametrize("then", [None, quit_], ids=["a look that saves", "quit"])
@pytest.mark.parametrize("answer", [NO_TILE, "?", "rescan"])
def test_a_reload_keeps_an_answer_that_it_could_not_write(play, monkeypatch, answer, then):
    """The session goes on with the same file, so it has the answer until the file takes it."""
    game = play(rack_screen())
    game.look()
    if answer == "rescan":
        assert game.session.confirm_tile("rack", 2, NO_TILE)
    with monkeypatch.context() as disk:
        disk.setattr(Calibration, "save", full_disk)
        if answer == "rescan":
            game.session.rescan()
        else:
            assert game.session.confirm_tile("rack", 2, answer)
        before = game.cal.to_json()
        new_words(game.session)
        assert game.cal.to_json() == before and not game.on_file()
    if then is None:
        game.look(1, save_due=True)
    else:
        then(game.session)
    kept = Calibration.load(game.file)
    assert game.on_file()
    assert (len(kept.no_tiles), len(kept.blanks)) == (answer == NO_TILE, answer == "?")


@pytest.mark.parametrize("window_closed", [False, True])
@pytest.mark.parametrize("learn", [a_new_shape, a_shape_in_a_full_store, a_blank])
def test_a_quit_of_the_app_saves_what_was_learned(
    qapp, tmp_path, monkeypatch, learn, window_closed
):
    """Also after its window was closed: the app runs on then."""
    from PySide6.QtCore import QTimer

    from tilelens.ui import app_main

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))  # the demo has its calibration there
    shells, shell_of = [], app_main.App
    monkeypatch.setattr(
        app_main, "App", lambda *a, **k: shells.append(shell_of(*a, **k)) or shells[0]
    )

    def leave():
        shell = shells[0]
        if window_closed:
            shell.window.close()
        shell.session._saved_at = float("inf")
        learn(shell.session.recognizer.cal)
        QApplication.quit()

    QTimer.singleShot(400, leave)
    assert app_main.run(demo=True) == 0
    session = shells[0].session
    assert Path(session.settings.calibration).parent == tmp_path
    assert Path(session.settings.calibration).read_text() == session.recognizer.cal.to_json()


def test_a_quit_saves_what_was_learned_if_the_settings_cannot_be_saved(play, monkeypatch):
    from tilelens.ui import app_main

    game = play(gameui.screen(bag_at=None))
    game.look(2, save_due=True)
    a_new_shape(game.cal)
    monkeypatch.setattr(Settings, "save", full_disk)
    shell = SimpleNamespace(
        demo=False, settings=game.session.settings, session=game.session, fake=None
    )
    with pytest.raises(OSError):
        app_main.App.shutdown(shell)
    assert game.on_file()


@pytest.mark.parametrize("learn", [f for f in LEARNED if f is not a_shape_in_a_full_store])
def test_a_look_writes_the_file_only_for_something_new(play, writes, learn):
    game = play(rack_screen())
    game.look(save_due=True)
    writes.clear()
    game.look(save_due=True)
    assert writes == []
    learn(game.cal)
    game.look(3)
    assert writes == []
    game.look(3, save_due=True)
    assert writes == [game.file] and game.on_file()
    assert game.session.confirm_tile("rack", 2, NO_TILE)
    assert writes == [game.file] * 2 and game.on_file()
    game.look(save_due=True)
    writes.clear()
    for _ in range(2):  # the second one has nothing to take back
        game.session.rescan()
        assert writes == [game.file] and game.on_file()


def test_a_new_calibration_from_the_old_one_keeps_the_answers(play):
    game = play(cell_screen())
    game.look()
    assert game.session.confirm_tile("cell", ODD, NO_TILE)
    cal = copy.deepcopy(game.cal)
    add_screen(cal, gameui.screen(bag_at=None), game.session.profile, "ANJAIKW")
    game.session.set_calibration(cal)
    assert game.cal is cal and len(Calibration.load(game.file).no_tiles) == 1
    a_new_shape(game.cal)
    assert ended(game, quit_)


@pytest.mark.parametrize("learn", [None, *LEARNED])
def test_a_reader_that_no_file_gave_is_saved_when_it_learned(qapp, calibration, tmp_path, learn):
    """The end-to-end run puts its own reader in before the start. Its calibration goes where
    the settings say, but not as it came."""
    file = tmp_path / "cal.json"
    session = LiveSession(
        Settings(calibration=str(file)),
        source=CallableSource(FakeGame(seed=5).frame),
        region_provider=lambda: Region(0, 0, 800, 600),
        use_process=False,
    )
    reader = session.recognizer = Recognizer(copy.deepcopy(calibration), session.profile)
    assert session.start()
    until(qapp, session)
    session._saved_at = float("-inf")
    session._look()
    if learn is not None:
        learn(reader.cal)
    session.stop()
    assert file.exists() == (learn is not None)
    assert learn is None or file.read_text() == reader.cal.to_json()


def test_a_reader_that_was_changed_for_another_is_saved_when_the_session_ends(
    qapp, calibration, tmp_path
):
    session, _, _, _ = make(qapp, calibration, tmp_path)
    reader = session.recognizer = Recognizer(copy.deepcopy(calibration), session.profile)
    a_new_shape(reader.cal)
    session.stop()
    assert (tmp_path / "cal.json").read_text() == reader.cal.to_json()


def test_corrections_of_the_check_window_are_in_the_file_at_once(
    qapp, calibration, tmp_path, writes
):
    letter = min(t.letter for t in FakeGame(seed=5).position()[0].tiles() if not t.blank)
    lacking = copy.deepcopy(calibration)
    lacking.templates.pop(letter)
    lacking.rack_templates.pop(letter, None)
    session, game, frame, _ = make(qapp, lacking, tmp_path)
    session.controller.soft = False  # each unclear tile goes to the check window
    session._saved_at = float("inf")
    reading = until(qapp, session, (Status.CHECK,)).reading
    session.timer.stop()
    fixes = {square: game.board.get(*square) for square in reading.uncertain_cells}
    rack = [tile for tile in game.rack if tile is not None]
    rack_fixes = {i: rack[i] for i, tile in enumerate(reading.rack) if tile.uncertain}
    writes.clear()
    assert fixes and session.controller.apply_corrections(fixes, rack_fixes=rack_fixes)
    cal, file = session.recognizer.cal, tmp_path / "cal.json"
    assert cal.templates[letter]
    assert writes == [file] and file.read_text() == cal.to_json()
    # the next start, with the reader of a calibration by hand: it knows the tiles of this game
    later = LiveSession(
        Settings(calibration=str(file)),
        source=CallableSource(lambda: frame["img"]),
        region_provider=session.region_provider,
        use_process=False,
    )
    assert later.start() and later.controller.memory.tiles == session.controller.memory.tiles
    assert fixes.keys() <= later.controller.memory.tiles.keys()
    snap = until(qapp, later)
    assert snap.status == Status.READY and snap.board == session.snapshot.board
    assert later.controller.memory.tiles.keys() == session.controller.memory.tiles.keys()
    for each in (later, session):
        each.stop()


@pytest.mark.parametrize("remove", [True, False])
@pytest.mark.parametrize("quit_after_switch", [True, False])
def test_pending_answer_survives_a_profile_switch(play, monkeypatch, remove, quit_after_switch):
    game = play(rack_screen())
    game.look()
    session = game.session
    profile = session.settings.profile
    if remove:
        assert session.confirm_tile("rack", 2, NO_TILE)
    with monkeypatch.context() as disk:
        disk.setattr(Calibration, "save", full_disk)
        if remove:
            session.rescan()
        else:
            assert session.confirm_tile("rack", 2, NO_TILE)
        another_profile(session)
    if quit_after_switch:
        session.stop()
    else:
        session.settings.profile, session.settings.calibration = profile, str(game.file)
        session.reload()
        assert len(game.cal.no_tiles) == int(not remove)
    assert len(Calibration.load(game.file).no_tiles) == int(not remove)


def test_two_pending_profiles_keep_their_own_changes(play, calibration, monkeypatch, tmp_path):
    game = play(rack_screen())
    s = game.session
    game.look()
    other = tmp_path / "other.json"
    second = copy.deepcopy(calibration)
    second.save(other)
    with monkeypatch.context() as disk:
        disk.setattr(Calibration, "save", full_disk)
        assert s.confirm_tile("rack", 2, NO_TILE)
        s.settings.profile = str(demo_profile_dir() / "demo_garden.toml")
        s.settings.calibration = str(other)
        s.reload()
        a_blank(game.cal)
        another_profile(s)
    s.stop()
    assert len(Calibration.load(game.file).no_tiles) == 1
    assert len(Calibration.load(other).blanks) == len(second.blanks) + 1


@pytest.mark.parametrize("replace_profile", [True, False])
def test_pending_write_respects_a_changed_file(play, monkeypatch, replace_profile):
    game = play(rack_screen())
    game.look()
    s = game.session
    with monkeypatch.context() as disk:
        disk.setattr(Calibration, "save", full_disk)
        assert s.confirm_tile("rack", 2, NO_TILE)
        another_profile(s)
    other = Calibration.load(game.file)
    if replace_profile:
        other.profile_fingerprint = s.profile.fingerprint()
    a_blank(other)
    other.save(game.file)
    messages = []
    s.message.connect(messages.append)
    s.stop()
    kept = Calibration.load(game.file)
    assert kept.profile_fingerprint == other.profile_fingerprint
    assert len(kept.blanks) == len(other.blanks)
    assert len(kept.no_tiles) == int(not replace_profile)
    if replace_profile:
        assert messages


def test_damaged_known_tile_offers_recalibration(play):
    import json

    game = play(rack_screen())
    messages = []
    game.session.message.connect(messages.append)
    data = json.loads(game.file.read_text())
    data["known_tiles"] = [[3, 4, "E", False, None, None]]
    game.file.write_text(json.dumps(data))
    game.session.reload()
    assert any("could not be read" in message for message in messages)
    assert game.session.recognizer is None


def test_each_calibration_record_is_checked_before_use(calibration):
    import json

    data = json.loads(calibration.to_json())
    glyph = next(iter(data["templates"].values()))[0]
    old = {
        k: data[k]
        for k in (
            "profile_fingerprint",
            "image_size",
            "grid",
            "rack_band",
            "rack_tile",
            "rack_proto",
            "empty",
            "tiles",
            "normal_ink",
            "blank_ink",
            "values_expected",
            "templates",
        )
    }
    assert Calibration.from_json(json.dumps(old)).version == 1
    data["known_tiles"] = [[1, 2, "E", False, 32, 0.9]]
    data["board_fixes"] = [[1, 2, glyph, None, False]]
    data["no_tiles"] = [
        dict(
            vec=glyph,
            ink=[50, 1, 2],
            background=[80, 3, 4],
            marked=False,
            own=True,
            square=[2, 3],
            spot=[0.3, 0.5],
        )
    ]
    data["tile_backgrounds"] = [[55, 1, 1]]
    data["masks"] = [[0, 0, 5, 5]]
    data["blanks"] = [glyph]
    assert Calibration.from_json(json.dumps(data)).known_tiles[1, 2][2] == 32

    def reject(field, value):
        with pytest.raises(ValueError):
            Calibration.from_json(json.dumps({**data, field: value}))

    for field in data:
        if field in ("label_ink", "blank_value_ink", "value_ink", "blank_ink"):
            reject(field, [True, 0, 0])
        else:
            reject(field, None)
    for bad in ("1", True, float("nan"), float("inf"), -float("inf")):
        for field in ("rack_tile", "version"):
            reject(field, bad)
        for field in data["grid"]:
            reject("grid", {**data["grid"], field: bad})
        reject("rack_proto", {**data["rack_proto"], "radius": bad})
        for index in (0, 1, 4, 5):
            row = data["known_tiles"][0].copy()
            row[index] = bad
            reject("known_tiles", [row])
        reject("no_tiles", [{**data["no_tiles"][0], "spot": [0, bad]}])
    for field, values in {
        "known_tiles": [-1, False, "EE", 1, 0, 2],
        "board_fixes": [False, -1, "bad", 4, "no"],
    }.items():
        for index, bad in enumerate(values):
            row = data[field][0].copy()
            row[index] = bad
            reject(field, [row])
    for field, bad in dict(
        vec="", ink=[0], background="red", marked=0, own=1, square=[-1, 1], spot=[0, 2]
    ).items():
        reject("no_tiles", [{**data["no_tiles"][0], field: bad}])
    for field in ("templates", "empty_glyphs", "rack_templates"):
        reject(field, {"E": "bad"})
    for field in ("board_fixes", "known_tiles", "blanks", "no_tiles", "masks", "tile_backgrounds"):
        reject(field, {})
    reject("image_size", [0, 1])
    reject("rack_band", [2, 3, 1, 1])
    reject("tiles", [{**data["tiles"][0], "mean": [1, 2]}])
    reject("rack_proto", {**data["rack_proto"], "state": 5})
    reject("profile_fingerprint", "")
    reject("masks", [[0, 0, 0, 0]])


def test_a_letter_without_case_can_be_loaded(calibration):
    cal = copy.deepcopy(calibration)
    cal.add_template("\u05d0", shape(1))
    assert "\u05d0" in Calibration.from_json(cal.to_json()).templates
    cal.templates["q"] = cal.templates.pop("\u05d0")
    with pytest.raises(ValueError):
        Calibration.from_json(cal.to_json())


def test_a_file_of_another_profile_is_reported_once(play, monkeypatch):
    game = play(rack_screen())
    game.look()
    s = game.session
    messages = []
    s.message.connect(messages.append)
    with monkeypatch.context() as disk:
        disk.setattr(Calibration, "save", full_disk)
        s.confirm_tile("rack", 2, NO_TILE)
    other = Calibration.load(game.file)
    mine, other.profile_fingerprint = other.profile_fingerprint, "another"
    other.save(game.file)
    for _ in range(12):
        s._save_calibration()
    assert sum("changed profile" in message for message in messages) == 1
    other.profile_fingerprint = mine
    other.save(game.file)
    assert s._save_calibration()
    assert len(Calibration.load(game.file).no_tiles) == 1


@pytest.mark.parametrize("damage", ["", "{", '{"version": 1}', "\udcff"])
def test_a_pending_write_replaces_a_damaged_file(play, monkeypatch, damage):
    game = play(rack_screen())
    game.look()
    with monkeypatch.context() as disk:
        disk.setattr(Calibration, "save", full_disk)
        game.session.confirm_tile("rack", 2, NO_TILE)
    game.file.write_bytes(damage.encode(errors="surrogateescape"))
    assert game.session._save_calibration()
    assert len(Calibration.load(game.file).no_tiles) == 1
