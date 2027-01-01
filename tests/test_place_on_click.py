"""A click on a card, from the pointer over the panel to the tiles on the fake game's board."""

import copy
import math
import re
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

from fakehand import FakeHand  # noqa: E402
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QEnterEvent, QFontMetricsF, QKeyEvent, QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402
from test_placing import PLAYER, player_does  # noqa: E402

from tilelens.capture.source import CallableSource  # noqa: E402
from tilelens.placing.hand import PRESSED, Hand  # noqa: E402
from tilelens.placing.placer import MAYBE_SELECTED  # noqa: E402
from tilelens.platforms.base import Region  # noqa: E402
from tilelens.rules.board import Tile  # noqa: E402
from tilelens.rules.profile import Placing  # noqa: E402
from tilelens.state.controller import Status  # noqa: E402
from tilelens.synth.game import FakeGame, calibration_samples  # noqa: E402
from tilelens.ui.fakegame import FakeGameWindow  # noqa: E402
from tilelens.ui.main_window import MainWindow  # noqa: E402
from tilelens.ui.session import FAILED_LOOKS, LiveSession  # noqa: E402
from tilelens.ui.settings import Settings  # noqa: E402
from tilelens.vision.recognizer import calibrate  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def calibration():
    samples, hint = calibration_samples(range(71, 79), theme="meadow", cell=36)
    return calibrate(samples, FakeGame(seed=71).profile, board_hint=hint)


class OnWindow:
    """The fake game window as the hand sees it: mouse and key events in screen points."""

    def __init__(self, window):
        self.window = window

    def _send(self, kind, at, buttons):
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        button = none if kind == QEvent.Type.MouseMove else left
        local = QPointF(self.window.view.mapFromGlobal(QPoint(round(at[0]), round(at[1]))))
        keys = Qt.KeyboardModifier.NoModifier
        event = QMouseEvent(kind, local, QPointF(*at), button, buttons, keys)
        QApplication.sendEvent(self.window.view, event)

    def press(self, x, y):
        self._send(QEvent.Type.MouseButtonPress, (x, y), Qt.MouseButton.LeftButton)

    def carry(self, x, y):
        self._send(QEvent.Type.MouseMove, (x, y), Qt.MouseButton.LeftButton)

    def release(self, x, y):
        self._send(QEvent.Type.MouseButtonRelease, (x, y), Qt.MouseButton.NoButton)

    def name_blank(self, letter):
        event = QKeyEvent(QEvent.Type.KeyPress, 0, Qt.KeyboardModifier.NoModifier, letter.lower())
        QApplication.sendEvent(self.window, event)


class Play:
    def __init__(self, qapp, calibration, tmp_path, *, rack=None, hand=None, **settings):
        self.qapp = qapp
        self.window = FakeGameWindow(seed=5, script=False)
        self.game = self.window.game
        if rack is not None:
            self.game.rack = list(rack)
            self.window.redraw()
        self.window.show()
        self.hand = hand or FakeHand(OnWindow(self.window))
        self.session = LiveSession(
            Settings(calibration=str(tmp_path / "cal.json"), **settings),
            source=CallableSource(self.window.current_frame),
            region_provider=self.window.capture_region,
            use_process=False,
            hand=self.hand,
        )
        self.panel = self.session.panel
        self.session.set_calibration(copy.deepcopy(calibration))
        self.until(lambda: self.session.snapshot.status == Status.READY)

    @property
    def moves(self):
        return self.session.snapshot.result.moves

    def until(self, true, limit=10.0):
        end = time.monotonic() + limit
        while not true():
            assert time.monotonic() < end, (self.session.snapshot, self.panel.view.notice)
            self.qapp.processEvents()
            time.sleep(0.002)

    def pause(self, seconds=0.3):
        end = time.monotonic() + seconds
        self.until(lambda: time.monotonic() >= end)

    def point_at(self, card):
        at = QPointF(5, 5)
        QApplication.sendEvent(card, QEnterEvent(at, at, QPointF(card.mapToGlobal(QPoint(5, 5)))))

    def point_away(self, card):
        QApplication.sendEvent(card, QEvent(QEvent.Type.Leave))

    def click(self, card):
        """The pointer has to be over a card to click it."""
        self.point_at(card)
        QTest.mouseClick(card, Qt.MouseButton.LeftButton)

    def wait_for_hand(self):
        self.until(lambda: not self.session.placing)

    def laid(self):
        return self.game.tentative

    def close(self):
        self.session.stop()
        self.window.close()


@pytest.fixture
def start(qapp, calibration, tmp_path):
    made = []

    def make(**kw):
        made.append(Play(qapp, calibration, tmp_path, **kw))
        return made[-1]

    yield make
    for play in made:
        play.close()


def wants(move):
    return {(t.row, t.col): (t.letter, t.blank) for t in move.tiles}


@pytest.mark.parametrize("closes", [False, True])
def test_from_the_pointer_over_a_card_to_the_next_turn(start, closes):
    p = start(rack="AEIRT?Q")
    p.game.closes_gaps = closes
    session, ctrl, overlay = p.session, p.session.controller, p.session.overlay
    index = next(i for i in (1, 2) if any(t.blank for t in p.moves[i].tiles))
    move, searches = p.moves[index], ctrl.searches_started

    p.point_at(p.panel.cards[index])
    assert overlay.move_shown is move and session.overlay_scene().rank == index + 1
    p.pause()
    assert overlay.move_shown is move
    assert ctrl.hold is None and ctrl.searches_started == searches and session.selected == 0
    p.point_away(p.panel.cards[index])
    assert overlay.move_shown is p.moves[0]

    p.click(p.panel.cards[index])
    assert ctrl.hold.index == index and session.placing
    p.until(lambda: session._hand_works)
    while session._hand_works:
        assert overlay.move_shown is None, "the tiles themselves are on the way"
        p.qapp.processEvents()
    assert p.laid() == wants(move)
    assert not p.panel.view.notice.text.startswith("The ")
    assert ctrl.hold.index == index and overlay.move_shown is None
    other = p.panel.cards[0]
    p.point_at(other)
    assert overlay.move_shown is p.moves[0]
    p.point_away(other)
    assert overlay.move_shown is None
    assert ctrl.events[-1][1].startswith(("placing ended: every tile", "hold: tiles"))
    before = p.game.board
    p.pause(0.5)
    assert p.game.board is before, "the turn is the player's to submit"

    for _ in p.game.submit():
        p.window.redraw()
    p.until(lambda: ctrl.hold is None)
    p.until(lambda: session.snapshot.board == p.game.board and session.snapshot.result)
    assert session.snapshot.held is None and overlay.move_shown is p.moves[0]


def test_the_play_is_on_show_again_after_the_hand_stopped_early(start):
    p = start()
    p.click(p.panel.cards[0])
    p.until(lambda: p.hand.down)
    assert p.session.overlay.move_shown is None
    p.session.stop_placing("Stopped")
    p.wait_for_hand()
    assert p.session.overlay.move_shown is p.moves[0]


def test_the_play_is_on_show_again_after_placing_was_turned_off(start):
    p = start(rack="STONEAR")
    p.session.choose(0)
    p.until(lambda: p.hand.down)
    p.session.settings.place_on_click = False
    p.session.turn_placing_off()
    p.wait_for_hand()
    assert p.session.controller.hold is not None and not p.laid()
    assert p.session.overlay.move_shown is p.moves[0]


def test_a_play_of_a_later_page_is_shown_and_placed(start):
    p = start()
    p.panel.pager.next.click()
    card = p.panel.cards[1]
    p.point_at(card)
    assert p.session.overlay.move_shown is p.moves[4]
    p.point_away(card)
    assert p.session.overlay.move_shown is p.moves[3]
    p.click(card)
    p.wait_for_hand()
    assert p.laid() == wants(p.moves[4])


def test_the_held_play_comes_back_when_the_pointer_leaves(start):
    p = start(place_on_click=False)
    p.click(p.panel.cards[1])
    p.point_away(p.panel.cards[1])
    p.point_at(p.panel.cards[2])
    assert p.session.overlay.move_shown is p.moves[2] and p.session.controller.hold.index == 1
    p.point_away(p.panel.cards[2])
    assert p.session.overlay.move_shown is p.moves[1]


def test_the_pointer_over_a_card_follows_a_new_position(start):
    p = start()
    p.point_at(p.panel.cards[1])
    before = p.moves[1]
    for _ in p.game.opponent_move():
        p.window.redraw()
    p.window.redraw()
    p.until(lambda: p.session.snapshot.board == p.game.board and p.session.snapshot.result)
    assert p.session.overlay.move_shown in (p.moves[0], p.moves[1]) and before not in p.moves[:1]


def test_with_the_setting_off_a_click_only_holds(start):
    p = start(place_on_click=False)
    p.click(p.panel.cards[1])
    p.pause()
    assert p.session.controller.hold.index == 1 and not p.hand.log and not p.laid()
    p.click(p.panel.cards[1])
    assert p.session.controller.hold is None


def test_without_the_permission_a_click_holds_and_the_panel_says_it_once(start):
    p = start()
    p.hand.trusted = False
    p.click(p.panel.cards[1])
    assert p.session.controller.hold.index == 1 and not p.session.placing
    assert "Accessibility" in p.panel.banner.text() and p.hand.asked == 1
    p.panel.banner.action.click()
    assert p.hand.opened == 1
    p.click(p.panel.cards[2])
    assert p.hand.asked == 1 and "Accessibility" not in p.panel.banner.text()
    p.hand.trusted = True
    p.click(p.panel.cards[2])
    p.wait_for_hand()
    assert p.laid() == wants(p.moves[2])


def test_another_system_says_that_it_cannot_place(start):
    p = start(hand=Hand())
    p.click(p.panel.cards[1])
    assert p.session.controller.hold.index == 1 and not p.session.placing
    assert "cannot place tiles on this system" in p.panel.banner.text()
    window = MainWindow(p.session)
    assert not window.place_switch.isEnabled()
    window.close()


def test_a_stop_is_explained_and_the_next_click_goes_on(start):
    p = start(rack="STONEAR")
    move = p.moves[0]
    p.click(p.panel.cards[0])
    p.until(lambda: len(p.laid()) == 1)
    p.hand.at = (p.hand.at[0] + 40, p.hand.at[1])
    p.wait_for_hand()
    assert not p.hand.down and p.hand.at == (5.0, 5.0)
    assert p.panel.banner.text() == "You moved the mouse. Click the play again to go on."
    assert len(p.laid()) < len(move.tiles) and p.session.controller.hold.index == 0
    p.click(p.panel.cards[0])
    assert p.session.placing
    p.wait_for_hand()
    assert p.laid() == wants(move)
    p.click(p.panel.cards[0])
    assert p.session.controller.hold is None and not p.session.placing


def test_a_note_about_something_else_stays_when_the_hold_ends(start):
    p = start(rack="STONEAR")
    p.click(p.panel.cards[0])
    p.until(lambda: p.hand.down)
    p.hand.player = "You pressed Escape"
    p.wait_for_hand()
    p.session.note("Confirm rack tile 2")
    p.session.release_hold()
    p.pause()
    assert p.session.controller.hold is None and p.panel.banner.text() == "Confirm rack tile 2"


def test_letting_go_of_the_play_stops_the_hand(start):
    p = start()
    p.click(p.panel.cards[0])
    p.until(lambda: p.hand.down)
    rack = list(p.game.rack)
    p.session.rescan()
    assert p.session.controller.hold is None and p.session.placing, "the tile is in the air"
    p.wait_for_hand()
    assert not p.hand.down and p.game.rack == rack and not p.laid()
    assert p.panel.view.notice is None


def test_a_board_that_moves_under_the_hand_stops_it(start):
    p = start()
    p.click(p.panel.cards[0])
    p.until(lambda: p.hand.down)
    region = p.window.capture_region()
    p.session.region_provider = lambda: Region(region.x + 60, region.y, region.width, region.height)
    p.wait_for_hand()
    assert not p.hand.down and p.panel.banner.text().startswith("The board moved")


def test_changes_that_the_hand_makes_do_not_count_against_the_hold(start, monkeypatch):
    p = start()
    p.click(p.panel.cards[0])
    p.until(lambda: p.hand.down)
    hold = p.session.controller.hold
    hold.other_frames = hold.clear_frames = 2
    monkeypatch.setattr(p.session.controller, "tick", lambda: None)
    p.session._look()
    assert hold.other_frames == hold.clear_frames == 0


def test_each_look_reads_the_picture_anew_while_the_hand_works(start):
    """A picture that seems the same as the last one can show other tiles: effects of the game
    fade slowly."""
    p = start()
    ctrl, reads = p.session.controller, []
    read = p.session.recognizer.read
    p.session.recognizer.read = lambda frame: (reads.append(1), read(frame))[1]
    p.click(p.panel.cards[0])
    p.until(lambda: p.hand.down)
    still = p.window.current_frame()
    ctrl.source = CallableSource(lambda: still)
    p.session._look()
    del reads[:]
    for _ in range(4):
        p.session._move_hand()
        p.session._look()
    assert p.session.placing and len(reads) == 4


def test_the_next_frame_is_read_once_on_request_though_it_seems_the_same(start):
    p = start()
    ctrl, reads = p.session.controller, []
    p.until(lambda: not p.session.snapshot.result.more)
    p.session.timer.stop()
    still, read = p.window.current_frame(), p.session.recognizer.read
    ctrl.source = CallableSource(lambda: still)
    for _ in range(3):
        p.session._look()
    p.session.recognizer.read = lambda frame: (reads.append(1), read(frame))[1]
    p.session._look()
    assert not reads
    ctrl.read_next()
    for _ in range(3):
        p.session._look()
    assert len(reads) == 1


class BrokenLooks:
    """Makes looks of the session raise: in the controller ("tick"), while the view for the hand
    is made ("view") or in the hand ("hand"). Each look uses up the first entry of `plan`, and
    "." is a look that works. The loop goes on, and `errors` keeps what it met."""

    def __init__(self, p, monkeypatch):
        self.plan, self.errors = [], []
        session = p.session
        places = {
            "tick": (session.controller, "tick"),
            "view": (session, "_game_view"),
            "hand": (session.placer, "look"),
        }
        for what, (owner, name) in places.items():
            monkeypatch.setattr(owner, name, self._breaks(what, getattr(owner, name)))
        monkeypatch.setattr(session, "_look", self._keeps(session._look))

    def _breaks(self, what, real):
        def run(*args):
            if self.plan[:1] == [what]:
                raise RuntimeError(f"the {what} broke")
            return real(*args)

        return run

    def _keeps(self, look):
        def run():
            try:
                look()
            except RuntimeError as exc:
                self.errors.append(exc)
            finally:
                del self.plan[:1]

        return run


MOMENTS = {
    "before the first tile": lambda p: p.session._hand_works and not p.hand.log,
    "the first tile in the air": lambda p: p.hand.down and not p.laid(),
    "between two tiles": lambda p: len(p.laid()) == 1 and not p.hand.down,
    "the second tile in the air": lambda p: len(p.laid()) == 1 and p.hand.down,
}


@pytest.mark.parametrize(
    "moment, what, times",
    [(moment, what, 1) for moment in MOMENTS for what in ("tick", "view", "hand")]
    + [("the first tile in the air", what, 1000) for what in ("tick", "view", "hand")]
    + [("between two tiles", "view", 3)],
)
def test_the_first_look_that_fails_stops_the_hand(start, monkeypatch, moment, what, times):
    p = start(rack="STONEAR")
    letters = sorted(p.game.rack)
    p.click(p.panel.cards[0])
    p.until(lambda: MOMENTS[moment](p))
    laid, sent, in_the_air = dict(p.laid()), len(p.hand.log), p.hand.down
    looks = BrokenLooks(p, monkeypatch)
    looks.plan += [what] * times
    p.session._tick()
    assert len(looks.errors) == 1
    p.wait_for_hand()
    assert p.laid() == laid and not p.hand.down
    assert [kind for kind, _ in p.hand.log[sent:]] == ["release"] * in_the_air
    assert sorted([t for t in p.game.rack if t] + [t for t, _ in laid.values()]) == letters
    ended = [text for _, text in p.session.controller.events if text.startswith("placing ended")]
    assert ended == ["placing ended: A look at the game failed"]


@pytest.mark.parametrize(
    "row",
    [
        "view " * 6,
        "hand " * 6,
        "tick view " * 3,
        "view hand tick tick hand view",
        "view view view view view . hand hand tick view view tick",
        "tick . view . hand . " + "hand " * 6,
    ],
)
def test_failed_looks_of_each_kind_count_in_a_row(start, monkeypatch, row):
    monkeypatch.setattr("tilelens.ui.session.FAILED_FOR", 0)  # the looks here have no pause
    p = start(rack="STONEAR")
    p.click(p.panel.cards[0])
    p.until(lambda: p.hand.down)
    looks, in_a_row = BrokenLooks(p, monkeypatch), 0
    for what in row.split():
        assert p.session.controller.hold is not None
        looks.plan.append(what)
        p.session._look()
        in_a_row = 0 if what == "." else in_a_row + 1
        assert (p.session.controller.hold is None) == (in_a_row > FAILED_LOOKS), (what, in_a_row)
    assert in_a_row == FAILED_LOOKS + 1


def test_a_panel_over_a_square_is_named(start):
    p = start()
    target = p.moves[0].tiles[0]
    geo = p.window.capture_region()
    x, y, w, h = p.game.geometry.cell_rect(target.row, target.col)
    p.panel.move_glass_to(geo.x + x - 10, geo.y + y - 10)
    p.session._place_panel = lambda: None
    p.click(p.panel.cards[0])
    p.wait_for_hand()
    assert "TileLens covers" in p.panel.banner.text() and not p.hand.log and not p.hand.through


def test_the_shadow_of_the_panel_is_not_in_the_way(start):
    p = start()
    p.hand.covers = lambda at: 1 if p.hand.through else None
    p.click(p.panel.cards[0])
    p.wait_for_hand()
    assert p.laid() == wants(p.moves[0]) and not p.hand.through


def test_the_compact_view_places_the_play_that_is_clicked_not_the_ones_passed(start):
    p = start(panel_compact=True)
    p.panel._bar.next.click()
    p.pause()
    assert p.session.controller.hold.index == 1 and not p.hand.log
    at = p.panel._bar.word.mapTo(p.panel, p.panel._bar.word.rect().center())
    QTest.mouseClick(p.panel, Qt.MouseButton.LeftButton, pos=at)
    p.wait_for_hand()
    assert p.session.controller.hold.index == 1 and p.laid() == wants(p.moves[1])


LEFT, RIGHT, MIDDLE = (
    Qt.MouseButton.LeftButton,
    Qt.MouseButton.RightButton,
    Qt.MouseButton.MiddleButton,
)
NO_KEYS = Qt.KeyboardModifier.NoModifier


class Pointer:
    """The player's mouse over the panel. Its events go through the window as real ones do: to
    the widget under the pointer, or to the widget that the button went down on."""

    def __init__(self, p):
        self.p, self.panel, self.window = p, p.panel, p.panel.windowHandle()
        bar = self.panel._bar
        self.card, self.word = self.panel.cards[1], bar.word
        self.target = self.word if self.panel.is_compact() else self.card
        self.at = self.on(self.target)
        p.session._place_panel = lambda: None  # the panel stays where the pointer is

    def on(self, widget, at=None):
        return widget.mapTo(self.panel, widget.rect().center() if at is None else at)

    def press(self, at=None, button=LEFT):
        QTest.mousePress(self.window, button, NO_KEYS, self.at if at is None else at)

    def release(self, at=None, button=LEFT):
        QTest.mouseRelease(self.window, button, NO_KEYS, self.at if at is None else at)

    def click(self, at=None, button=LEFT):
        self.press(at, button)
        self.release(at, button)

    def beside_the_word(self, by):
        """A point in the row of the word, that far right of its last letter."""
        letters = QFontMetricsF(self.word.font()).horizontalAdvance(self.word.text())
        at = self.on(self.word, QPoint(math.ceil(letters) + by, self.word.height() // 2))
        assert at.x() < self.on(self.panel._bar.points, QPoint(0, 0)).x()
        return at

    def under_the_button(self, change):
        self.press()
        change()
        self.p.qapp.processEvents()
        self.release()

    def another_position(self):
        snap = self.p.session.snapshot
        result = replace(snap.result, moves=snap.result.moves[::-1])
        self.p.session.controller._publish(replace(snap, pid="another", result=result))

    def a_new_rack(self):
        p, before = self.p, self.p.session.snapshot.pid
        p.game.rack = list("STONEAR")
        p.window.redraw()
        p.until(lambda: p.session.snapshot.pid != before and p.session.snapshot.result)

    def out_of_view_and_back(self):
        self.panel.hide()
        self.p.qapp.processEvents()
        self.panel.show()

    def with_a_dialog(self):
        dialog = QDialog()
        dialog.setModal(True)
        dialog.show()
        self.p.qapp.processEvents()
        self.click()
        QTest.mouseClick(self.target, LEFT)
        dialog.close()

    def with_the_menu(self):
        self.panel.menu.show()
        self.p.qapp.processEvents()
        assert QApplication.activePopupWidget() is self.panel.menu
        QTest.mouseClick(self.target, LEFT)
        self.click()
        assert not self.panel.menu.isVisible()

    def after_a_lost_release(self, down, up=None):
        """The button goes down on the play, and a dialog takes the release. Some looks later
        the button goes down on another widget and comes up on the play."""
        self.press()
        dialog = QDialog()
        dialog.setModal(True)
        dialog.show()
        self.p.qapp.processEvents()
        self.release()
        dialog.close()
        self.p.pause(0.3)
        assert not self.p.session.placing and self.p.session.controller.hold is None
        if up is None:
            self.press(self.on(down))
            self.release()
        else:
            QTest.mousePress(down, LEFT)
            QTest.mouseRelease(up, LEFT)


def moved(m, by):
    m.panel.move(m.panel.pos() + by)
    m.p.qapp.processEvents()
    m.release(m.at - by)


def pages(m):
    m.panel.pager.next.click()
    m.panel.pager.prev.click()


NO_CLICK = {  # what the player does, and the play that is held after it
    "the right button": (lambda m: m.click(button=RIGHT), None),
    "the middle button": (lambda m: m.click(button=MIDDLE), None),
    "the right button while the left one is down": (
        lambda m: m.under_the_button(lambda: m.click(button=RIGHT)),
        None,
    ),
    "the left button while the right one is down": (
        lambda m: (m.press(button=RIGHT), m.click(), m.release(button=RIGHT)),
        None,
    ),
    "a release without a press": (lambda m: QTest.mouseRelease(m.target, LEFT), None),
    "another position under the button": (
        lambda m: m.under_the_button(m.another_position),
        None,
    ),
    "a new rack under the button": (lambda m: m.under_the_button(m.a_new_rack), None),
    "a panel that goes out of view under the button": (
        lambda m: m.under_the_button(m.out_of_view_and_back),
        None,
    ),
    "a click while a dialog is open": (Pointer.with_a_dialog, None),
    "a click while the menu is open": (Pointer.with_the_menu, None),
}
NO_CLICK_ON_A_CARD = {
    "a press on the title": (lambda m: (m.press(m.on(m.panel.title)), m.release()), None),
    "a press on another card": (lambda m: (m.press(m.on(m.panel.cards[0])), m.release()), None),
    "a release on another card": (
        lambda m: (m.press(), m.release(m.on(m.panel.cards[2]))),
        None,
    ),
    "a release on the title": (lambda m: (m.press(), m.release(m.on(m.panel.title))), None),
    "another page under the button": (
        lambda m: m.under_the_button(m.panel.pager.next.click),
        None,
    ),
    "another page and back under the button": (
        lambda m: m.under_the_button(lambda: pages(m)),
        None,
    ),
    "a panel that moves under the button": (lambda m: (m.press(), moved(m, QPoint(0, 120))), None),
    "the arrows above the cards": (pages, None),
    "the space key on a card": (lambda m: QTest.keyClick(m.card, Qt.Key.Key_Space), 1),
    "the return key on a card": (lambda m: QTest.keyClick(m.card, Qt.Key.Key_Return), 1),
    "the enter key on a card": (lambda m: QTest.keyClick(m.card, Qt.Key.Key_Enter), 1),
    "a click that no pointer made": (lambda m: m.card.click(), 1),
    "a press on an arrow after a lost release": (
        lambda m: m.after_a_lost_release(m.panel.pager.next, m.card),
        None,
    ),
    "a press on the pause button after a lost release": (
        lambda m: m.after_a_lost_release(m.panel.pause_btn, m.card),
        None,
    ),
}
NO_CLICK_ON_THE_BAR = {
    "the top edge of the bar": (
        lambda m: m.click(QPoint(m.at.x(), m.on(m.panel._bar, QPoint(0, 2)).y())),
        None,
    ),
    "the line below the word": (lambda m: m.click(m.on(m.panel._bar.where)), None),
    "the room close beside the word": (lambda m: m.click(m.beside_the_word(3)), None),
    "the room far beside the word": (lambda m: m.click(m.beside_the_word(30)), None),
    "a press beside the word": (
        lambda m: (m.press(m.beside_the_word(1)), m.release(m.beside_the_word(-1))),
        None,
    ),
    "a release beside the word": (
        lambda m: (m.press(m.beside_the_word(-1)), m.release(m.beside_the_word(1))),
        None,
    ),
    "the score": (lambda m: m.click(m.on(m.panel._bar.points)), None),
    "a press above the word": (
        lambda m: (m.press(m.on(m.word, QPoint(40, -1))), m.release(m.on(m.word, QPoint(40, 0)))),
        None,
    ),
    "a release above the word": (
        lambda m: (m.press(m.on(m.word, QPoint(40, 0))), m.release(m.on(m.word, QPoint(40, -1)))),
        None,
    ),
    "the next play under the button": (
        lambda m: m.under_the_button(lambda: m.p.session.select(1, hold=False)),
        None,
    ),
    "a press on the next arrow after a lost release": (
        lambda m: m.after_a_lost_release(m.panel._bar.next),
        None,
    ),
    "a press on the previous arrow after a lost release": (
        lambda m: m.after_a_lost_release(m.panel._bar.prev),
        None,
    ),
    "a press on the arrow that opens the panel after a lost release": (
        lambda m: m.after_a_lost_release(m.panel._bar.expand),
        None,
    ),
    "an arrow of the bar": (lambda m: m.panel._bar.next.click(), 1),
    "an arrow of the bar under the button": (
        lambda m: m.under_the_button(m.panel._bar.next.click),
        1,
    ),
}


@pytest.mark.parametrize(
    "compact, what",
    [
        *((False, what) for what in (*NO_CLICK, *NO_CLICK_ON_A_CARD)),
        *((True, what) for what in (*NO_CLICK, *NO_CLICK_ON_THE_BAR)),
    ],
)
def test_what_is_no_click_on_a_play_moves_no_tile(start, compact, what):
    p = start(panel_compact=compact)
    m = Pointer(p)
    before = p.hand.position()
    act, held = {**NO_CLICK, **NO_CLICK_ON_A_CARD, **NO_CLICK_ON_THE_BAR}[what]
    act(m)
    assert not p.session.placing
    p.pause(0.4)
    assert not p.session.placing and not p.hand.log and not p.hand.through and not p.laid()
    assert p.hand.position() == before
    hold = p.session.controller.hold
    assert (hold and hold.index) == held


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("clicks", [1, 2])
def test_a_click_on_a_play_moves_the_tiles_of_that_play(start, compact, clicks):
    p = start(panel_compact=compact)
    m = Pointer(p)
    move = p.moves[0 if compact else 1]
    if clicks == 2:
        QTest.mouseDClick(m.window, LEFT, NO_KEYS, m.at)
    else:
        m.click()
    assert p.session.placing
    p.wait_for_hand()
    assert p.laid() == wants(move)
    assert [kind for kind, _ in p.hand.log].count("press") == len(move.tiles)


def stopped_on_the_way(p, m):
    m.click()
    if p.session.placing:
        p.until(lambda: p.hand.down)
        p.session.stop_placing("You moved the mouse")
        p.wait_for_hand()


HELD_BY = {  # ways to a held play with tiles left in the rack, and the views that have them
    "a shortcut": (lambda p, m: p.session.select(1), (False, True)),
    "a key on the card": (lambda p, m: QTest.keyClick(m.card, Qt.Key.Key_Space), (False,)),
    "an arrow of the bar": (lambda p, m: p.panel._bar.next.click(), (True,)),
    "a click, stopped on the way if it places": (stopped_on_the_way, (False, True)),
}
NO_PLACING = {
    "placing on": {},
    "placing off": {"place_on_click": False},
    "no permission": {},
}


@pytest.mark.parametrize(
    "held_by, compact",
    [(by, compact) for by, (_, views) in HELD_BY.items() for compact in views],
)
@pytest.mark.parametrize("placing", NO_PLACING)
def test_a_click_on_the_held_play_lets_go_only_when_no_tile_is_left_to_move(
    start, held_by, compact, placing
):
    p = start(panel_compact=compact, **NO_PLACING[placing])
    m = Pointer(p)
    if compact and held_by != "an arrow of the bar":
        p.session.select(1, hold=False)
        p.qapp.processEvents()
    p.hand.trusted = placing != "no permission"
    HELD_BY[held_by][0](p, m)
    p.qapp.processEvents()
    hold = p.session.controller.hold
    assert hold is not None and hold.index == 1 and not p.session.placing
    move, sent = p.moves[1], len(p.hand.log)
    m.click(m.on(m.target))
    if placing != "placing on":
        assert p.session.controller.hold is None and not p.session.placing
        p.pause(0.4)
        assert p.hand.log[sent:] == [] and not p.laid()
        return
    assert p.session.placing and p.session.controller.hold.index == 1, "the click goes on"
    p.wait_for_hand()
    assert p.laid() == wants(move)
    assert [kind for kind, _ in p.hand.log[sent:]].count("press") >= 1
    sent = len(p.hand.log)
    m.click(m.on(m.target))
    assert p.session.controller.hold is None and not p.session.placing
    p.pause(0.4)
    assert p.hand.log[sent:] == [], "with every tile on the board the click only lets go"


def test_a_shortcut_shows_and_holds_and_a_click_then_places(start):
    p = start()
    window = MainWindow(p.session)
    window.shortcuts["select_2"].activated.emit()
    p.pause()
    assert p.session.controller.hold.index == 1 and not p.hand.log
    p.click(p.panel.cards[1])
    p.wait_for_hand()
    assert p.laid() == wants(p.moves[1])
    window.close()


def test_shortcuts_and_arrows_change_nothing_while_tiles_move(start):
    p = start()
    window = MainWindow(p.session)
    p.click(p.panel.cards[0])
    for moving in (lambda: p.session.placing, lambda: p.hand.down):
        p.until(moving)
        window.shortcuts["select_2"].activated.emit()
        p.session.next_card()
        assert p.session.controller.hold.index == p.session.selected == 0
    p.wait_for_hand()
    assert p.laid() == wants(p.moves[0]) and p.session.controller.hold.index == 0
    window.close()


def test_the_panel_takes_the_second_click_of_a_double_click(start):
    p = start()
    p.click(p.panel.cards[0])
    p.click(p.panel.cards[0])
    assert p.session.placing and not p.hand.through and p.session.controller.hold.index == 0
    p.pause(0.15)
    assert not p.hand.through and not p.hand.log
    p.wait_for_hand()
    assert p.laid() == wants(p.moves[0])


def test_a_click_on_another_card_before_the_hand_starts_chooses_that_one(start):
    p = start()
    p.click(p.panel.cards[0])
    p.click(p.panel.cards[1])
    assert p.session.controller.hold.index == 1
    p.wait_for_hand()
    assert p.laid() == wants(p.moves[1])


def count_moves(hand):
    moves, move = [], hand.move
    hand.move = lambda at: (moves.append(at), move(at))
    return moves


@pytest.mark.parametrize("after", [0.0, 0.12])
@pytest.mark.parametrize("what", PLAYER)
def test_what_the_player_does_right_after_the_click_stops_the_hand_before_it_moves(
    start, what, after
):
    p = start()
    moves = count_moves(p.hand)
    p.click(p.panel.cards[0])
    p.pause(after)
    player_does(p.hand, what)
    left_at = p.hand.at
    p.wait_for_hand()
    assert not moves and not p.hand.log and not p.laid()
    assert p.hand.at == left_at and not p.hand.watching and not p.hand.through
    assert p.panel.banner.text() == f"{PLAYER[what]}. Click the play again to go on."
    p.pause(0.3)  # sooner, it is the second half of a double click
    p.click(p.panel.cards[0])
    p.wait_for_hand()
    assert p.laid() == wants(p.moves[0])


@pytest.mark.parametrize(
    "change", ["another play there", "the rack", "the board", "another held play", "no hold"]
)
def test_the_hand_does_not_start_if_the_plays_changed_since_the_click(start, monkeypatch, change):
    p = start()
    ctrl, moves = p.session.controller, count_moves(p.hand)
    p.click(p.panel.cards[1])
    snap = ctrl.snapshot
    first, clicked, third, *rest = snap.result.moves
    if change == "another play there":
        snap = replace(snap, result=replace(snap.result, moves=[first, third, clicked, *rest]))
    elif change == "the rack":
        snap = replace(snap, rack=snap.rack + Counter("Q"))
    elif change == "the board":
        snap = replace(snap, board=snap.board.with_tiles([Tile(0, 0, "Q")]))
    elif change == "another held play":
        ctrl.hold.index = 2
    else:
        ctrl.release_hold()
    monkeypatch.setattr(type(ctrl), "snapshot", property(lambda self: snap))
    p.wait_for_hand()
    p.pause(0.2)
    assert not moves and not p.hand.log and not p.laid() and not p.hand.watching
    if change != "no hold":
        assert p.panel.banner.text() == "The plays changed after your click. Click the play again."


@pytest.mark.parametrize("after", [0.0, 0.1])
@pytest.mark.parametrize("what", ["placing is turned off", "the play is let go"])
def test_a_wait_that_ends_without_a_start_ends_the_watch_and_moves_nothing(start, what, after):
    p = start()
    moves = count_moves(p.hand)
    p.click(p.panel.cards[0])
    p.pause(after)
    if what == "placing is turned off":
        p.session.turn_placing_off()
    else:
        p.session.rescan()
    p.wait_for_hand()
    p.pause(0.3)
    assert not moves and not p.hand.log and not p.laid() and not p.hand.watching


def test_the_hand_watches_the_player_from_the_click_to_the_end(start):
    p = start()
    p.click(p.panel.cards[0])
    assert p.session.placing and p.hand.watching and not p.hand.log
    p.click(p.panel.cards[1])
    assert p.session.placing and p.hand.watching
    p.session.stop_placing("TileLens is closing", now=True)
    assert not p.session.placing and not p.hand.watching
    p.click(p.panel.cards[1])
    assert p.hand.watching
    p.wait_for_hand()
    assert p.laid() == wants(p.moves[1]) and not p.hand.watching


@pytest.mark.parametrize("first", ["the panel gets it", "it goes to the game"])
@pytest.mark.parametrize("laid", [0, 1])
def test_a_double_click_while_the_hand_works_stops_it_for_good(start, first, laid):
    p = start(rack="STONEAR")
    p.click(p.panel.cards[0])
    p.until(lambda: p.session._hand_works and len(p.laid()) == laid and not p.hand.down)
    if first == "the panel gets it":
        p.click(p.panel.cards[0])
    else:
        p.hand.player = PRESSED
        p.wait_for_hand()
    p.click(p.panel.cards[0])
    assert not p.session.placing and p.session.controller.hold.index == 0
    p.pause(0.3)
    assert not p.session.placing and len(p.laid()) == laid
    p.click(p.panel.cards[0])
    p.wait_for_hand()
    assert p.laid() == wants(p.moves[0])


def test_a_stop_after_a_click_on_a_rack_tile_asks_the_player_to_click_it_back(start):
    p = start(rack="STONEAR")
    p.click(p.panel.cards[0])
    p.session.placer.way = Placing(tiles="click")
    p.until(lambda: p.game.picked)
    sent, tile = len(p.hand.log), p.game.rack[p.game.taken]
    p.hand.player = "You pressed Escape"
    p.wait_for_hand()
    assert len(p.hand.log) == sent == 2 and p.game.picked and not p.hand.down
    assert p.panel.banner.text() == (
        f"You pressed Escape. The {tile} of your rack is still selected in the game. "
        "Click that tile once to put it back. Click the play again to go on."
    )


@pytest.mark.parametrize("card", [0, 1])
def test_the_next_click_after_a_tile_stayed_selected_moves_nothing(start, card):
    p = start(rack="STONEAR")
    p.session.profile = replace(p.session.profile, placing=Placing(tiles="click"))
    p.click(p.panel.cards[0])
    p.until(lambda: p.game.picked)
    tile, at = p.game.rack[p.game.taken], p.hand.log[-1][1]
    p.hand.player = "You pressed Escape"
    p.wait_for_hand()
    p.hand.player, sent = "", len(p.hand.log)
    p.click(p.panel.cards[card])
    p.pause()
    assert not p.session.placing and len(p.hand.log) == sent and p.game.picked
    assert p.session.controller.hold.index == card
    assert p.panel.banner.text() == MAYBE_SELECTED.format(tile) + "."
    p.hand.game.press(*at)  # the player clicks it back
    p.hand.game.release(*at)
    assert not p.game.picked
    p.click(p.panel.cards[card])
    assert p.session.placing
    p.wait_for_hand()
    assert p.laid() == wants(p.moves[card])


def stopped_with_a_selected_tile(p, laid=0):
    """The hand laid so many tiles and stopped after its click on the next rack tile."""
    p.session.profile = replace(p.session.profile, placing=Placing(tiles="click"))
    p.click(p.panel.cards[0])
    p.until(lambda: p.game.picked and len(p.laid()) == laid)
    tile = p.game.rack[p.game.taken]
    p.hand.player = "You pressed Escape"
    p.wait_for_hand()
    p.hand.player = ""
    assert p.game.picked
    return MAYBE_SELECTED.format(tile) + "."


@pytest.mark.parametrize(
    "cards, how, laid",
    [
        ((0, 0), "a double click", 0),
        ((1, 1), "a double click", 1),
        ((0, 0), 0.0, 1),
        ((0, 0), 0.2, 0),
        ((1, 0), 0.1, 0),
        ((0, 2), 0.2, 1),
    ],
)
def test_two_fast_clicks_after_a_tile_stayed_selected_move_nothing(start, cards, how, laid):
    """The second one cannot be the answer to a question that came with the first."""
    p = start(rack="STONEAR")
    question, (first, second) = stopped_with_a_selected_tile(p, laid), cards
    sent = len(p.hand.log)
    if how == "a double click":
        p.point_at(p.panel.cards[first])
        mouse = Pointer(p)
        QTest.mouseDClick(mouse.window, LEFT, NO_KEYS, mouse.on(p.panel.cards[first]))
    else:
        p.click(p.panel.cards[first])
        p.pause(how)
        p.click(p.panel.cards[second])
    assert p.panel.banner.text() == question and not p.session.placing
    p.pause(0.3)
    assert len(p.hand.log) == sent and p.session.controller.hold.index == second
    p.click(p.panel.cards[second])
    assert p.session.placing


@pytest.mark.parametrize(
    "how, laid",
    [("reload", 0), ("reload", 1), ("reload", 2), ("calibration", 1), ("rescan", 1), ("pause", 0)],
)
def test_only_a_new_position_ends_the_question_about_a_selected_tile(start, calibration, how, laid):
    """A session that starts again reads the tiles that the hand laid as a part of the board."""
    p = start(rack="STONEAR")
    question, session = stopped_with_a_selected_tile(p, laid), p.session
    sent = len(p.hand.log)
    {
        "reload": session.reload,
        "calibration": lambda: session.set_calibration(copy.deepcopy(calibration)),
        "rescan": session.rescan,
        "pause": lambda: (session.toggle_pause(), session.toggle_pause()),
    }[how]()
    p.pause(0.5)
    if how != "reload":  # the loop waits for a full rack then
        for _ in p.game.recall():
            p.window.redraw()
    p.until(lambda: session.snapshot.result is not None and session.snapshot.result.moves)
    p.click(p.panel.cards[0])
    p.pause(0.4)
    assert p.panel.banner.text() == question and len(p.hand.log) == sent


def test_a_new_position_ends_the_question_about_a_selected_tile(start):
    p = start(rack="STONEAR")
    move = p.moves[0]
    stopped_with_a_selected_tile(p, laid=1)
    p.game.taken, p.game.picked = None, False
    for square, tile in wants(move).items():  # the player lays the rest and submits the turn
        if square not in p.laid():
            p.game.rack[p.game.rack.index(tile[0])] = None
            p.laid()[square] = tile
    for _ in p.game.submit():
        p.window.redraw()
    p.until(lambda: p.session.snapshot.board == p.game.board and p.session.snapshot.result)
    p.click(p.panel.cards[0])
    assert p.session.placing


@pytest.mark.parametrize("times", [1, None], ids=["once", "each time"])
@pytest.mark.parametrize("kind", ["move", "press", "release", "type"])
def test_a_hand_that_the_system_refuses_ends_the_placing_with_a_reason(start, kind, times):
    """From the second tile on, an event of the hand raises an error."""
    p = start(rack="AEIRT?Q")
    index = next(i for i in (1, 2) if any(t.blank for t in p.moves[i].tiles))
    move, send, left = p.moves[index], getattr(p.hand, kind), [times]

    def refused(arg):
        if left[0] == 0:
            return send(arg)
        left[0] = left[0] and left[0] - 1
        raise OSError("the system takes no event")

    p.click(p.panel.cards[index])
    p.until(lambda: len(p.laid()) == 1)
    setattr(p.hand, kind, refused)
    if kind == "press":
        release = p.hand.release

        def release_after_refusal(at):
            if p.hand.down:
                release(at)
            else:
                p.hand.log.append(("release", at))

        p.hand.release = release_after_refusal
    p.wait_for_hand()
    assert not p.hand.watching and not p.hand.through
    no_letter = {
        at: ("", True) if blank else (ch, blank) for at, (ch, blank) in wants(move).items()
    }
    if kind == "type":
        assert p.panel.banner.text() == "Placing failed."
        assert p.laid() == no_letter and not p.hand.down
        return  # each tile lies, and the game asks the player for the letter
    assert p.laid().items() < no_letter.items()
    if (kind, times) == ("release", None):
        assert "button may still be down" in p.panel.banner.text()
        assert p.hand.down and p.hand.at == p.session.placer.pending_release
        setattr(p.hand, kind, send)
        p.until(lambda: not p.hand.down)
    else:
        assert p.panel.banner.text() == "Placing failed. Click the play again to go on."
    assert not p.hand.down and p.game.drag is None
    setattr(p.hand, kind, send)
    p.click(p.panel.cards[index])
    p.wait_for_hand()
    assert p.laid() == wants(move) and not p.hand.watching


def picker():
    (x, y), (right, down) = FakeGame.LETTERS_FIRST, FakeGame.LETTERS_STEP
    rows = enumerate(FakeGame.LETTER_ROWS)
    return {ch: (x + c * right, y + r * down) for r, row in rows for c, ch in enumerate(row)}


@pytest.mark.parametrize("lists", [True, False], ids=["a list in the game", "no list"])
def test_no_click_goes_to_a_list_of_letters_that_the_look_does_not_show(start, lists):
    p = start(rack="AEIRT?Q")
    p.game.lists_letters = lists
    index = next(i for i in (1, 2) if any(t.blank for t in p.moves[i].tiles))
    move = p.moves[index]
    letter = next(t.letter for t in move.tiles if t.blank)
    p.click(p.panel.cards[index])
    p.session.placer.way = Placing(blank="click", picker=picker())
    p.wait_for_hand()
    laid = {at: ("", True) if blank else (ch, False) for at, (ch, blank) in wants(move).items()}
    assert p.laid() == laid, "the blank has no letter"
    kinds = [kind for kind, _ in p.hand.log]
    assert kinds == ["press", "release"] * len(move.tiles), "one drag for each tile, no more"
    assert p.panel.banner.text() == f"Choose {letter} for the blank in the game."


def apart(p):
    """Two plays that the rack has tiles for and that share no square."""
    for i, one in enumerate(p.moves):
        for j, two in enumerate(p.moves):
            need = Counter(t.letter for t in (*one.tiles, *two.tiles))
            if not need - Counter(p.game.rack) and not wants(one).keys() & wants(two).keys():
                return i, j
    raise AssertionError("no two such plays")


def test_a_second_play_is_not_laid_beside_the_first(start):
    p = start(rack="STONEAR")
    p.until(lambda: len(p.moves) > 20)
    first, second = apart(p)
    p.session.choose(first)
    p.wait_for_hand()
    laid = wants(p.moves[first])
    assert p.laid() == laid
    p.session.choose(second)
    p.wait_for_hand()
    assert p.laid() == laid and "ake " in p.panel.banner.text()
    assert "back" in p.panel.banner.text()


def test_a_tile_that_the_player_laid_is_named(start):
    p = start(rack="STONEAR")
    play = next(i for i, m in enumerate(p.moves) if len(m.tiles) < 6)
    move, board = p.moves[play], p.game.board
    spare = next(ch for ch in "STONEAR" if ch not in {t.letter for t in move.tiles})
    own = {
        (t.row + down, t.col + right)
        for t in board.tiles()
        for down, right in ((0, 1), (1, 0), (0, -1), (-1, 0))
        if board.in_bounds(t.row + down, t.col + right)
        and not board.occupied(t.row + down, t.col + right)
    } - wants(move).keys()
    p.game.rack[p.game.rack.index(spare)] = None
    p.game.tentative[min(own)] = (spare, False)
    p.window.redraw()
    p.pause(0.5)
    p.session.choose(play)
    p.wait_for_hand()
    assert p.laid().keys() == {min(own)} and not p.hand.log
    assert "Take it back" in p.panel.banner.text()


def test_after_a_stop_in_the_air_the_next_click_places_the_whole_play(start):
    p = start(rack="STONEAR")
    p.until(lambda: len(p.moves) > 20)
    # the highest play: on the way to it the tile passes over other free squares
    play = min(range(len(p.moves)), key=lambda i: max(t.row for t in p.moves[i].tiles))
    rack, move = list(p.game.rack), p.moves[play]
    region, geo = p.window.capture_region(), p.game.geometry

    def over_a_free_square():
        x, y = p.hand.at[0] - region.x - geo.origin[0], p.hand.at[1] - region.y - geo.origin[1]
        square = (int(y // geo.pitch), int(x // geo.pitch))
        free = p.game.board.in_bounds(*square) and not p.game.board.occupied(*square)
        return p.hand.down and free and square not in wants(move)

    p.session.choose(play)
    p.until(over_a_free_square)
    p.hand.player = "You pressed Escape"
    p.wait_for_hand()
    assert p.game.rack == rack and not p.laid()
    p.session.choose(play)
    p.wait_for_hand()
    assert p.laid() == wants(move)


def test_a_look_at_another_play_does_not_make_the_next_click_do_nothing(start):
    p = start(rack="STONEAR", panel_compact=True)
    p.session.choose(0)
    p.until(lambda: len(p.laid()) == 1)
    p.hand.player = "You pressed Escape"
    p.wait_for_hand()
    p.panel._bar.next.click()
    p.pause()
    assert p.session.controller.hold.index == 1
    p.session.choose(0)
    assert p.session.placing
    p.wait_for_hand()
    assert p.laid() == wants(p.moves[0])


def test_a_click_while_reading_is_paused_moves_nothing(start):
    p = start(rack="STONEAR")
    p.session.controller.pause()
    p.session.choose(0)
    p.pause(0.4)
    assert not p.session.placing and not p.hand.log


def test_a_rack_that_was_shuffled_before_the_click_is_no_problem(start):
    p = start(rack="STONEAR")
    p.game.rack = list("RAENOTS")
    p.window.redraw()
    move = p.moves[0]
    p.session.choose(0)
    p.wait_for_hand()
    assert p.laid() == wants(move)


def test_the_settings_window_turns_placing_off(start):
    p = start()
    window = MainWindow(p.session)
    changed = []
    window.settings_changed.connect(changed.append)
    assert window.place_switch.isChecked()
    p.click(p.panel.cards[0])
    p.until(lambda: p.hand.down)
    window.place_switch.click()
    assert changed == ["place_on_click"] and not p.session.settings.place_on_click
    p.wait_for_hand()
    assert not p.hand.down and not p.laid()
    assert p.panel.banner.text() == "Placing is off."
    p.click(p.panel.cards[0])
    assert p.session.controller.hold is None
    window.close()


def test_the_note_about_a_stop_goes_when_placing_is_turned_off(start):
    p = start(rack="STONEAR")
    p.click(p.panel.cards[0])
    p.until(lambda: p.hand.down)
    p.hand.player = "You pressed Escape"
    p.wait_for_hand()
    assert "to go on" in p.panel.banner.text()
    window = MainWindow(p.session)
    window.place_switch.click()
    assert "You pressed" not in p.panel.banner.text()
    p.click(p.panel.cards[0])
    assert p.session.controller.hold is None
    window.close()


def test_the_readme_warns_in_the_step_that_places():
    readme = (Path(__file__).parents[1] / "README.md").read_text()
    step = " ".join(readme.split("7. **Place.**")[1].split("\n\n")[0].split())
    assert "Discord forbids" in step and "ban" in step
    assert "you press the game's play button" in step and "only in our test game" in step


PLACES = re.compile(  # a text that tells how a click, or TileLens, gets tiles on the board
    r"a-click-places-the-play\)"
    r"|\b(click|TileLens)\b[^.|]*\bmoves? [^.|]{0,20}\btiles\b"
    r"|\bplaces (the play|it|and holds)\b|\bto place it\b"
    r"|`placing\.|\[placing\b"
    r"|\b(presses the key of|clicks) the letter\b|\bclicks it in the game",
    re.IGNORECASE,
)
ITEM = re.compile(r"(-|\d+\.) ")


def warns(text):
    off = "Place the play that you click" in text or "setting turns it off" in text
    return "Discord forbids automation" in text and re.search(r"\bban\b", text) and off


def pieces(text):
    """What a reader takes in at once, with the first piece under the same heading: a
    paragraph, a row of a table, or a list item with all that is indented below it. A block of
    code goes with the text above it."""
    out, lines, first, gap, fenced = [], [], "", False, False

    def end():
        nonlocal first, lines
        if lines:
            piece = " ".join(" ".join(lines).split())
            first = piece if first is None else first
            out.append((piece, first))
        lines = []

    for line in text.splitlines():
        if fenced or line.startswith("```"):
            fenced ^= line.startswith("```")
        elif not line.strip():
            gap = True
            continue
        elif line.startswith("#"):
            end()
            first = None
            continue
        elif line.startswith("|") or ITEM.match(line) or (gap and not line.startswith(" ")):
            end()
        lines.append(line)
        gap = False
    end()
    return out


SETTING = "Place the play that you click"
CLICKS = re.compile(  # a text that tells of a click on a card or on a play
    r"\bclick(s|ed|ing)?\b[^.|]*\b(card|play)s?\b|\bcards?\b[^.|]*\bclick(s|ed|ing)?\b",
    re.IGNORECASE,
)


def tells(piece):
    """The piece tells how tiles get on the board, or of the click that puts them there."""
    return PLACES.search(piece) or CLICKS.search(piece.replace(SETTING, ""))


def unwarned(text):
    """The pieces that tell how tiles get on the board with no warning beside them. A warning
    at the start of a section is beside each piece of that section."""
    return [
        piece
        for piece, first in pieces(text)
        if tells(piece) and not warns(piece) and not warns(first)
    ]


LETS_GO = re.compile(  # a click on the held card that lets go of it
    r"\bclick(s|ed|ing)?\b[^.|]*\b(held (card|play)|(card|play) again)\b[^.|]*"
    r"\b(releases?|lets? (it )?go)\b",
    re.IGNORECASE,
)


def promises(text):
    """The sentences that say without a condition that a click on the held card lets go."""
    return [
        sentence
        for piece, _ in pieces(text)
        for sentence in re.split(r"(?<=[.:;]) ", piece)
        if LETS_GO.search(sentence) and not re.search(r"\b(if|when|unless)\b", sentence)
    ]


WARNING = (
    "Discord forbids automation of a normal account and can ban it for this. "
    "Turn off **Place the play that you click**."
)
HOW = "A click on a card moves its tiles from the rack to the board."
CODE = '```toml\n[placing]\nblank = "click"\n```'
TEXTS = {
    "in the paragraph": (f"{HOW}\n{WARNING}\n", 0),
    "in the next paragraph": (f"{HOW}\n\n{WARNING}\n", 1),
    "at the start of a text without a heading": (f"{WARNING}\n\nOther.\n\n{HOW}\n", 1),
    "at the start of the section": (f"## Placing\n\n{WARNING}\n\nOther.\n\n{HOW}\n", 0),
    "later in the section": (f"## Placing\n\nOther.\n\n{WARNING}\n\nOther.\n\n{HOW}\n", 1),
    "at the start of the section before": (f"## Placing\n\n{WARNING}\n\n## Next\n\n{HOW}\n", 1),
    "in the next item of the list": (f"- One.\n- {HOW}\n- {WARNING}\n", 1),
    "in the second paragraph of the item": (f"1. {HOW}\n   More.\n\n   {WARNING}\n2. Two.\n", 0),
    "below the list": (f"1. One.\n2. {HOW}\n\n{WARNING}\n", 1),
    "in the next row": (f"| `placing.tiles` | how |\n| other | {WARNING} |\n", 1),
    "in each row": (f"| `placing.tiles` | {WARNING} |\n| `placing.blank` | {WARNING} |\n", 0),
    "without the ban": (f"{HOW} Discord forbids automation of a normal account.\n", 1),
    "without the setting": (f"{HOW} Discord forbids automation and can ban it.\n", 1),
    "below a link": (f"See [the hand](overlay.md#a-click-places-the-play).\n\n{WARNING}\n", 1),
    "a profile alone": (f"{CODE}\n", 1),
    "above a profile": (f"## Blanks\n\n{WARNING}\n\n{CODE}\n", 0),
    "a key for a blank": ("TileLens presses the key of the letter.\n", 1),
    "no word about placing": ("A look that fails stops the hand. The loop goes on.\n", 0),
    "a click on a card that holds": ("Clicking a card selects it and holds it.\n", 1),
    "a click on the held card": ("Click the held card again to go on.\n", 1),
    "a click on a play": (f"1. Click a play.\n2. {WARNING}\n", 1),
    "cards that are chosen by clicking": ("The cards are chosen by clicking.\n", 1),
    "a card that was clicked, in a table": ("| Holding | A card was clicked | wait |\n", 1),
    "a click on a card with the warning": (f"Click a card to hold it. {WARNING}\n", 0),
    "the name of the setting alone": (f"To keep a click away, turn off **{SETTING}**.\n", 0),
    "a click on a button": ("Click **Not a tile**. The play stays.\n", 0),
    "a click and a search": ("The player waits for that search after the click.\n", 0),
}


@pytest.mark.parametrize("case", TEXTS)
def test_a_text_about_placing_needs_the_warning_beside_it(case):
    text, missing = TEXTS[case]
    assert len(unwarned(text)) == missing


def documents():
    root = Path(__file__).parents[1]
    return [root / "README.md", *sorted((root / "docs").glob("*.md"))]


def test_each_document_warns_beside_what_it_says_about_placing():
    texts = documents()
    told = {
        path.name: [piece for piece, _ in pieces(path.read_text()) if tells(piece)]
        for path in texts
    }
    for name in ("README.md", "overlay.md", "profile-format.md", "manual-verification.md"):
        assert len(told[name]) >= 2, name
    for name in ("usage.md", "live-loop.md"):
        assert len(told[name]) >= 2, name
    assert not {path.name: bare for path in texts if (bare := unwarned(path.read_text()))}


PROMISES = {
    "a click that lets go": ("Click the held card again to let go early.\n", 1),
    "a click among other ways": ("Clicking the held card again, Rescan or Pause releases it.\n", 1),
    "the card of a held play": ("The play stays held; click its card again to let it go.\n", 1),
    "in the second sentence": ("The hold stays. Click the card again, or Pause, to let go.\n", 1),
    "with the condition": ("A click on the held card lets go if no tile is left to move.\n", 0),
    "the condition in another sentence": (
        "Click the held card again to let go. That holds if placing is off.\n",
        1,
    ),
    "a click that goes on": ("Click the card again to go on with the tiles that are left.\n", 0),
    "a button that lets go": ("Press Resume tracking to let go early.\n", 0),
}


@pytest.mark.parametrize("case", PROMISES)
def test_a_text_must_not_promise_that_a_click_on_the_held_card_only_lets_go(case):
    text, wrong = PROMISES[case]
    assert len(promises(text)) == wrong


def test_no_document_promises_that_a_click_on_the_held_card_only_lets_go():
    """With placing on, that click moves the tiles that are left: see
    test_a_click_on_the_held_play_lets_go_only_when_no_tile_is_left_to_move."""
    assert not {path.name: said for path in documents() if (said := promises(path.read_text()))}


def test_the_setting_is_saved_and_repaired(tmp_path):
    path = tmp_path / "settings.json"
    Settings(place_on_click=False).save(path)
    assert Settings.load(path).place_on_click is False
    path.write_text('{"place_on_click": "maybe"}')
    assert Settings.load(path).place_on_click is True


@pytest.mark.parametrize("end", ["timer", "reload", "stop", "quit stuck"])
def test_failed_releases_block_placement_until_recovery(start, end):
    p = start(rack="STONEAR")
    s, hand = p.session, p.hand
    p.click(p.panel.cards[0])
    p.until(lambda: hand.down)
    rack = hand.at
    release, attempts = hand.release, []

    def refuse(at):
        attempts.append(at)
        raise RuntimeError("button stuck")

    hand.release = refuse
    s.stop_placing("Stopped", now=True)
    assert hand.down and hand.at == rack
    assert "button may" in p.panel.banner.text()
    s.choose(1)
    assert hand.down and hand.at == rack
    p.until(lambda: len(attempts) >= 4)
    assert set(attempts) == {rack}
    if end == "quit stuck":
        before = len(attempts)
        s.stop()
        assert len(attempts) > before and not s._release_timer.isActive()
        assert hand.down and hand.at == rack
        hand.release = release
        s.stop()
        assert not hand.down
        return
    hand.release = release
    if end == "timer":
        p.until(lambda: not hand.down)
    else:
        getattr(s, end)()
    assert not hand.down and not hand.watching and not s.placing
    assert hand.at == (5, 5)


@pytest.mark.parametrize(
    "where", ["watch", "_strays", "_keep_rack", "let_through", "start", "wake", "read_next"]
)
def test_startup_fault_restores_the_panel(start, monkeypatch, where):
    p = start(rack="STONEAR")
    s = p.session

    def broken(*args):
        raise RuntimeError("startup fault")

    if where == "watch":
        watch = p.hand.watch

        def partial():
            watch()
            broken()

        monkeypatch.setattr(p.hand, "watch", partial)
    p.click(p.panel.cards[0])
    if where != "watch":
        s._hand_timer.stop()
        if where == "let_through":
            through = p.hand.let_through

            def change(win, on):
                through(win, on)
                if on:
                    broken()

            monkeypatch.setattr(p.hand, where, change)
        elif where == "read_next":
            monkeypatch.setattr(s.controller, where, broken)
        else:
            monkeypatch.setattr(s.placer if where == "start" else s, where, broken)
        s._move_hand()
        if where == "read_next":
            s._move_hand()
    assert not s.placing and not s._hand_timer.isActive()
    assert not p.hand.watching and not p.hand.through and not p.hand.log
    assert "Placing failed" in p.panel.banner.text()
