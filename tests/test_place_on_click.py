"""A click on a card, from the pointer over the panel to the tiles on the fake game's board."""

import copy
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

from fakehand import FakeHand  # noqa: E402
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QEnterEvent, QKeyEvent, QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from test_placing import PLAYER, player_does  # noqa: E402

from tilelens.capture.source import CallableSource  # noqa: E402
from tilelens.placing.hand import Hand  # noqa: E402
from tilelens.platforms.base import Region  # noqa: E402
from tilelens.rules.board import Tile  # noqa: E402
from tilelens.rules.profile import Placing  # noqa: E402
from tilelens.state.controller import Status  # noqa: E402
from tilelens.synth.game import FakeGame, calibration_samples  # noqa: E402
from tilelens.ui.fakegame import FakeGameWindow  # noqa: E402
from tilelens.ui.main_window import MainWindow  # noqa: E402
from tilelens.ui.session import LiveSession  # noqa: E402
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
    p.wait_for_hand()
    assert p.laid() == wants(move)
    assert not p.panel.view.notice.text.startswith("The ")
    assert ctrl.hold.index == index and overlay.move_shown is move
    assert ctrl.events[-1][1].startswith(("placing ended: every tile", "hold: tiles"))
    before = p.game.board
    p.pause(0.5)
    assert p.game.board is before, "the turn is the player's to submit"

    for _ in p.game.submit():
        p.window.redraw()
    p.until(lambda: ctrl.hold is None)
    p.until(lambda: session.snapshot.board == p.game.board and session.snapshot.result)
    assert session.snapshot.held is None and overlay.move_shown is p.moves[0]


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
    p.wait_for_hand()
    assert not p.hand.watching and not p.hand.through
    no_letter = {
        at: ("", True) if blank else (ch, blank) for at, (ch, blank) in wants(move).items()
    }
    if kind == "type":
        assert p.panel.banner.text() == "Placing failed."
        assert p.laid() == no_letter and not p.hand.down
        return  # each tile lies, and the game asks the player for the letter
    assert p.panel.banner.text() == "Placing failed. Click the play again to go on."
    assert p.laid().items() < no_letter.items()
    if (kind, times) == ("release", None):
        return  # the button cannot come up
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


def test_the_setting_is_saved_and_repaired(tmp_path):
    path = tmp_path / "settings.json"
    Settings(place_on_click=False).save(path)
    assert Settings.load(path).place_on_click is False
    path.write_text('{"place_on_click": "maybe"}')
    assert Settings.load(path).place_on_click is True
