"""A click on a play in a game that moves like Letter League, read from its pictures alone.

The app runs as a whole, on a clock of its own: each look at the game costs READ seconds, and the
hand rests in that time, because both share one thread."""

import copy
import time
from functools import lru_cache

import cv2
import numpy as np
import pytest

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

from fakehand import FakeHand  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from test_place_on_click import OnWindow, apart, wants  # noqa: E402

from tilelens.capture.source import CallableSource  # noqa: E402
from tilelens.platforms.base import Region  # noqa: E402
from tilelens.rules.board import Board  # noqa: E402
from tilelens.rules.legality import ACROSS, DOWN  # noqa: E402
from tilelens.state.controller import Status  # noqa: E402
from tilelens.synth.game import FakeGame, calibration_samples  # noqa: E402
from tilelens.synth.views import with_appearance  # noqa: E402
from tilelens.ui.fakegame import FakeGameWindow  # noqa: E402
from tilelens.ui.session import PLACING_LOOK, LiveSession  # noqa: E402
from tilelens.ui.settings import Settings  # noqa: E402
from tilelens.vision.autoread import ViewReader, calibrate_auto  # noqa: E402
from tilelens.vision.recognizer import COMMITTED, UNSEEN, CellRead, calibrate  # noqa: E402

READ = 0.04


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@lru_cache
def by_hand(theme, cell):
    samples, hint = calibration_samples(range(71, 79), theme=theme, cell=cell)
    return calibrate(samples, FakeGame(seed=71).profile, board_hint=hint)


class Round:
    def __init__(
        self, tmp_path, theme="apricot", cell=44, seed=5, rack="AEIRT?S", first=False, start=1e3
    ):
        """In the first turn (first) the board is empty, and the reader is calibrated by hand."""
        self.now = start
        self.window = FakeGameWindow(seed=seed, theme=theme, cell=cell, script=False, lively=True)
        self.game = self.window.game
        self.game.clock = lambda: self.now
        self.game._moved_at = self.now
        self.game.rack = list(rack)
        if first:
            self.game.board = Board(self.game.board.width, self.game.board.height)
            self.window.redraw()
        self.window.show()
        self.hand = FakeHand(OnWindow(self.window))
        self.hand.hovers = True
        self.session = LiveSession(
            Settings(calibration=str(tmp_path / "cal.json")),
            source=CallableSource(self.window.current_frame),
            region_provider=self.window.capture_region,
            use_process=False,
            hand=self.hand,
        )
        if first:
            self.session.set_calibration(copy.deepcopy(by_hand(theme, cell)))
        else:
            self.session.profile = with_appearance(self.session.profile, theme)
            frame = self.window.current_frame()
            self.session.set_calibration(calibrate_auto(frame, self.session.profile, rack))
        assert isinstance(self.session.recognizer, ViewReader) is not first
        self.session.controller.clock = lambda: self.now
        self.session._place_panel = lambda: None
        self.session.panel.move_glass_to(5000, 0)  # on this small screen it lies over the board
        self.look_at = self.now
        self.each_step = lambda: None
        self.ready()

    def close(self):
        self.session.stop()
        self.window.close()

    @property
    def ctrl(self):
        return self.session.controller

    @property
    def moves(self):
        return self.session.snapshot.result.moves

    @property
    def note(self):
        notice = self.session.panel.view.notice
        return notice.text if notice else ""

    def run(self, until, limit=60.0):
        timer, end = self.session._hand_timer, self.now + limit
        hand_at = self.now + timer.interval() / 1000
        while not until():
            assert self.now < end, (self.session.snapshot.status, self.note, self.ctrl.events[-5:])
            if timer.isActive() and hand_at <= self.look_at:
                self.now = max(self.now, hand_at)
                timer.stop()
                self.session._move_hand()
                hand_at = self.now + timer.interval() / 1000
                self.each_step()
            else:
                self.now = max(self.now, self.look_at)
                self.session._tick()
                self.now += READ
                every = self.ctrl.interval()
                if self.session.placing:
                    every = min(every, PLACING_LOOK)
                self.look_at = self.now + max(every - READ, READ / 2)

    def wait(self, seconds):
        end = self.now + seconds
        self.run(lambda: self.now >= end)

    def ready(self):
        self.run(lambda: self.session.snapshot.status == Status.READY and self.moves)

    def place(self, index):
        """Returns the seconds from the click to the end."""
        start = self.now
        self.session.choose(index)
        self.look_at = self.now
        self.run(lambda: not self.session.placing)
        return self.now - start

    def in_view(self, move):
        """A blank that the speech bubble can cover gets its letter from the player."""
        cells, rows = self.ctrl.last_reading.cells, self.game.board.height
        return all(
            cells[t.row][t.col].state != UNSEEN
            and not (t.blank and t.row >= rows - 2 and t.col < 5)
            for t in move.tiles
        )

    def some(self, *wishes):
        """For each wish, the best play in view that has it."""
        plays = [move for move in self.moves if self.in_view(move)]
        found = [next((move for move in plays if wish(move)), None) for wish in wishes]
        return list({id(move): move for move in found if move is not None}.values())


@pytest.fixture
def begin(qapp, tmp_path):
    made = []

    def make(**kw):
        made.append(Round(tmp_path, **kw))
        return made[-1]

    yield make
    for each in made:
        each.close()


# for each board a rack with a play of all seven tiles; board 8 has one on a triple word instead
RACKS = {2: "TORNADO", 5: "WHISTLE", 7: "RAINBOW", 8: "AEINRST", 9: "MACHINE", 11: "OCTOPUS"}


def across(move):
    return move.direction == ACROSS and len(move.tiles) > 2


def down(move):
    return move.direction == DOWN and len(move.tiles) > 2


def blank(move):
    return any(t.blank for t in move.tiles)


def whole_rack(move):
    return len(move.tiles) == 7


def premium(profile, name):
    def has(move):
        kinds = [profile.premium_at(t.row, t.col) for t in move.tiles]
        return any((p.name if p else None) == name for p in kinds)

    return has


def check(p, move):
    """Place this play and see that its tiles lie there and nothing else happened."""
    p.run(lambda: any(wants(m) == wants(move) for m in p.moves))
    index = next(i for i, m in enumerate(p.moves) if wants(m) == wants(move))
    presses = len(p.hand.log)
    took = p.place(index)
    assert p.game.tentative == wants(move), (move.word, p.note, p.ctrl.events[-3:])
    assert not p.game.pressed and p.game.naming is None
    assert not p.hand.through and not p.hand.watching
    log = p.hand.log[presses:]
    drags = [kind for kind, _ in log if kind == "press"]
    keys = [letter for kind, letter in log if kind == "type"]
    assert len(drags) == len(move.tiles), log
    assert sorted(keys) == sorted(t.letter for t in move.tiles if t.blank)
    assert p.ctrl.hold is not None and p.ctrl.hold.index == index
    return took


class Desk:
    """The game in a window that the player can move on a larger display."""

    def __init__(self, p):
        self.p, self.game, self.at = p, p.window.game, (20, 20)
        high, wide = p.window.current_frame().shape[:2]
        self.region = Region(0, 0, wide + 200, high + 260)
        p.hand.game = self
        p.ctrl.source = p.session._custom_source = CallableSource(self.picture)
        p.session.region_provider = lambda: self.region
        p.ctrl.rescan()
        p.wait(1)
        p.ready()

    def picture(self):
        out = np.full((self.region.height, self.region.width, 3), 40, np.uint8)
        img, (x, y) = self.game.frame(), self.at
        out[y : y + img.shape[0], x : x + img.shape[1]] = img
        return out

    def press(self, x, y):
        self.game.press(x - self.at[0], y - self.at[1])

    def carry(self, x, y):
        self.game.carry(x - self.at[0], y - self.at[1])

    def release(self, x, y):
        self.game.release(x - self.at[0], y - self.at[1])

    def name_blank(self, letter):
        self.game.name_blank(letter)


THEMES = pytest.mark.parametrize("theme", ["apricot", "meadow"])


@pytest.mark.parametrize(
    ("theme", "cell", "seed"), [("apricot", 44, 5), ("meadow", 44, 5), ("meadow", 36, 9)]
)
def test_a_play_of_the_whole_rack_is_held_from_the_click_to_the_next_turn(begin, theme, cell, seed):
    p = begin(theme=theme, cell=cell, seed=seed, rack=RACKS[seed])
    board = p.game.board
    (move,) = p.some(whole_rack)
    check(p, move)
    assert p.game.rack == [None] * 7
    p.wait(3)
    assert p.ctrl.hold is not None and p.game.board is board, "the turn is the player's to submit"
    for _ in p.game.submit():
        pass
    p.run(lambda: p.ctrl.hold is None)


@THEMES
def test_a_play_with_a_blank_is_placed_and_the_tiles_beside_a_gap_stay_known(begin, theme):
    p = begin(theme=theme, cell=36, seed=11)
    check(p, p.some(blank)[0])


@THEMES
def test_a_tile_of_the_play_that_the_player_laid_stays_there(begin, theme):
    p = begin(theme=theme, rack="STONEAR")
    move = next(m for m in p.moves if across(m) and p.in_view(m))
    own = move.tiles[0]
    p.game.rack[p.game.rack.index(own.letter)] = None
    p.game.tentative[(own.row, own.col)] = (own.letter, False)
    p.wait(0.3)
    p.place(p.moves.index(move))
    assert p.game.tentative == wants(move), p.note
    assert len([kind for kind, _ in p.hand.log if kind == "press"]) == len(move.tiles) - 1


@THEMES
def test_the_hold_ends_after_the_turn_when_the_game_moved(begin, theme):
    p = begin(theme=theme, rack="STONEAR")
    desk = Desk(p)
    check(p, p.some(across)[0])
    desk.at = (20, 140)
    p.wait(2)
    assert p.ctrl.hold is not None
    for _ in p.game.submit():
        pass
    p.run(lambda: p.ctrl.hold is None, limit=5)
    p.ready()
    assert len(p.ctrl.last_reading.rack) == 7


@THEMES
def test_after_the_game_moved_the_next_click_goes_on(begin, theme):
    p = begin(theme=theme, rack="STONEAR")
    desk = Desk(p)
    (move,) = p.some(across)
    p.session.choose(p.moves.index(move))
    p.look_at = p.now
    p.run(lambda: len(p.game.tentative) == 1 and not p.hand.down)
    desk.at = (20, 140)
    p.run(lambda: not p.session.placing)
    assert p.note == "The board moved. Click the play again to go on."
    p.place(p.moves.index(move))
    assert p.game.tentative == wants(move), p.note


def test_a_tile_in_the_air_goes_back_to_the_rack_of_a_game_that_moved(begin):
    p = begin(rack="STONEAR")
    desk = Desk(p)
    p.session.choose(p.moves.index(p.some(across)[0]))
    p.look_at = p.now
    p.run(lambda: p.hand.down)
    p.wait(0.1)
    desk.at = (20, 150)  # the board lies where the rack was
    p.run(lambda: not p.session.placing)
    assert p.note.startswith("The board moved")
    assert p.game.rack == list("STONEAR") and not p.game.tentative


def misread(p, square, letters, score):
    """The reader takes what this square shows for the first of these letters."""
    read = p.session.recognizer.read

    def wrong(img):
        reading = read(img)
        if reading.visible:
            cell = CellRead(letters[0], state=COMMITTED, letter_score=score, candidates=(*letters,))
            reading.cells[square[0]][square[1]] = cell
        return reading

    p.session.recognizer.read = wrong
    p.ctrl.rescan()
    p.wait(3)
    p.ready()


def test_a_label_that_was_read_as_a_tile_does_not_stop_the_hand(begin):
    p = begin(theme="meadow", cell=60, seed=2, rack=RACKS[2])
    (move,) = p.some(across)
    square = next(
        (t.row + down, t.col)
        for t in move.tiles
        for down in (-1, 1)
        if p.ctrl.last_reading.cells[t.row + down][t.col] == CellRead()
    )
    misread(p, square, "I", 0.95)
    assert p.session.snapshot.board.get(*square) is None
    check(p, move)


def test_a_letter_that_the_word_list_corrected_does_not_stop_the_hand(begin):
    p = begin(rack="STONEAR")
    tile = next(t for t in p.game.board.tiles() if not t.blank)
    square = tile.row, tile.col
    misread(p, square, "Q" + tile.letter, 0.85)
    assert p.session.snapshot.board.get(*square)[0] == tile.letter
    check(p, p.some(across)[0])


@pytest.mark.parametrize("known", [True, False])
def test_a_change_of_a_square_that_was_read_wrongly_stops_the_hand(begin, known):
    p = begin(rack="STONEAR")
    tile = next(t for t in p.game.board.tiles() if not t.blank)
    square = (tile.row, tile.col) if known else (0, 0)
    misread(p, square, "Q" + tile.letter, 0.85 if known else 0.95)
    (move,) = p.some(across)
    p.session.choose(p.moves.index(move))
    p.look_at = p.now
    p.run(lambda: len(p.game.tentative) == 1)
    misread_now = p.session.recognizer.read

    def changed(img):
        reading = misread_now(img)
        reading.cells[square[0]][square[1]] = CellRead("X", state=COMMITTED, letter_score=0.99)
        return reading

    p.session.recognizer.read = changed
    p.run(lambda: not p.session.placing)
    why = "The board has changed" if known else "The tile on A1 is not part of this play"
    assert p.note.startswith(why)


def test_a_play_is_placed_in_real_time(begin, qapp):
    p = begin(rack="STONEAR")
    late = p.now - time.monotonic()
    p.game.clock = p.ctrl.clock = lambda: time.monotonic() + late
    (move,) = p.some(down)
    end = time.monotonic() + 20
    p.session.choose(p.moves.index(move))
    p.session.wake()
    while p.session.placing:
        assert time.monotonic() < end, p.note
        qapp.processEvents()
        time.sleep(0.001)
    assert p.game.tentative == wants(move) and not p.game.pressed, p.note


def test_a_second_play_is_not_laid_beside_the_first(begin):
    p = begin(rack="STONEAR")
    p.run(lambda: len(p.moves) > 20)
    first, second = (p.moves[i] for i in apart(p))
    check(p, first)
    presses = len(p.hand.log)
    p.place(p.moves.index(second))
    assert p.game.tentative == wants(first) and len(p.hand.log) == presses
    assert "back" in p.note


@THEMES
@pytest.mark.parametrize("ago", [0.3, 8])
def test_a_tile_that_the_player_laid_is_named(begin, theme, ago):
    p = begin(theme=theme, rack="STONEAR")
    square = next(
        (r, c)
        for r, c in ((5, 9), (4, 9), (3, 9), (5, 10), (4, 10))
        if not p.game.board.occupied(r, c)
    )
    p.game.rack[p.game.rack.index("O")] = None
    p.game.tentative[square] = ("O", False)
    p.wait(ago)
    p.run(lambda: p.session.snapshot.status == Status.READY and p.moves)
    index = next(
        i
        for i, m in enumerate(p.moves)
        if square not in wants(m) and "O" not in {t.letter for t in m.tiles} and p.in_view(m)
    )
    p.place(index)
    assert p.game.tentative == {square: ("O", False)} and not p.hand.log
    assert "back" in p.note


@pytest.mark.slow
@pytest.mark.parametrize(
    ("theme", "cell"), [("apricot", 36), ("apricot", 60), ("meadow", 36), ("meadow", 44)]
)
def test_each_kind_of_play_ends_with_exactly_its_tiles_on_the_board(begin, theme, cell):
    kinds = ("triple_word", "double_word", "triple_letter", "double_letter", None)
    if theme == "meadow":
        kinds = kinds[1:]  # the reader does not see the upper corners of this board
    met, plays = set(), 0
    for seed, letters in RACKS.items():
        for rack in ("AEIRT?S", letters):
            wishes = {"across": across, "down": down, "blank": blank, "all seven": whole_rack}
            first = begin(theme=theme, cell=cell, seed=seed, rack=rack)
            wishes |= {kind: premium(first.game.profile, kind) for kind in kinds}
            for move in first.some(*wishes.values()):
                took = check(begin(theme=theme, cell=cell, seed=seed, rack=rack), move)
                assert took < 2 + len(move.tiles), move.word
                met |= {name for name, wish in wishes.items() if wish(move)}
                plays += 1
    assert plays > 30 and met == wishes.keys()


def test_a_look_that_fails_right_after_the_click_does_not_stop_the_play(begin, monkeypatch):
    p = begin(rack="STONEAR")
    p.run(lambda: not p.session.snapshot.result.more)
    play = p.moves[0]
    p.session.choose(0)

    def fail(picture):
        raise IndexError("one bad look")

    with monkeypatch.context() as broken:
        broken.setattr(p.session.recognizer, "read", fail)
        p.ctrl.read_next()
        with pytest.raises(IndexError):
            p.session._tick()
    p.run(lambda: not p.session.placing)
    assert p.game.tentative == wants(play)


@pytest.mark.parametrize("theme", ["meadow", "apricot"])
def test_a_click_lays_the_whole_first_word(begin, theme):
    """The first tile covers the start square, which no picture showed empty before the turn."""
    p = begin(theme=theme, rack="WHISTLE", first=True)
    p.run(lambda: not p.session.snapshot.result.more)
    plays = p.some(across, down, whole_rack)
    assert len(plays) > 1
    for play in plays:
        check(begin(theme=theme, rack="WHISTLE", first=True), play)


@pytest.mark.parametrize("covers", [lambda laid: laid > 0, lambda laid: not laid])
def test_a_cover_that_comes_or_goes_on_an_unused_rack_tile_does_not_stop_the_hand(begin, covers):
    p = begin(rack="STONEAR")
    x, y, w, h = p.game.geometry.rack_slots[6]

    def picture():
        img = p.window.current_frame()
        if covers(len(p.game.tentative)):
            img[y - 6 : y + round(0.12 * h), x - 3 : x + w + 3] = 60
        return img

    p.ctrl.source = p.session._custom_source = CallableSource(picture)
    p.ctrl.rescan()
    p.wait(1)
    p.ready()
    unused = p.game.rack[6]
    p.place(next(i for i, m in enumerate(p.moves) if p.in_view(m) and len(m.tiles) > 2
                 and unused not in {t.letter for t in m.tiles}))  # fmt: skip
    assert len(p.game.tentative) > 2 and p.game.tentative == wants(p.session.placer.play)


@pytest.mark.parametrize("theme, turned", [("apricot", True), ("meadow", False)])
def test_a_covered_tile_of_the_play_does_not_lie_where_a_tile_shows(begin, theme, turned):
    """While the last tile is in the rack, something hides its upper edge, and its square shows a
    picture of it, or a tile with no letter that can be read. The word is not on the board then."""
    p = begin(theme=theme, rack="STONEAR")
    play = next(m for m in p.some(across, down) if len({t.letter for t in m.tiles}) > 2)
    slots = {(t.row, t.col): p.game.rack.index(t.letter) for t in play.tiles}

    def picture():
        img = p.window.current_frame()
        if len(p.game.tentative) == len(play.tiles) - 1 and not p.hand.down:
            square = next(sq for sq in slots if sq not in p.game.tentative)
            x, y, w, h = p.game.geometry.rack_slots[slots[square]]
            cx, cy, cw, ch = (round(v) for v in p.game.geometry.cell_rect(*square))
            tile = img[y : y + h, x : x + w][:: -1 if turned else 1, :: -1 if turned else 1]
            img[cy + 1 : cy + ch - 1, cx + 1 : cx + cw - 1] = cv2.resize(tile, (cw - 2, ch - 2))
            img[y - 6 : y + round(0.12 * h), x - 3 : x + w + 3] = 60
        return img

    p.ctrl.source = p.session._custom_source = CallableSource(picture)
    said = []
    p.session.toast = lambda text, *a, **k: said.append(text)
    p.place(next(i for i, m in enumerate(p.moves) if wants(m) == wants(play)))
    assert len(p.game.tentative) == len(play.tiles) - 1 and not said
    assert p.note
