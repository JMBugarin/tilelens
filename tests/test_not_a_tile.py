"""The answer "Not a tile": the square counts as empty, or the rack place as no tile, and the same
picture is not asked about again until the player rescans."""

from collections import Counter

import cv2
import gameui
import numpy as np
import pytest
from test_game_interface import NoSearch, new_reader, rack_of

from tilelens.capture.source import CallableSource
from tilelens.rules.profile import demo_profile
from tilelens.state.controller import NO_TILE, LiveController, Status
from tilelens.synth.render import render
from tilelens.synth.scenes import random_scene
from tilelens.vision.autoread import ViewReader
from tilelens.vision.evaluate import calibrate_on
from tilelens.vision.recognizer import Calibration, Recognizer

ODD = (22, 32)  # an empty square beside the last letter of a word
PITCH = 51.1454
BOARD_AT = (-361.85, -383.59 - gameui.TOP)  # the first square on the picture of the board


class Game:
    """The live loop over a picture that a test can change."""

    def __init__(self, reader):
        self.now, self.asked = 0.0, []
        self.loop = LiveController(
            CallableSource(lambda: self.frame),
            reader,
            NoSearch(),
            reader.profile,
            "words",
            clock=lambda: self.now,
            on_update=lambda snap: self.asked.extend(snap.unsure),
        )

    def show(self, frame, looks=12):
        """What the panel asks about after a while."""
        self.frame, self.asked = frame, []
        for _ in range(looks):
            self.now += 0.1
            self.loop.tick()
        return [question[:2] for question in self.loop.snapshot.unsure]

    def answer(self, kind, where, letter=NO_TILE):
        before = self.loop.searches_started
        assert self.loop.confirm_tile(kind, where, letter)
        asks = self.show(self.frame)
        assert kind == "rack" or self.loop.searches_started > before
        return asks

    def at(self, square):
        """What the search takes for this square."""
        board = self.loop.snapshot.board
        return "wall" if board.is_unknown(*square) else board.get(*square)


def symbol(img, x, y, side, text="&", color=(40, 40, 40)):
    """Something with the look of a tile: a sign and a small number on the plain color."""
    size = side / 51
    where = round(x + 0.24 * side), round(y + 0.78 * side)
    cv2.putText(img, text, where, cv2.FONT_HERSHEY_DUPLEX, size, color, 2, cv2.LINE_AA)
    where = round(x + 0.74 * side), round(y + 0.3 * side)
    cv2.putText(img, "3", where, cv2.FONT_HERSHEY_DUPLEX, 0.36 * size, color, 1, cv2.LINE_AA)
    return img


def on_board(square, img=None, **kw):
    """The real board with the symbol drawn on a square: it moves with the board."""
    img = gameui.board() if img is None else img
    x, y = (BOARD_AT[i] + square[1 - i] * PITCH for i in (0, 1))
    return symbol(img, x, y, PITCH, **kw)


def over_board(square, **view):
    """The symbol at one place on the screen, whatever the board does under it."""
    img = gameui.screen(bag_at=None, **view)
    x, y = (BOARD_AT[i] + square[1 - i] * PITCH for i in (0, 1))
    return symbol(img, x, y + gameui.TOP, PITCH)


def without(square, img):
    """The board without one of its tiles. It repeats after 12 squares, and that one is empty."""
    x, y = (round(BOARD_AT[i] + square[1 - i] * PITCH) for i in (0, 1))
    side, away = round(PITCH), round(12 * PITCH)
    img[y - 1 : y + side + 2, x : x + side] = img[y - 1 : y + side + 2, x + away : x + side + away]
    return img


def test_the_square_is_empty_after_the_answer():
    game = Game(new_reader())
    frame = gameui.screen(bag_at=None, world=on_board(ODD))
    assert game.show(frame) == [("cell", ODD)]
    assert game.at(ODD) == "wall"
    assert game.answer("cell", ODD) == []
    assert game.at(ODD) is None and game.asked == []


@pytest.mark.parametrize("view", [(1.0, 60, 90), (1.4, -300, -200), (0.8, 60, 250)])
def test_the_answer_holds_when_the_view_changes(view):
    game = Game(new_reader())
    game.show(gameui.screen(bag_at=None, world=on_board(ODD)))
    game.answer("cell", ODD)
    game.show(gameui.screen(*view, bag_at=None, world=on_board(ODD)))
    assert game.asked == [] and game.loop.last_reading.visible
    assert game.at(ODD) is None


@pytest.mark.parametrize("moved", [(-51, 0), (-102, 0), (-60, 8), (0, 8)])
def test_the_answer_holds_when_the_board_moves_under_it(moved):
    other = over_board(ODD, right=moved[0], down=gameui.TOP + moved[1])
    assert Game(new_reader()).show(other)  # without an answer it is asked about there too
    game = Game(new_reader())
    assert game.show(over_board(ODD)) == [("cell", ODD)]
    game.answer("cell", ODD)
    game.show(other)
    assert game.asked == []
    letters = [c.letter for row in game.loop.last_reading.cells for c in row if c.letter]
    assert Counter(letters) == Counter("FACIADENIEDUNROUGH")


def test_the_answer_holds_in_the_next_game():
    game = Game(new_reader())
    game.show(gameui.screen(bag_at=None, world=on_board(ODD)))
    game.answer("cell", ODD)
    loop, started = game.loop, []
    loop.recognizer.new_game = lambda: (started.append(1), ViewReader.new_game(loop.recognizer))
    game.show(gameui.screen(bag_at=None, world=without((21, 23), on_board(ODD))))
    assert started and game.asked == []
    assert game.at(ODD) is None and game.at((21, 23)) is None


def test_a_real_tile_on_the_square_is_read_later():
    game = Game(new_reader())
    game.show(gameui.screen(bag_at=None, world=on_board(ODD)))
    game.answer("cell", ODD)
    img = gameui.board()
    x, y = (round(BOARD_AT[i] + ODD[1 - i] * PITCH) for i in (0, 1))
    side = round(PITCH)
    from_ = round(BOARD_AT[0] + 27 * PITCH)  # the E of DENIED
    img[y : y + side, x : x + side] = img[y : y + side, from_ : from_ + side]
    assert game.show(gameui.screen(bag_at=None, world=img)) == []
    assert game.at(ODD) == ("E", False)


def test_a_rescan_takes_the_answer_back():
    game = Game(new_reader())
    frame = gameui.screen(bag_at=None, world=on_board(ODD))
    game.show(frame)
    assert game.answer("cell", ODD) == []
    game.loop.rescan()  # the program's own, for example after new words
    assert game.show(frame) == []
    game.loop.rescan(take_back=True)
    assert game.show(frame) == [("cell", ODD)]


@pytest.mark.parametrize("answer", [NO_TILE, "E", "e"])
def test_the_loop_tells_of_each_answer_and_of_each_one_taken_back(answer):
    """The session writes the calibration to its file then."""
    game, told = Game(new_reader()), []
    cal = game.loop.recognizer.cal
    game.loop.on_answers = lambda: told.append(len(cal.no_tiles))
    assert not game.loop.confirm_tile("cell", ODD, answer)  # nothing is asked yet
    game.show(gameui.screen(bag_at=None, world=on_board(ODD)))
    assert told == []
    assert game.loop.confirm_tile("cell", ODD, answer)
    assert told == [answer == NO_TILE]
    game.loop.rescan()
    game.show(rack_screen())
    assert game.loop.confirm_tile("rack", 2, NO_TILE)
    game.loop.rescan(take_back=True)
    assert told == [answer == NO_TILE, 1 + (answer == NO_TILE), 0]


def test_a_known_tile_stays_under_a_picture_that_is_no_tile():
    """The answer is about what lies there now, not about the tile that was there before."""
    game = Game(new_reader())
    game.show(over_board(ODD))
    game.answer("cell", ODD)
    img = gameui.screen(bag_at=None)
    assert game.show(img) == [] and game.at((22, 30)) == ("E", False)
    x, y = BOARD_AT[0] + 30 * PITCH, BOARD_AT[1] + 22 * PITCH + gameui.TOP
    box = slice(round(y), round(y + PITCH)), slice(round(x), round(x + PITCH))
    img[box] = over_board(ODD)[box[0], slice(box[1].start + 102, box[1].stop + 102)]
    game.show(img)
    assert game.asked == [] and game.at((22, 30)) == ("E", False)


def rack_screen(text="&", slot=2, **kw):
    """The rack with a sign in the place of one letter."""
    img = gameui.screen(bag_at=None, **kw)
    x, y = gameui.RACK_AT[0] + 24 + round(slot * 112.8), gameui.RACK_AT[1] + 14
    img[y + 20 : y + 92, x + 14 : x + 88] = img[y + 60, x + 9]
    img[y + 8 : y + 34, x + 58 : x + 92] = img[y + 60, x + 9]
    cv2.putText(
        img, text, (x + 26, y + 80), cv2.FONT_HERSHEY_DUPLEX, 2, (255, 255, 255), 5, cv2.LINE_AA
    )
    return img


def test_a_place_of_the_rack_that_is_no_tile():
    game = Game(new_reader())
    frame = rack_screen()
    assert game.show(frame) == [("rack", 2)]
    assert game.answer("rack", 2) == []
    assert game.loop.snapshot.rack == Counter("ANAIKW") and game.asked == []
    # the board moves and the sign stays; then the rack changes
    game.show(rack_screen(right=40, down=gameui.TOP + 60))
    assert game.asked == []
    game.show(rack_screen(taken=(0, 1)))
    assert game.asked == [] and rack_of(game.loop.last_reading) == "AIKW"
    assert game.show(gameui.screen(bag_at=None)) == []
    assert game.loop.snapshot.rack == Counter("ANJAIKW")
    game.loop.rescan(take_back=True)
    assert game.show(frame) == [("rack", 2)]


def test_a_rack_tile_can_be_named_a_blank():
    game = Game(new_reader())
    game.show(rack_screen())
    assert game.answer("rack", 2, "?") == []
    assert game.loop.snapshot.rack == Counter("AN?AIKW")
    cal = Calibration.from_json(game.loop.recognizer.cal.to_json())
    later = Game(ViewReader(cal, game.loop.recognizer.profile))
    assert later.show(rack_screen()) == []
    assert later.loop.snapshot.rack == Counter("AN?AIKW")


@pytest.fixture
def by_hand():
    """The reader that is calibrated by hand, a drawn board, and an empty square on it that
    touches a tile."""
    scene = random_scene(4, theme="meadow", cell=44, tentative=False, min_turn=8)
    img, labels = render(scene)
    reader = Recognizer(calibrate_on("meadow", [1000, 1001], 44), demo_profile("demo_garden"))
    board = labels["board"]
    square = next(
        (r, c)
        for r in range(1, len(board))
        for c in range(len(board[0]))
        if not board[r][c] and board[r - 1][c] and not reader.profile.premium_at(r, c)
    )
    return reader, img, square


def test_the_reader_by_hand_keeps_the_answer(by_hand):
    reader, img, square = by_hand
    x, y = reader.grid_for(img).cell_rect(*square)[:2]
    odd = symbol(img.copy(), x, y, 44)
    game = Game(reader)
    assert game.show(odd) == [("cell", square)]
    assert game.answer("cell", square) == []
    assert game.at(square) is None
    assert game.show(img) == [] and game.show(odd) == []
    game.loop.rescan(take_back=True)
    assert game.show(odd) == [("cell", square)]


def test_the_answers_are_kept_with_the_calibration(by_hand):
    reader, img, square = by_hand
    x, y = reader.grid_for(img).cell_rect(*square)[:2]
    odd = symbol(img.copy(), x, y, 44)
    reader.learn_from_corrections(odd, reader.read(odd), {square: None})
    again = Recognizer(Calibration.from_json(reader.cal.to_json()), reader.profile)
    cell = again.read(odd).cells[square[0]][square[1]]
    assert cell.no_tile and cell.letter is None
    assert np.allclose(again.cal.no_tiles[0].spot, reader.cal.no_tiles[0].spot)


def test_the_status_stays_ready_while_answering():
    game = Game(new_reader())
    game.show(gameui.screen(bag_at=None, world=on_board(ODD)))
    game.answer("cell", ODD)
    assert game.loop.snapshot.status != Status.CHECK
