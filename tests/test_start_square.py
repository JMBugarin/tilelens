"""Before the first word, the start square shows a sign of the game and no tile."""

import pytest

from tilelens.capture.source import CallableSource
from tilelens.rules.board import Board, Tile
from tilelens.rules.profile import demo_profile
from tilelens.state.controller import NO_TILE, WAITING, LiveController, Status
from tilelens.state.worker import InlineSolver
from tilelens.synth.game import FakeGame
from tilelens.synth.views import ViewSpec, render_view, with_appearance
from tilelens.vision.autoread import ViewReader, calibrate_auto
from tilelens.vision.evaluate import calibrate_on
from tilelens.vision.recognizer import COMMITTED, UNSEEN, CellRead, Recognizer

START = (6, 6)


class FirstTurn:
    """A game without a word on its board, and the live loop that watches it."""

    def __init__(self, kind, theme, rack="WHISTLE", cell=44):
        self.game = FakeGame(seed=5, theme=theme, cell=cell)
        self.empty = Board(self.game.profile.width, self.game.profile.height)
        self.game.board, self.game.recent, self.game.rack = self.empty, (), list("WHISTLE")
        if kind == "found":
            profile = with_appearance(demo_profile("demo_garden"), theme)
            self.reader = ViewReader(calibrate_auto(self.game.frame(), profile, "WHISTLE"), profile)
        else:
            calibration = calibrate_on(theme, [1000, 1001, 1002], cell)
            self.reader = Recognizer(calibration, self.game.profile)
        self.game.rack = [None if ch == "." else ch for ch in rack]
        self.now = 0.0
        self.loop = LiveController(
            CallableSource(self.game.frame),
            self.reader,
            InlineSolver(self.game.gen),
            self.reader.profile,
            "words",
            clock=lambda: self.now,
            lexicon=self.game.lexicon,
            soft=True,
        )
        self.look(20)

    def look(self, times):
        for _ in range(times):
            self.now += 0.1
            self.loop.tick()

    def lay(self, square):
        self.game.rack[self.game.rack.index("H")] = None
        self.game.tentative[square] = ("H", False)
        self.look(80)

    def over_start(self):
        result = self.loop.snapshot.result
        moves = result.moves if result else ()
        return [m.word for m in moves if START in {(t.row, t.col) for t in m.tiles}]


@pytest.mark.parametrize(
    "kind,theme",
    [
        *[("found", x) for x in ("meadow", "apricot", "slate", "mosaic")],
        *[("calibrated", x) for x in ("meadow", "apricot", "slate", "mosaic", "candy", "ember")],
    ],
)
def test_the_first_move_has_plays(kind, theme):
    turn = FirstTurn(kind, theme)
    snap = turn.loop.snapshot
    assert snap.status == Status.READY and snap.board.get(*START) is None
    assert "cell" not in [kind for kind, *_ in snap.unsure]
    assert snap.result.moves and len(turn.over_start()) == len(snap.result.moves)


@pytest.mark.parametrize("theme", ["apricot", "mosaic"])
def test_the_sign_is_asked_about_while_a_tile_is_missing_from_the_rack(theme):
    """That tile can lie on the start square. Without an answer there is no play at all."""
    turn = FirstTurn("calibrated", theme, "W.ISTLE")
    assert ("cell", START) in [question[:2] for question in turn.loop.snapshot.unsure]
    assert turn.loop.confirm_tile("cell", START, NO_TILE)
    turn.look(5)
    assert turn.loop.snapshot.board.get(*START) is None and turn.over_start()


@pytest.mark.parametrize(
    "word,at,blank", [("FAN", 1, 1), ("MUG", 1, 1), ("AM", 0, 0), ("MUG", 0, None)]
)
def test_the_first_word_stays_on_the_start_square(word, at, blank):
    """In this theme a played tile takes the color of its square."""
    turn = FirstTurn("found", "apricot")
    r, c = START
    tiles = (Tile(r, c + k - at, ch, k == blank) for k, ch in enumerate(word))
    turn.game.board = turn.empty.with_tiles(tuple(tiles))
    turn.look(40)
    assert turn.loop.last_reading.cells[r][c] != CellRead() and not turn.over_start()


@pytest.mark.parametrize("theme", ["meadow", "slate", "candy"])
@pytest.mark.parametrize("square", [START, (6, 9)], ids=["on it", "beside it"])
def test_the_plays_stay_while_the_player_lays_the_first_tile(theme, square):
    turn = FirstTurn("calibrated", theme)
    plays = turn.loop.snapshot.result
    turn.lay(square)
    assert turn.loop.snapshot.detail == WAITING and turn.loop.snapshot.result is plays


@pytest.mark.parametrize("theme", ["meadow", "apricot", "slate", "mosaic", "candy"])
def test_a_popup_over_the_first_word_is_no_sign(theme):
    turn = FirstTurn("calibrated", theme)
    r, c = START
    tiles = tuple(Tile(r, c + k - 1, ch, False) for k, ch in enumerate("HARM"))
    turn.game.board = turn.empty.with_tiles(tiles)
    turn.look(10)
    img = turn.game.frame()
    x, y, w, h = turn.game.geometry.cell_rect(r, c - 1)
    img[y - 4 : y + h + 4, x - 4 : x + 4 * w + 4] = 150
    assert turn.reader.read(img).cells[r][c].state == UNSEEN


def test_a_tile_beside_the_start_square_is_the_first_word():
    turn = FirstTurn("found", "meadow")
    turn.reader._signs.clear()
    turn.game.board = turn.empty.with_tiles((Tile(6, 7, "A", False),))
    cells = turn.reader.read(turn.game.frame()).cells
    assert cells[6][7].state == COMMITTED and cells[6][6] != CellRead()


@pytest.mark.parametrize(
    "theme,cell",
    [("slate", 44), ("paper", 38), ("meadow", 48), ("apricot", 40), ("mosaic", 36), ("candy", 46)],
)
def test_the_sign_is_known_with_a_tile_beside_it(theme, cell):
    """The edge of that tile reaches into the start square."""
    turn = FirstTurn("calibrated", theme, cell=cell)
    for square in ((6, 5), (6, 7), (5, 6), (7, 6)):
        turn.game.tentative = {square: ("H", False)}
        assert turn.reader.read(turn.game.frame()).cells[6][6] == CellRead()


@pytest.mark.parametrize("theme", ["ember", "meadow", "apricot", "slate"])
def test_the_sign_is_known_at_another_zoom(theme):
    turn = FirstTurn("found", theme)

    def shown(zoom):
        spec = ViewSpec((1100, 900), zoom, (0.5, 0.56))
        return render_view(turn.game.scene(), spec)[0]

    profile = turn.reader.profile
    reader = ViewReader(calibrate_auto(shown(1.0), profile, "WHISTLE"), profile)
    reader.board_confirmed(reader.read(shown(1.0)))
    turn.game.rack[2], turn.game.tentative = None, {(6, 7): ("I", False)}
    for zoom in (0.7, 0.8, 1.2, 1.4, 1.8):
        assert reader.read(shown(zoom)).cells[6][6] == CellRead()


@pytest.mark.parametrize("theme", ["meadow", "apricot", "slate", "candy", "ember"])
@pytest.mark.parametrize("word", ["HE", "MUG"])
def test_a_blank_that_lands_first_is_no_sign(theme, word):
    """For one look the first tile of the word is the only one on the board."""
    turn = FirstTurn("calibrated", theme)
    r, c = START
    tiles = [Tile(r, c + k, ch, k == 0) for k, ch in enumerate(word)]
    for landed, looks in ((1, 1), (len(tiles), 60)):
        turn.game.board = turn.empty.with_tiles(tuple(tiles[:landed]))
        turn.look(looks)
    assert turn.loop.last_reading.cells[r][c] != CellRead() and not turn.over_start()


def test_rescan_forgets_the_sign():
    """The app started when the first tile of a word was alone on the board."""
    turn = FirstTurn("calibrated", "meadow")
    r, c = START
    tiles = Tile(r, c, "H", True), Tile(r, c + 1, "E", False)
    turn.reader._signs.clear()
    turn.game.board = turn.empty.with_tiles(tiles[:1])
    turn.reader.board_confirmed(turn.reader.read(turn.game.frame()))
    turn.game.board = turn.empty.with_tiles(tiles)
    turn.look(20)
    assert turn.over_start()
    turn.loop.rescan(take_back=True)
    turn.look(20)
    assert not turn.over_start()
