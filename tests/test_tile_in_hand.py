"""A rack tile that the player holds over the board covers squares, and the board stays the same."""

from collections import Counter

import cv2
import pytest
from livegame import Game
from test_hold import make, reading
from test_live import Harness
from test_live import calibration as calibration

from tilelens.capture.source import CallableSource
from tilelens.state.controller import HAND_AFTER
from tilelens.synth.game import FakeGame
from tilelens.synth.render import draw_tile
from tilelens.synth.themes import THEMES
from tilelens.synth.views import with_appearance
from tilelens.vision.autoread import ViewReader, calibrate_auto
from tilelens.vision.evaluate import calibrate_on
from tilelens.vision.recognizer import COMMITTED, UNSEEN, CellRead, Recognizer

HELD = [
    ("meadow", 2, (6, 1), (0.65, 0.05)),
    ("meadow", 3, (9, 4), (0.51, 0.78)),
    ("meadow", 5, (2, 2), (0.83, 0.89)),
    ("apricot", 2, (9, 4), (0.01, 0.07)),
    ("apricot", 4, (6, 9), (0.99, 0.21)),
    ("apricot", 4, (6, 7), (0.72, 0.53)),
]


@pytest.mark.parametrize("theme,seed,square,part", HELD)
def test_a_tile_held_over_a_found_board_keeps_the_plays(calibration, theme, seed, square, part):
    h = Harness(calibration, seed=seed, theme=theme, soft=True)
    profile = with_appearance(h.game.profile, theme)
    rack = "".join(h.game.rack)
    h.ctrl.recognizer = ViewReader(calibrate_auto(h.game.frame(), profile, rack), profile)
    h.tick(20)
    plays = h.settle().result
    assert plays is not None
    x, y, w, tall = h.game.geometry.cell_rect(*square)
    slot = next(i for i, letter in enumerate(h.game.rack) if letter)
    h.game.drag = x + part[0] * w, y + part[1] * tall, h.game.rack[slot]
    h.game.rack[slot] = None
    for _ in range(round(HAND_AFTER * 10) + 15):
        h.tick()
        assert h.ctrl.snapshot.result is plays


def test_a_tile_in_the_hand_keeps_the_plays_in_random_games():
    wrong = {}
    for seed in range(120):
        game = Game(seed, True, more=True, blind=True)
        problems = game.play(12)
        if problems:
            wrong[seed] = game.log, problems
    assert not wrong


@pytest.mark.parametrize("marked", [False, True])
def test_a_tile_held_still_over_empty_squares_keeps_the_plays_for_a_while(marked):
    """The game can mark its place in the rack, which then looks like a covered tile."""
    rec, loop, tick = make("CATSO")
    tick(12)
    plays = loop.snapshot.result
    rec.current = reading("CATO")
    rec.current.rack_covered = int(marked)
    for square in ((3, 3), (3, 4)):
        rec.current.cells[square[0]][square[1]] = CellRead(state=UNSEEN, under=True)
    tick(100)
    assert loop.snapshot.result is plays and not loop.snapshot.notice
    tick(80)  # a sign of the game over a tile that was played with an empty bag
    assert loop.snapshot.result is not plays and loop.snapshot.rack == Counter("CATO")


@pytest.mark.parametrize(
    "theme,cell,seed,slot,square,part,beside",
    [
        ("candy", 44, 3, 6, (6, 6), (0.626, 0.494), (6, 7)),
        ("candy", 32, 0, 2, (10, 5), (0.241, 0.574), (10, 4)),
        ("candy", 32, 1, 1, (1, 7), (0.242, 0.873), (1, 6)),
        ("harbor", 32, 9, 1, (4, 2), (0.968, 0.524), (4, 3)),
    ],
)
def test_the_edge_of_a_held_tile_is_no_letter(theme, cell, seed, slot, square, part, beside):
    """In the next square it looks like an I."""
    game = FakeGame(seed=seed, theme=theme, cell=cell)
    reader = Recognizer(calibrate_on(theme, [1000, 1001, 1002], cell), game.profile)
    x, y, w, h = game.geometry.cell_rect(*square)
    game.drag = x + part[0] * w, y + part[1] * h, game.rack[slot]
    game.rack[slot] = None
    seen = reader.read(game.frame()).cells[beside[0]][beside[1]]
    assert seen.letter is None or seen.uncertain


def _found(calibration, **scene):
    """A board that the app found itself, in a game that draws the tile in the hand smaller than
    a square. Its place in the rack still shows that tile."""
    h = Harness(calibration, soft=True, **scene)
    game, theme = h.game, h.game.theme
    profile = with_appearance(game.profile, theme)
    reader = ViewReader(calibrate_auto(game.frame(), profile, "".join(game.rack)), profile)
    held = []

    def frame():
        img = game.frame()
        for (r, c), letter in held:
            x, y, w, tall = game.geometry.cell_rect(r, c)
            cv2.rectangle(img, (x + 1, y + 1), (x + w - 2, y + tall - 2), (220, 60, 120), 2)
            box = x + round(0.18 * w), y + round(0.2 * w), round(0.7 * w), round(0.7 * w)
            look = letter, False, COMMITTED, THEMES[theme], game.profile, 0.85
            draw_tile(img, box, *look, letter_color=THEMES[theme].rack_letter)
        return img

    h.ctrl.recognizer, h.ctrl.source = reader, CallableSource(frame)
    game.recent = ()
    h.tick(20)
    return h, held


HELD_STILL = [
    ("meadow", 36, (10, 2), "X", False),
    ("meadow", 44, (9, 6), "X", False),
    ("meadow", 60, (7, 6), "I", False),
    ("apricot", 44, (7, 2), "D", True),
]


@pytest.mark.parametrize("theme,cell,square,letter,own_move", HELD_STILL)
def test_a_small_tile_held_still_and_then_laid_keeps_the_plays(
    calibration, theme, cell, square, letter, own_move
):
    h, held = _found(calibration, seed=7 if own_move else 5, theme=theme, cell=cell)
    game = h.game
    if own_move:
        h.run(game.place_best(1))
        h.run(game.submit())
        game.recent = ()
        h.tick(20)
    plays = h.ctrl.snapshot.result
    assert plays.moves and not game.board.occupied(*square)
    held.append((square, letter))
    for _ in range(20):
        h.tick()
        assert h.ctrl.snapshot.result is plays
    held.clear()
    game.rack[game.rack.index(letter)] = None
    game.tentative[square] = letter, False
    for _ in range(40):
        h.tick()
        assert h.ctrl.snapshot.result is plays


def test_a_laid_tile_that_reads_as_covered_keeps_the_plays_while_it_lies_there():
    rec, loop, tick = make("CATSO")
    tick(12)
    plays = loop.snapshot.result
    rec.current = reading("CATO")
    rec.current.cells[3][3] = CellRead(state=UNSEEN, under=True, own_look=True)
    tick(400)
    assert loop.snapshot.result is plays


def test_a_laid_tile_of_a_found_board_keeps_the_plays_while_it_lies_there(calibration):
    h, _ = _found(calibration, seed=5, theme="meadow", cell=44)
    plays = h.ctrl.snapshot.result
    tile = plays.moves[0].tiles[-1]
    h.game.rack[h.game.rack.index(tile.letter)] = None
    h.game.tentative[tile.row, tile.col] = tile.letter, tile.blank
    for _ in range(200):
        h.tick()
        assert h.ctrl.snapshot.result is plays
    assert h.ctrl.last_reading.cells[tile.row][tile.col].own_look


@pytest.mark.parametrize("theme", ["meadow", "ember"])
def test_a_sign_over_a_played_tile_does_not_make_it_a_laid_one(calibration, theme):
    h, _ = _found(calibration, seed=5, theme=theme, cell=44)
    img = h.game.frame()
    tile = next(t for t in h.game.board.tiles() if not t.blank)
    x, y, w, _ = h.game.geometry.cell_rect(tile.row, tile.col)
    cv2.circle(img, (x + w - w // 5, y + w // 5), w // 5, (220, 60, 120), -1, cv2.LINE_AA)
    cell = h.ctrl.recognizer.read(img).cells[tile.row][tile.col]
    assert cell.under and not cell.own_look


@pytest.mark.parametrize("theme", ["meadow", "apricot", "ember"])
def test_a_laid_tile_looks_like_one_of_the_rack_also_with_very_round_corners(calibration, theme):
    h, _ = _found(calibration, seed=5, theme=theme, cell=44)
    h.game.tentative[7, 6] = "E", False
    img, reader = h.game.frame(), h.ctrl.recognizer
    grid = reader.read(img).grid
    cells = [[CellRead(state=UNSEEN, under=True) for _ in range(13)] for _ in range(13)]
    reader._mark_own(cells, img, grid)
    assert cells[7][6].own_look


def test_a_strip_in_the_color_of_the_rack_is_no_laid_tile(calibration):
    h, _ = _found(calibration, seed=5, theme="meadow", cell=44)
    img, reader = h.game.frame(), h.ctrl.recognizer
    grid = reader.read(img).grid
    x, y, w, tall = grid.cell_rect(7, 6)
    img[y + tall // 3 : y + 2 * tall // 3 + 1, x + 2 : x + w - 2] = THEMES["meadow"].tile
    cells = [[CellRead(state=UNSEEN, under=True) for _ in range(13)] for _ in range(13)]
    reader._mark_own(cells, img, grid)
    assert not cells[7][6].own_look
