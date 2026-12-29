"""A rack tile that the player holds over the board covers squares, and the board stays the same."""

from collections import Counter

import pytest
from livegame import Game
from test_hold import make, reading
from test_live import Harness
from test_live import calibration as calibration

from tilelens.state.controller import HAND_AFTER
from tilelens.synth.game import FakeGame
from tilelens.synth.views import with_appearance
from tilelens.vision.autoread import ViewReader, calibrate_auto
from tilelens.vision.evaluate import calibrate_on
from tilelens.vision.recognizer import UNSEEN, CellRead, Recognizer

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
