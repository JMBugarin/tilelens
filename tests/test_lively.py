"""The fake game that moves like Letter League, and the hand's work on it."""

import math

import numpy as np
import pytest

from tilelens.synth.lively import VIOLET, LivelyGame
from tilelens.synth.themes import THEMES


class Lively:
    """The lively game on a clock of its own, and a pointer that moves as fast as the real hand."""

    def __init__(self, theme="apricot", cell=44, rack="CATSEE?"):
        self.now = 100.0
        self.game = LivelyGame(
            seed=5, theme=theme, cell=cell, opening_turns=0, clock=lambda: self.now
        )
        self.game.rack = list(rack)

    def slot(self, i):
        x, y, w, h = self.game.geometry.rack_slots[i]
        return x + w / 2, y + h / 2

    def square(self, r, c):
        (x, y), p = self.game.geometry.origin, self.game.geometry.pitch
        return x + (c + 0.5) * p, y + (r + 0.5) * p

    def drag(self, start, end, wait=0.0):
        self.game.press(*start)
        for i in range(1, 11):
            self.now += 0.015
            self.game.carry(*(a + (b - a) * i / 10 for a, b in zip(start, end, strict=True)))
        self.now += wait

    def lay(self, slot, square):
        self.drag(self.slot(slot), self.square(*square), wait=0.8)
        self.game.release(*self.square(*square))

    def color(self, square, right=0.5, down=0.5):
        x, y, w, h = self.game.geometry.cell_rect(*square)
        return tuple(int(v) for v in self.game.frame()[round(y + down * h), round(x + right * w)])


def test_a_lively_tile_trails_and_drops_on_the_square_under_its_middle():
    table = Lively()
    game, end = table.game, table.square(2, 6)
    table.drag(table.slot(0), end, wait=0.05)
    under = game.target()
    assert game.rack[0] == "C" and 60 < math.dist(game.held_at, end) < 300
    assert under not in (None, (2, 6))
    assert table.color(under, right=0.02) == VIOLET
    game.release(*end)
    assert set(game.tentative) == {under} and game.rack[0] is None

    table.drag(table.slot(1), table.square(*under), wait=0.8)
    assert game.target() is None  # a tile lies there
    game.release(*table.square(*under))
    assert set(game.tentative) == {under} and game.rack[1] == "A"


@pytest.mark.parametrize("theme", ["apricot", "meadow"])
def test_a_lively_laid_tile_keeps_the_look_of_the_rack(theme):
    table = Lively(theme)
    tile = THEMES[theme].tile
    table.lay(0, (6, 5))
    game = table.game
    x, y, w, h = game.geometry.cell_rect(6, 5)
    assert game.laid_rect((6, 5))[1] < y - 2 and game.laid_rect((6, 5))[2] > w
    assert table.color((6, 5), right=0.2, down=0.3) == tile
    game.carry(5, 5)
    table.now += 1  # the puffs are gone
    assert game.laid_rect((6, 5)) == (x, y - round(0.07 * w), w, h)
    assert table.color((6, 5), right=0.5, down=-0.02) == tile


def test_lively_effects_come_and_go_and_the_play_button_grows():
    table = Lively()
    game = table.game
    small = game.buttons()["PLAY"]
    empty = table.color((6, 7))
    table.lay(0, (6, 5))
    assert game.says == "Invalid Word" or game.says == "Invalid Placement"
    table.lay(1, (6, 6))
    assert table.color((6, 7), right=0.1) != empty  # a puff
    table.now += 0.6
    assert table.color((6, 7), right=0.1) == empty
    assert not game.outlined and game.buttons()["PLAY"] == small
    table.lay(2, (6, 7))
    assert game.outlined == {(6, 5), (6, 6), (6, 7)} and game.says == ""
    first = game.frame()
    table.now += 0.1
    assert not np.array_equal(first, game.frame())  # flying pieces
    table.now += 2
    assert np.array_equal(game.frame(), game.frame())
    x, y, w, h = game.buttons()["PLAY"]
    assert y < small[1] and y < game.geometry.cell_rect(12, 0)[1] < y + h
    game.press(x + w / 2, y + h / 2)
    assert game.pressed == ["PLAY"]
