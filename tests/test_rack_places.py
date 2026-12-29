"""The rack is known by the places of its tiles, also over the board and after the game moved."""

import cv2
import gameui
import numpy as np
import pytest
from test_game_interface import covered, new_reader, rack_of, scanned
from test_laid import lay

from tilelens.synth.scenes import random_scene
from tilelens.synth.views import ViewSpec, render_view

FULL = "ANJAIKW"


def screen(keep=range(7), *view):
    return gameui.screen(*view, bag_at=None, taken=[i for i in range(7) if i not in keep])


def letters(keep):
    return "".join(FULL[i] for i in keep)


def desk(img, size, at=(100, 60)):
    """A window of this size on a display that is captured as a whole."""
    out = np.full((2000, 2300, 3), 40, np.uint8)
    img = cv2.resize(img, None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
    x, y = at
    h, w = min(img.shape[0], 2000 - y), min(img.shape[1], 2300 - x)
    out[y : y + h, x : x + w] = img[:h, :w]
    return out


@pytest.mark.parametrize("theme,seed", [("meadow", 14), ("slate", 14), ("slate", 10)])
def test_the_rack_wins_after_a_word_was_taken_for_it(theme, seed):
    """The rack is empty in the first look, and a word on the board has the same color."""
    scene = random_scene(seed, theme=theme, cell=48, tentative=False, min_turn=8)
    reader, seen = scanned(theme), []
    looks = [("", (0.5, 0.6)), ("AEIRTSN", (0.5, 0.6)), ("SATIREN", (0.45, 0.55))]
    for rack, center in looks:
        scene.rack = list(rack) or [None] * 7
        img, _ = render_view(scene, ViewSpec((1100, 800), zoom=1.5, center=center))
        seen.append(rack_of(reader.read(img)))
    assert seen[1:] == ["AEIRTSN", "SATIREN"]


def test_laid_tiles_are_not_the_rack_that_was_empty_first():
    clean = screen()
    first, reader = new_reader().read(clean), new_reader()
    for laid in (7, 4, 1):
        img = screen(range(laid, 7))
        for i, tile in enumerate(first.rack[:laid]):
            x, y, w, h = tile.rect
            lay(img, first.grid, (24, 24 + 2 * i), clean[y : y + h, x : x + w], size=0.96)
        reading = reader.read(img)
        assert laid == 7 or rack_of(reading) == letters(range(laid, 7))


@pytest.mark.parametrize("keep", [range(7), (3,), (5, 6)])
def test_the_rack_is_found_when_the_window_gets_another_size(keep):
    view, reader = (2.1, -827, -240), new_reader()
    assert rack_of(reader.read(desk(screen(range(7), *view), 0.9))) == FULL
    for size in (0.9, 1.0, 1.0):
        assert rack_of(reader.read(desk(screen(keep, *view), size))) == letters(keep)


def test_the_rack_is_found_when_the_window_and_the_board_move():
    reader = new_reader()
    assert rack_of(reader.read(desk(screen(range(7), 2.2, -818, -303), 0.9))) == FULL
    moved = desk(screen(range(7), 2.2, -840, -320), 0.9, (280, 99))
    assert rack_of(reader.read(moved)) == FULL


@pytest.mark.parametrize(
    "view,slot,side",
    [
        ((1.8, -887, -533), 4, "left"),
        ((1.8, -887, -533), 1, "right"),
        ((2.1, -827, -240), 3, "left"),
    ],
)
def test_a_cover_over_one_tile_takes_no_other_out_of_the_rack(view, slot, side):
    img, reader = screen(range(7), *view), new_reader()
    at = [tile.rect for tile in reader.read(img).rack]
    reading = reader.read(covered(img, at[slot], side, 0.18))
    assert len(reading.rack) >= 6 and len(reading.rack) + reading.rack_covered == 7
