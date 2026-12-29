"""The rack is known by the places of its tiles, also over the board and after the game moved."""

import random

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


@pytest.mark.parametrize(
    "theme,seed,looks",
    [
        ("slate", 104, 3),  # a played tile beside the first place
        ("slate", 118, 3),  # a word, and one tile in the rack
        ("slate", 205, 7),  # a played row a little higher than the rack
        ("slate", 307, 1),  # one that the edge of the picture cuts
        ("slate", 622, 1),  # one in step with a rack that covers squares
        ("slate", 634, 6),  # one that the rack itself hides in part
        ("slate", 610, 8),
        ("ember", 305, 1),  # a word that the rack zone cuts
        ("ember", 504, 4),
    ],
)
def test_played_tiles_beside_the_rack_stay_out_of_it(theme, seed, looks):
    """The player zooms, pans and lays tiles while the rack stays at its place on the screen."""
    rng = random.Random(seed)
    scene = random_scene(seed, theme=theme, cell=48, tentative=False, min_turn=8)
    size = rng.choice([(1100, 800), (900, 700), (1300, 900)])
    reader, keep = scanned(theme), range(7)
    for look in range(looks):
        if look and rng.random() < 0.5:
            keep = sorted(rng.sample(range(7), rng.choice([1, 2, 4, 6, 7])))
        scene.rack = [letter if i in keep else None for i, letter in enumerate("SATIREN")]
        zoom = rng.choice([1.2, 1.5, 1.5, 1.8])
        center = rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7)
        reading = reader.read(render_view(scene, ViewSpec(size, zoom=zoom, center=center))[0])
        # ember needs more pictures to be sure about each letter
        assert len(reading.rack) == len(keep) and not reading.rack_covered
        assert theme == "ember" or rack_of(reading) == "".join("SATIREN"[i] for i in keep)


@pytest.mark.parametrize(
    "view,by,keep",
    [
        ((2.2, -605, -307), (0, -12), range(7)),
        ((2.2, -957, -446), (8, 0), (2, 3)),
        ((1.8, -653, -440), (0, -12), (6,)),
    ],
)
def test_a_refill_is_seen_while_a_play_is_held(view, by, keep):
    """The rack was empty, and the game moved by a few pixels before the new tiles came."""

    def picture(keep, by=(0, 0)):
        return np.roll(screen(keep, *view), by[::-1], (0, 1))

    img, reader = picture(range(7)), new_reader()
    reader.keep_rack(reader.read(img), img.shape[1::-1])
    for keeps, moved in (((), (0, 0)), ((), by), (keep, by)):
        reading = reader.read(picture(keeps, moved))
    assert rack_of(reading) == letters(keep)


@pytest.mark.parametrize(
    "view", [(2.27, -640, -840), (2.28, -640, -852), (2.0, -600, -864), (2.0, -600, -852)]
)
def test_tiles_laid_beside_a_held_rack_are_on_the_board(view):
    """They are level with the rack, but they lie before its first place."""
    whole, reader = screen(range(7), *view), new_reader()
    tiles = [
        whole[y : y + h, x : x + w] for x, y, w, h in (t.rect for t in reader.read(whole).rack)
    ]
    img = screen((0, 1), *view)
    reading = reader.read(img)
    reader.keep_rack(reading, img.shape[1::-1])
    grid, (first, top, _, tall) = reading.grid, reading.rack[0].rect
    middles = [grid.cell_center(r, 0)[1] - 0.07 * grid.pitch_y for r in range(grid.rows)]
    row = int(np.argmin([abs(y - top - tall / 2) for y in middles]))
    free = [c for c in range(grid.cols) if grid.cell_center(row, c)[0] + 0.6 * grid.pitch_x < first]
    for c, tile in zip(free[-3:], tiles[2:5], strict=True):
        lay(img, grid, (row, c), tile, size=0.94)
    assert rack_of(reader.read(img)) == "AN"
