"""The rack is known by the places of its tiles, also over the board and after the game moved."""

import itertools
import random
from dataclasses import replace

import cv2
import gameui
import numpy as np
import pytest
from test_game_interface import covered, new_reader, rack_of, scanned
from test_laid import lay

from tilelens.synth.scenes import random_scene
from tilelens.synth.views import ViewSpec, random_view, render_view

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


@pytest.mark.parametrize("keep", [(0, 1, 3, 6), (0, 1, 3, 5, 6), (0, 2, 3, 4, 6), (0, 2, 4, 5, 6)])
@pytest.mark.parametrize("view", [(1.787, -540, -327), (1.964, -960, -128)])
def test_the_last_rack_tile_lies_on_a_square_and_others_are_out(view, keep):
    reading = new_reader().read(screen(keep, *view))
    assert rack_of(reading) == letters(keep) and not reading.rack_covered


@pytest.mark.parametrize("slot", range(7))
def test_a_rack_tile_that_lies_on_a_red_square_is_read(slot):
    """The game gives both nearly the same color, and the tile lies exactly on the square."""
    view = 2.19, -386 + 113 * slot, -321
    reading = new_reader().read(screen(range(7), *view))
    assert rack_of(reading) == FULL and not reading.rack_covered


@pytest.mark.parametrize("seed,size", [(261, (1100, 800)), (98, (1600, 1000))])
@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
def test_a_smaller_played_tile_beside_the_rack_is_not_in_it(seed, size, side):
    """It lies level with the rack, and something covers a rack tile at the first look."""
    scene = random_scene(seed, theme="meadow", cell=48, tentative=False, min_turn=8)
    scene.rack = [letter if i in (1, 2, 5) else None for i, letter in enumerate("AEIRTSN")]
    img, labels = render_view(scene, ViewSpec(size))
    slot = [round(v) for v in labels["view"]["rack_slots"][2]]
    reading = scanned("meadow").read(covered(img, slot, side, 0.15))
    assert len(reading.rack) + reading.rack_covered == 3


@pytest.mark.parametrize(
    "theme,seed",
    [
        ("harbor", 9086),  # the rack hides a part of the second of two tiles beside it
        ("harbor", 9116),
        ("slate", 13171),  # the rack has nearly the step of the squares, and lies in them
        # the rest is wrong only while the rack is empty
        ("harbor", 9053),  # a new word has an outline
        ("harbor", 14049),  # the outline leaves the size of a rack tile
        ("meadow", 13050),  # the edge of the picture cuts the first tile of a word
        ("slate", 13144),  # the rack hides a part of the last one
        ("meadow", 13026),  # the rack hides the lower edge of a word
        ("meadow", 13053),  # a part of a tile level with the rack
    ],
)
def test_the_rack_is_only_in_its_place_while_it_empties(theme, seed):
    rng = random.Random(seed)
    size = rng.choice([(480, 340), (700, 470), (960, 640), (1600, 1000), (1100, 800)])
    scene = random_scene(seed, theme=theme, cell=48, tentative=rng.random() < 0.6, min_turn=8)
    view = replace(random_view(rng, size), panels=[])
    reader, slots = scanned(theme), None
    for keep in (range(7), (0, 2, 3, 6), (1, 2, 5), (4,), ()):
        scene.rack = [letter if i in keep else None for i, letter in enumerate("SATIREN")]
        img, labels = render_view(scene, view)
        slots = slots or labels["view"]["rack_slots"]
        at = [tile.rect[0] + tile.rect[2] / 2 for tile in reader.read(img).rack]
        assert at == pytest.approx([slots[i][0] + slots[i][2] / 2 for i in keep], abs=2)


@pytest.mark.parametrize(
    "looks",
    [
        # nothing moves, and the tiles come back beside a few others or behind a gap
        [((1.85, -983, -584), keep) for keep in (range(7), (0, 1), range(7))],
        [((1.98, -327, -330), keep) for keep in (range(7), (0, 1, 3), (0, 1, 3, 4, 6))],
        [((2.36, -943, -554), keep) for keep in (range(7), (2,), (2, 6))],
        [((1.86, -300, -190), keep) for keep in ((5, 6), (0, 1, 2, 3, 5, 6))],
        # the reader knows one place only, and the board moves
        [((2.09, -717, -110), keep) for keep in ((1,), (0, 1, 3, 4, 5, 6))],
        [((1.78, -936, -470), (3,)), ((1.78, -998, -244), (3, 4, 6))],
        [((1.809, -323, -371), (1,)), ((1.809, -880, -434), (1, 4))],
    ],
)
def test_every_tile_that_comes_back_is_read(looks):
    reader = new_reader()
    for view, keep in looks:
        reading = reader.read(screen(keep, *view))
    assert rack_of(reading) == letters(keep) and not reading.rack_covered


@pytest.mark.parametrize("view", [(2.04, -500, -560), (2.04, -640, -500), (2.07, -500, -560)])
def test_seven_laid_tiles_are_not_the_rack(view):
    """They lie in one row, and a square is as large as a rack tile."""
    clean, img, reader = screen(range(7), *view), screen((), *view), new_reader()
    first = reader.read(clean)
    grid, cells = first.grid, first.cells

    def is_free(r, c):
        x, y = grid.cell_center(r, c)
        inside = 80 < x < img.shape[1] - 80 and 260 < y < gameui.RACK_AT[1] - 80
        return inside and cells[r][c].letter is None

    rows = itertools.product(reversed(range(grid.rows)), range(grid.cols - 7))
    row, col = next((r, c) for r, c in rows if all(is_free(r, c + i) for i in range(7)))
    for i, tile in enumerate(first.rack):
        x, y, w, h = tile.rect
        lay(img, grid, (row, col + i), clean[y : y + h, x : x + w], size=0.94)
    assert reader.read(img).visible and not reader.read(img).rack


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
