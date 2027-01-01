"""What the reader knows of the rack while the board pans and zooms under it, the whole game moves,
or the rack changes its size, also when something covers it at the same time."""

import copy
import functools

import cv2
import gameui
import numpy as np
import pytest
from test_cut_rack import at_slot
from test_game_interface import new_reader, rack_of, scanned, watch

from tilelens.synth.scenes import random_scene
from tilelens.synth.views import ViewSpec, render_view
from tilelens.vision.autoread import RackPlace
from tilelens.vision.grid import Grid
from tilelens.vision.locate import BoardView
from tilelens.vision.recognizer import Reading

THEMES = ("slate", "apricot", "meadow", "ember", "harbor", "mosaic")
SIDES = ("left", "right", "top", "bottom")
WAYS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))
SIZE = (1500, 1000)
ALL = tuple(range(7))


@functools.lru_cache(maxsize=32)
def screen(theme, keep, height, center=(0.5, 0.45), zoom=1.4, shift=(0, 0), rack=True):
    """The picture, the places of the rack in it, and where its board is. The whole game can lie
    elsewhere, or show no rack."""
    scene = random_scene(5, theme=theme, cell=48, tentative=False, min_turn=8)
    scene.rack = [x if i in keep else None for i, x in enumerate("AEIRTSN")]
    img, labels = render_view(
        scene, ViewSpec(SIZE, zoom, center, [], height / 1000 if rack else 0.012)
    )
    at, (dx, dy) = labels["view"], shift
    if dx or dy:
        move = np.float32([[1, 0, dx], [0, 1, dy]])
        img = cv2.warpAffine(img, move, SIZE, borderValue=(40, 40, 40))
    slots = [(x + dx, y + dy, w, h) for x, y, w, h in at["rack_slots"]]
    visible = np.array(at["visible"])
    grid = Grid(at["x0"] + dx, at["y0"] + dy, at["pitch"], at["pitch"], *visible.shape)
    return img, slots, BoardView(grid, visible, 1.0, 1.0, 100)


def bar(img, slots, keep, side, share, color):
    """The picture with something over this side of each tile."""
    img, first = img.copy(), slots[keep[0]]
    x, y, w, h = first
    paint = {
        "tile": img[y + h // 2, x + round(0.11 * w)].copy(),
        "contrast": (60, 60, 200),
    }[color]
    d = round(share * h)
    for x, y, w, h in (slots[k] for k in keep):
        part = {
            "left": np.s_[y - 3 : y + h + 3, x - 3 : x + d],
            "right": np.s_[y - 3 : y + h + 3, x + w - d : x + w + 3],
            "top": np.s_[y - 3 : y + d, x - 3 : x + w + 3],
            "bottom": np.s_[y + h - d : y + h + 3, x - 3 : x + w + 3],
        }[side]
        img[part] = paint
    return img


@functools.cache
def calibrated(theme):
    return scanned(theme)


def fresh(theme):
    return copy.deepcopy(calibrated(theme))


def look(reader, img, view):
    reader.locates += 1
    return len(reader._read_rack(img, view)), reader.last_rack_covered


def seen_whole(theme, keep, height, **at):
    """A reader that saw this rack without a cover."""
    img, slots, view = screen(theme, keep, height, **at)
    reader = fresh(theme)
    assert [look(reader, img, view) for _ in range(2)] == [(len(keep), 0)] * 2
    return reader, img, slots, view


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("keep", [ALL, (1, 2, 5), (3,)])
@pytest.mark.parametrize("height", [45, 110])
def test_a_covered_rack_stays_known_while_the_board_moves_under_it(theme, keep, height):
    reader, clean, slots, view = seen_whole(theme, keep, height)
    known = (0, len(keep))
    for i, (right, down) in enumerate(WAYS):
        side, share = SIDES[i % 4], (0.2, 0.3, 0.55, 0.8)[(i + len(keep)) % 4]
        step, zoom = (0.02, 0.1)[i % 2], (1.4, 1.4, 1.15)[i % 3]
        center = 0.5 + step * right, 0.45 + step * down
        moved, _, there = screen(theme, keep, height, center=center, zoom=zoom)
        for color in ("contrast", "tile"):
            before, after = (bar(img, slots, keep, side, share, color) for img in (clean, moved))
            first, together = copy.copy(reader), copy.copy(reader)
            steps = [(before, view), (after, there), (after, there), (before, view), (after, there)]
            case = (right, down), side, share, zoom, color
            assert [look(first, *at) for at in steps] == [known] * 5, case
            assert look(first, moved, there) == (len(keep), 0), case
            assert [look(together, *at) for at in steps[1:]] == [known] * 4, case
            assert look(together, clean, view) == (len(keep), 0), case


@pytest.mark.parametrize("theme", THEMES)
def test_some_whole_tiles_beside_the_cover_change_nothing(theme):
    reader, clean, slots, view = seen_whole(theme, ALL, 82)
    for cut in ((0, 1, 2, 3, 4), (6,), (1, 3, 5)):
        moved, _, there = screen(theme, ALL, 82, center=(0.58, 0.5))
        for img, at in ((clean, view), (moved, there)):
            assert look(reader, bar(img, slots, cut, "top", 0.4, "contrast"), at) == (
                7 - len(cut),
                len(cut),
            )


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("shift", [(90, 0), (-90, -30), (20, -45), (5, -6)])
def test_the_places_move_with_the_whole_game(theme, shift):
    """The cover lies on the game and moves with it, and then it is gone."""
    reader, img, slots, view = seen_whole(theme, ALL, 82)
    now, there, at = screen(theme, ALL, 82, shift=shift)
    assert look(reader, bar(img, slots, ALL, "bottom", 0.3, "contrast"), view) == (0, 7)
    assert look(reader, bar(now, there, ALL, "bottom", 0.3, "contrast"), at) == (0, 7)
    assert look(reader, now, at) == (7, 0)


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("rack", [True, False])
def test_nothing_stays_of_a_rack_that_left_while_the_board_moved(theme, rack):
    """Its tiles are gone, or all of it, and the cover too or not."""
    for i, (right, down) in enumerate(WAYS):
        reader, img, slots, view = seen_whole(theme, ALL, 82)
        side = SIDES[i % 4]
        assert look(reader, bar(img, slots, ALL, side, 0.4, "contrast"), view) == (0, 7)
        center = 0.5 + 0.08 * right, 0.45 + 0.08 * down
        empty, _, at = screen(theme, (), 82, center=center, rack=rack)
        for frame in (bar(empty, slots, ALL, side, 0.4, "contrast"), empty):
            assert look(reader, frame, at)[1] == 0, (right, down)


def test_the_panel_says_that_the_rack_is_covered_after_a_pan():
    a, slots, _ = screen("slate", ALL, 110)
    for center in ((0.6, 0.45), (0.5, 0.45)):
        frame = bar(screen("slate", ALL, 110, center=center)[0], slots, ALL, "bottom", 0.3, "tile")
        x, y, w, h = slots[0]
        end = slots[6][0] + w
        frame[y + round(0.7 * h) : y + h + 6, x - 6 : end + 6] = a[y + h // 2, x + round(0.11 * w)]
        _, loop = watch(scanned("slate"), [a] * 12 + [frame] * 60)
        assert loop.last_reading.rack_covered == 7, center
        assert loop.snapshot.detail == "Rack is covered"


def test_a_pan_under_a_covered_real_rack_and_back():
    reader, clean = new_reader(), gameui.screen(bag_at=None)
    rack = reader.read(clean).rack
    x, y, w, h = rack[0].rect
    paint, end = clean[y + h // 2, x + round(0.11 * w)], rack[-1].rect[0] + w
    for right, down in ((0, 150), (100, 150), (0, 150), (-90, 150), (0, 100), (0, 150)):
        img = gameui.screen(bag_at=None, right=right, down=down)
        img[y + round(0.7 * h) : y + h + 6, x - 6 : end + 6] = paint
        for _ in range(2):
            reading = reader.read(img)
            assert (reading.rack, reading.rack_covered) == ([], 7), (right, down)
    assert rack_of(reader.read(clean)) == "ANJAIKW"


def keep_place(reader, img, view, height):
    rack = reader._read_rack(img, view)
    reader.keep_rack(Reading([], rack, view.grid, True, 0.0), SIZE)


@pytest.mark.parametrize("theme", THEMES)
def test_a_kept_rack_that_was_covered_is_not_empty(theme):
    """The board moves so that a square lies just under the last tile."""
    zoom, center = 1.25, (0.46, 0.4)
    reader, img, slots, view = seen_whole(theme, (3,), 110, center=center, zoom=zoom)
    keep_place(reader, img, view, 110)
    x, y, w, h = slots[3]
    one, two = (screen(theme, (3,), 110, center=(c, c), zoom=zoom)[2].grid for c in (0.4, 0.5))
    grid = view.grid
    off = (
        ((x + w / 2 - grid.x0) / grid.pitch_x - 0.5) % 1 * grid.pitch_x,
        ((y + h / 2 - grid.y0) / grid.pitch_y - 0.5) % 1 * grid.pitch_y,
    )
    to = tuple(
        c + 0.1 * d / (b - a)
        for c, d, a, b in zip(center, off, (one.x0, one.y0), (two.x0, two.y0), strict=True)
    )
    moved, _, there = screen(theme, (3,), 110, center=to, zoom=zoom)
    assert look(reader, bar(img, slots, (3,), "top", 0.5, "contrast"), view) == (0, 1)
    for _ in range(2):
        reader.locates += 1
        rack = reader._read_rack(moved, there)
        assert any(at_slot(tile, slots[3]) for tile in rack) and not reader.last_rack_covered


@pytest.mark.parametrize("theme", THEMES)
def test_a_kept_rack_that_moves_by_about_one_step_keeps_all_its_tiles(theme):
    reader, img, slots, view = seen_whole(theme, ALL, 72)
    keep_place(reader, img, view, 72)
    step = slots[1][0] - slots[0][0]
    for by in (step - 3, 3 - step):
        now, there, at = screen(theme, ALL, 72, shift=(by, 0))
        other = copy.copy(reader)
        cut = (0, 1, 2, 3, 5, 6)
        assert look(other, bar(img, slots, cut, "bottom", 0.15, "contrast"), view) == (1, 6)
        assert look(other, bar(now, there, cut, "bottom", 0.15, "contrast"), at) == (1, 6)
        assert look(other, now, at) == (7, 0)


@pytest.mark.parametrize("theme", THEMES)
def test_a_zoom_does_not_make_the_rack_too_small(theme):
    """Each square is more than five times as large as a rack tile then."""
    reader, *_ = seen_whole(theme, ALL, 40)
    img, _, view = screen(theme, ALL, 40, center=(0.45, 0.62), zoom=2.4)
    assert view.grid.pitch_x > 5 * 31
    assert [look(reader, img, view) for _ in range(2)] == [(7, 0)] * 2


@pytest.mark.parametrize("theme", THEMES)
def test_a_rack_that_gets_its_old_size_back_has_all_its_tiles(theme):
    view = screen(theme, ALL, 110)[2]
    ways = [(45, h, h, 45) for h in (40, 42, 48, 50, 53, 60, 75, 110)]
    ways += [(60, h, h, 60) for h in (45, 52, 55, 65, 68, 90)]
    ways += [(45, *range(46, 54), *range(53, 44, -1)), (60, *range(59, 51, -1), *range(52, 61))]
    ways += [(45, 49, 60, 49, 45), (45, 55, 70, 90, 110, 45), (110, 90, 70, 55, 45, 110)]
    for keep in [(0,), (6,), (2, 3), (0, 6), ALL]:
        img = {h: screen(theme, keep, h)[0] for h in {h for heights in ways for h in heights}}
        for heights in ways:
            reader, ends = fresh(theme), heights[0]
            for h in (ends, *heights):
                seen = look(reader, img[h], view)
            assert seen == look(reader, img[ends], view) == (len(keep), 0), (keep, heights)


@pytest.mark.parametrize("theme", THEMES)
def test_the_old_size_is_known_after_the_board_or_the_game_moved(theme):
    for keep in [(0,), (2, 3)]:
        for at in ({"center": (0.55, 0.5)}, {"zoom": 1.2}, {"shift": (40, -25)}):
            reader, img, slots, view = seen_whole(theme, keep, 45)
            large, _, _ = screen(theme, keep, 50)
            assert look(reader, large, view) == (len(keep), 0)
            for h in (50, 45, 45):
                now, _, there = screen(theme, keep, h, **at)
                assert look(reader, now, there) == (len(keep), 0), (keep, at, h)


def test_the_last_tile_is_in_the_plays_again_at_its_old_size():
    a, b = (screen("slate", (0,), h)[0] for h in (45, 50))
    _, loop = watch(scanned("slate"), [a] * 12 + [b] * 12 + [a] * 20)
    assert rack_of(loop.last_reading) == "A" and loop.snapshot.rack["A"] == 1
    assert "covered" not in loop.snapshot.notice + loop.snapshot.detail


@pytest.mark.parametrize("theme", THEMES)
def test_a_cover_at_the_old_size_is_told(theme):
    view = screen(theme, ALL, 110)[2]
    for keep in [(3,), (0, 6), ALL]:
        reader, img, slots, _ = seen_whole(theme, keep, 45)
        assert look(reader, screen(theme, keep, 50)[0], view) == (len(keep), 0)
        assert look(reader, img, view) == (len(keep), 0)
        for side in SIDES:
            for share in (0.15, 0.5, 0.8):
                cut = bar(img, slots, keep, side, share, "contrast")
                assert look(copy.copy(reader), cut, view) == (0, len(keep)), (side, share)


@pytest.mark.parametrize("pixels,hidden", [(19, 0), (20, 1), (21, 1)])
def test_a_twentieth_of_a_place_tells_that_a_tile_is_there(pixels, hidden):
    reader = fresh("slate")
    tile = tuple(reader.profile.appearance.rack_tile)
    img = np.full((60, 60, 3), 40, np.uint8)
    img[20:40, 20:40][np.unravel_index(range(pixels), (20, 20))] = tile
    grid = Grid(0.0, 0.0, 40.0, 40.0, 13, 13)
    row = RackPlace((60, 60), grid, (30.0,), 30.0, 20.0, 20.0, held=(30.0,), under=(40, 40, 40))
    assert reader._hidden_places(img, [], [], row, 18.0) == hidden
