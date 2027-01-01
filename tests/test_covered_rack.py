"""Rack tiles that something hides in part, and played tiles that lie near the rack."""

import copy
import random

import gameui
import numpy as np
import pytest
from test_game_interface import covered, new_reader, rack_of, scanned, watch

from tilelens.synth.scenes import random_scene
from tilelens.synth.views import ViewSpec, random_view, render_view
from tilelens.vision.recognizer import UNSEEN


def places():
    clean = gameui.screen(bag_at=None)
    return clean, [t.rect for t in new_reader().read(clean).rack]


def over_two(clean, first, second, right=0.3):
    """One cover hides a part of a tile and the first tenth of the next, which is also cut."""
    x, y, w, h = first
    img = clean.copy()
    img[y - 20 : y + h + 20, round(x + w * (1 - right)) : round(second[0] + w * 0.1)] = 60
    return img


@pytest.mark.parametrize("slot", [1, 3, 5])
@pytest.mark.parametrize("right", [0.2, 0.4])
def test_one_cover_over_two_tiles(slot, right):
    clean, at = places()
    reader = new_reader()
    reader.read(clean)
    reading = reader.read(over_two(clean, at[slot], at[slot + 1], right))
    assert len(reading.rack) == 5 and reading.rack_covered == 2, rack_of(reading)
    assert type(reading.rack_covered) is int  # a numpy number breaks the comparison of two looks


def test_the_panel_counts_a_tile_beside_one_that_is_cut():
    clean, at = places()
    _, loop = watch(new_reader(), [over_two(clean, at[1], at[2])] * 12)
    assert loop.snapshot.notice == "2 rack tiles are partly covered; plays leave them out."


@pytest.mark.parametrize("side", ["right", "bottom"])
@pytest.mark.parametrize("keep", [(0, 6), (2, 3), (3,)])
def test_the_last_tiles_are_counted_from_the_places_of_the_whole_rack(keep, side):
    clean, at = places()
    now = gameui.screen(bag_at=None, taken=[i for i in range(7) if i not in keep])
    reader = new_reader()
    for img in (clean, clean, now, now):
        assert reader.read(img).rack_covered == 0
    reading = reader.read(covered(now, at[keep[0]], side, 0.3))
    assert len(reading.rack) + reading.rack_covered == len(keep), rack_of(reading)


def test_a_rack_that_is_covered_along_its_edge_is_not_empty():
    clean, at = places()
    img = clean.copy()
    img[at[0][1] + 69 :, at[0][0] - 60 :] = 60
    reader = new_reader()
    reader.read(clean)
    _, loop = watch(reader, [img] * 12)
    assert loop.last_reading.rack == [] and loop.last_reading.rack_covered == 7
    assert loop.snapshot.detail == "Rack is covered"


def drawn(theme, seed, keep, size, **view):
    scene = random_scene(seed, theme=theme, cell=48, tentative=False, min_turn=8)
    scene.rack = [x if i in keep else None for i, x in enumerate("AEIRTSN")]
    img, labels = render_view(scene, ViewSpec(size, **view))
    return img, [tuple(map(round, r)) for r in labels["view"]["rack_slots"]]


def test_two_tiles_of_a_small_rack_do_not_tell_its_places_exactly():
    img, slots = drawn("apricot", 5, (1, 2, 5), (480, 340))
    x, y, w, h = slots[5]
    reader = scanned("apricot")
    assert len(reader.read(img).rack) == 3
    img[y + round(0.6 * h) : y + h + 9, x - 3 : x + w + 3] = 60
    reading = reader.read(img)
    assert len(reading.rack) + reading.rack_covered == 3, rack_of(reading)


@pytest.mark.parametrize(
    "theme,seed,size,view",
    [
        ("harbor", 7068, (960, 640), {}),
        ("ember", 7035, (1100, 800), {"zoom": 1.8, "center": (0.5897986712, 0.5674746580)}),
    ],
)
def test_a_played_tile_beside_the_rack_is_no_covered_rack_tile(theme, seed, size, view):
    img, _ = drawn(theme, seed, (1, 2, 5), size, **view)
    _, loop = watch(scanned(theme), [img] * 12)
    assert rack_of(loop.last_reading) == "EIS"
    assert not loop.last_reading.rack_covered and "covered" not in loop.snapshot.notice


@pytest.mark.parametrize("right", [237, 241, -1082])
def test_a_tile_beyond_the_display_is_no_covered_one(right):
    clean, _ = places()
    img = np.full_like(clean, 40)
    if right > 0:
        img[:, right:] = clean[:, :-right]
    else:
        img[:, :right] = clean[:, -right:]
    reader = new_reader()
    reader.read(clean)
    reading = reader.read(img)
    assert len(reading.rack) >= 5 and len(reading.rack) + reading.rack_covered <= 7


@pytest.mark.parametrize(
    "theme,seed", [("meadow", 4), ("meadow", 11), ("meadow", 19), ("slate", 4)]
)
def test_a_word_on_the_board_is_not_the_empty_rack(theme, seed):
    """The played tiles have the color of the rack tiles, and the rack is empty for a moment."""
    scene = random_scene(seed, theme=theme, cell=48, tentative=False, min_turn=8)
    reader = scanned(theme)
    for rack in ("AEIRTSN", "", "SATIREN"):
        scene.rack = list(rack) or [None] * 7
        img, _ = render_view(scene, ViewSpec((1100, 800), zoom=1.5, center=(0.5, 0.6)))
        assert rack_of(reader.read(img)) == rack


def test_played_tiles_level_with_the_rack_are_left_out():
    """Four played tiles are nearly as large as the rack tiles, and at the same height."""
    rng = random.Random(7133)
    size = rng.choice([(480, 340), (700, 470), (960, 640), (1600, 1000), (1100, 800)])
    scene = random_scene(7133, theme="slate", cell=48, tentative=rng.random() < 0.6, min_turn=8)
    scene.rack = list("AEIRTSN")
    img, _ = render_view(scene, random_view(rng, size))
    assert rack_of(scanned("slate").read(img)) == "AEIRTSN"


@pytest.mark.parametrize("height", [0.11, 0.105])
def test_a_square_just_above_the_rack_stays_in_view(height):
    scene = random_scene(41, theme="slate", cell=40, tentative=False)
    spec = ViewSpec(zoom=1.8, center=(0.7, 0.4), rack_height=height)
    img, labels = render_view(scene, spec)
    assert labels["view"]["visible"][7][8]
    _, loop = watch(scanned("slate"), [img] * 18)
    cell = loop.last_reading.cells[7][8]
    assert cell.letter == "A" and not cell.uncertain
    assert loop.snapshot.board.get(7, 8) == ("A", False)


def test_a_letter_cut_from_the_first_look_is_left_out_of_plays():
    clean, at = places()
    frame = covered(clean, at[1], "top", 0.17)
    _, loop = watch(new_reader(), [frame] * 15)
    assert rack_of(loop.last_reading) == "AJAIKW"
    assert loop.last_reading.rack_covered == 1
    assert not loop.snapshot.rack["N"]


@pytest.mark.parametrize("intact_first", [False, True])
@pytest.mark.parametrize("side", ["top", "bottom", "left", "right"])
@pytest.mark.parametrize("shares", [(5, 10, 15, 17, 20, 25), (84, 82, *range(30, 96, 5), 97)])
def test_the_rack_leaves_out_and_counts_each_cut_tile(side, intact_first, shares):
    clean = gameui.screen(bag_at=None)
    reader = new_reader()
    first = new_reader().read(clean)
    if intact_first:
        reader.remember_rack(reader.read(clean))
    for slot, tile in enumerate(first.rack):
        expected = "ANJAIKW"[:slot] + "ANJAIKW"[slot + 1 :]
        for percent in shares:
            frame = covered(clean, tile.rect, side, percent / 100)
            look = copy.copy(reader)
            rack = look._read_rack(frame, first.view)
            assert "".join(t.letter or "?" for t in rack) == expected, (slot, percent)
            assert look.last_rack_covered == 1, (slot, percent)
            assert len(look.last_rack_glyphs) == len(rack)


def rack_drawn(theme, keep, height):
    """The same screen with the rack in this height."""
    view = {"zoom": 1.4, "center": (0.5, 0.45), "rack_height": height / 1000}
    return drawn(theme, 5, keep, (1500, 1000), **view)


@pytest.mark.parametrize("theme", ["slate", "apricot", "meadow", "ember", "harbor", "mosaic"])
def test_a_rack_that_changes_its_size_a_little_loses_no_tile(theme):
    base = scanned(theme)
    view = base.locate(rack_drawn(theme, range(7), 110)[0])
    for keep in [(3,), (0,), (6,), (2, 3), (0, 6), (1, 4), (1, 2, 5), range(7)]:
        looks = [[110, 110, h, h, 110] for h in (107, 108, 109, 111, 112)]
        looks += [[h, h, h + d, h] for h in (45, 60, 82, 130) for d in (-2, 1)]
        looks += [[106, 106, *range(107, 113), *range(111, 105, -1)]]
        looks += [[112, 112, *range(111, 105, -1), *range(107, 113)]]
        img = {h: rack_drawn(theme, keep, h)[0] for h in {h for look in looks for h in look}}
        for heights in looks:
            reader, seen = copy.copy(base), []
            for h in heights:
                rack = reader._read_rack(img[h], view)
                seen.append((len(rack), reader.last_rack_covered))
            assert seen == [(len(keep), 0)] * len(seen), (keep, heights)


def test_the_last_tile_stays_in_the_plays_when_the_rack_gets_smaller():
    frames = [rack_drawn("slate", (3,), h)[0] for h in (110, 108)]
    _, loop = watch(scanned("slate"), [frames[0]] * 12 + [frames[1]] * 12)
    assert rack_of(loop.last_reading) == "R" and loop.snapshot.rack["R"] == 1
    assert "covered" not in loop.snapshot.notice + loop.snapshot.detail


@pytest.mark.parametrize("side", ["top", "bottom", "left", "right"])
@pytest.mark.parametrize("theme,height", [("slate", 110), ("ember", 82), ("harbor", 60)])
@pytest.mark.parametrize("keep", [(3,), (0, 6), (0, 2, 4, 6)])
def test_a_cover_that_comes_slowly_takes_the_tile_out(theme, height, side, keep):
    img, _ = rack_drawn(theme, keep, height)
    reader = scanned(theme)
    first = reader.read(img)
    rect, view = first.rack[0].rect, first.view
    assert len(first.rack) == len(keep)
    for pixels in range(1, round(0.3 * rect[3])):
        rack = reader._read_rack(covered(img, rect, side, pixels / rect[3]), view)
        out = len(keep) - len(rack), reader.last_rack_covered
        assert out == (1, 1) or (pixels <= 2 and out == (0, 0)), pixels


def test_a_small_difference_in_the_sides_can_be_rounding():
    clean, at = places()
    reader = new_reader()
    for share, expected in [(0.02, "ANJAIKW"), (0.05, "AJAIKW"), (0, "ANJAIKW")]:
        reading = reader.read(covered(clean, at[1], "top", share))
        assert rack_of(reading) == expected
        assert reading.rack_covered == 7 - len(expected)


@pytest.mark.parametrize("theme", ["meadow", "ember"])
def test_the_rack_background_extends_past_the_last_letter(theme):
    scene = random_scene(23, theme=theme, cell=48, tentative=False, min_turn=8)
    img, labels = render_view(scene, random_view(random.Random(23), (1500, 1000)))
    assert not labels["view"]["visible"][8][12]
    reading = scanned(theme).read(img)
    assert reading.cells[8][12].state == UNSEEN


@pytest.mark.parametrize(
    "theme,strip,size",
    [
        *(("apricot", 79, size) for size in [(1280, 720), (960, 640), (1100, 800)]),
        *(
            (theme, strip, (1500, 1000))
            for theme, strip in [
                ("apricot", 102),
                ("apricot", 128),
                ("meadow", 111),
                ("meadow", 127),
                ("mosaic", 128),
                ("mosaic", 134),
                ("slate", 131),
                ("ember", 131),
            ]
        ),
    ],
)
def test_whole_tiles_can_be_wider_than_tall(theme, strip, size):
    scene = random_scene(400 + strip, theme=theme, cell=48, tentative=False, min_turn=8)
    img, _ = render_view(
        scene, ViewSpec(size, zoom=1.6, center=(0.5, 0.45), rack_height=strip / size[1])
    )
    _, loop = watch(scanned(theme), [img] * 12)
    assert len(loop.last_reading.rack) == 7 and not loop.last_reading.rack_covered
    assert "covered" not in loop.snapshot.notice
    assert sum(loop.snapshot.rack.values()) + sum(t[0] == "rack" for t in loop.snapshot.unsure) == 7


def test_a_lifted_n_keeps_its_place():
    import cv2

    clean, at = places()
    reader = new_reader()
    reader.read(clean)
    x, y, w, h = at[1]
    tile = cv2.resize(clean[y - 4 : y + 108, x - 3 : x + 104], None, fx=1.08, fy=1.08)
    top, left = y + 52 - tile.shape[0] // 2, x + 50 - tile.shape[1] // 2
    clean[top : top + tile.shape[0], left : left + tile.shape[1]] = tile
    reading = reader.read(clean)
    assert rack_of(reading) == "ANJAIKW" and not reading.rack_covered


def test_letters_beside_the_rack_are_still_readable():
    rng = random.Random("ember-360")
    center = (rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7))
    scene = random_scene(360, theme="ember", cell=48, tentative=False, min_turn=8)
    scene.rack = ["R", "G", None, "A", "P", None, "I"]
    img, labels = render_view(
        scene, ViewSpec((960, 640), zoom=1.5, center=center, rack_height=0.105)
    )
    from test_vision_perf_equivalence import auto_calibration

    from tilelens.vision.autoread import ViewReader

    reader = ViewReader(copy.deepcopy(auto_calibration("ember")), scanned("ember").profile)
    reading = reader.read(img)
    for r, letter in enumerate("EN", 8):
        assert labels["view"]["visible"][r][2]
        assert reading.cells[r][2].letter == letter and not reading.cells[r][2].uncertain


@pytest.mark.parametrize("margin", [4, 9, 20])
def test_the_mask_follows_each_edge_of_the_backing(margin):
    from tilelens.vision.autoread import _covered_by
    from tilelens.vision.grid import Grid

    img = np.zeros((180, 640, 3), np.uint8)
    img[40 : 100 + 2 * margin, 20 : 500 + 2 * margin] = 120
    tiles = [(20 + margin + i * 70, 40 + margin, 60, 60) for i in range(7)]
    for x, y, w, h in tiles:
        img[y : y + h, x : x + w] = 220
    grid = Grid(0, 0, 1, 1, 180, 640)
    mask = _covered_by(img, grid, 180, 640, tiles)
    assert np.array_equal(mask, img[:, :, 0] != 0)


@pytest.mark.parametrize("theme", ["slate", "apricot", "meadow", "ember"])
def test_a_small_drawn_tile_loses_one_edge(theme):
    img, slots = drawn(theme, 5, range(7), (960, 640))
    reader = scanned(theme)
    first = reader.read(img)
    for side in ("left", "right", "top", "bottom"):
        for share in (0.05, 0.5, 0.95):
            rack = reader._read_rack(covered(img, slots[3], side, share), first.view)
            assert len(rack) == 6 and reader.last_rack_covered == 1, (side, share)


def test_a_line_in_an_empty_slot_has_no_rounded_corners():
    clean, at = places()
    reader = new_reader()
    reader.read(clean)
    img = gameui.screen(taken=[3], bag_at=None)
    x, y, w, h = at[3]
    for thickness in (3, 5, 10, 20):
        img[y : y + thickness, x : x + w] = clean[y + h // 2, x + 8]
        reading = reader.read(img)
        assert rack_of(reading) == "ANJIKW" and not reading.rack_covered


def test_a_cover_can_change_a_corner_without_shortening_the_tile():
    clean, at = places()
    x, y, w, h = at[1]
    for color in (60, clean[y + h // 2, x + 8]):
        img = clean.copy()
        img[y : y + 25, x : x + 25] = color
        reading = new_reader().read(img)
        assert rack_of(reading) == "AJAIKW" and reading.rack_covered == 1


@pytest.mark.parametrize("count", [2, 3])
def test_a_strip_across_several_tiles_leaves_the_rest_alone(count):
    img, at = places()
    x, y, w, h = at[1]
    img[y - 20 : y + 5, x - 4 : at[count][0] + w + 4] = 60
    reading = new_reader().read(img)
    assert len(reading.rack) == 7 - count and reading.rack_covered == count


def test_opposite_edges_leave_no_clear_letter():
    clean, at = places()
    img = covered(covered(clean, at[1], "left", 0.05), at[1], "right", 0.05)
    assert rack_of(new_reader().read(img)) == "AJAIKW"


@pytest.mark.parametrize(
    "theme,strip,size,expected",
    [
        ("apricot", 26, (1100, 800), 7),
        ("slate", 116, (1500, 1000), 3),
        ("ember", 116, (1500, 1000), 3),
        ("harbor", 125, (1500, 1000), 5),
        ("meadow", 28, (1280, 720), 7),
        *(("harbor", 29, size, 7) for size in [(1280, 720), (960, 640), (1100, 800)]),
        ("mosaic", 30, (1280, 720), 7),
    ],
)
def test_the_rack_keeps_only_its_own_tiles(theme, strip, size, expected):
    scene = random_scene(400 + strip, theme=theme, cell=48, tentative=False, min_turn=8)
    img, labels = render_view(
        scene, ViewSpec(size, zoom=1.6, center=(0.5, 0.45), rack_height=strip / size[1])
    )
    assert sum(t is not None for t in labels["rack"]) == expected
    reading = scanned(theme).read(img)
    assert len(reading.rack) == expected and not reading.rack_covered


def test_tile_coloured_cover_cannot_make_a_blank():
    clean, at = places()
    x, y, w, h = at[1]
    clean[y : y + 80, x : x + w] = clean[y + h // 2, x + 8]
    reading = new_reader().read(clean)
    assert rack_of(reading) == "AJAIKW" and reading.rack_covered == 1


@pytest.mark.parametrize("slot", [0, 2, 5])
@pytest.mark.parametrize("side", ["top", "right"])
def test_a_cut_sign_is_still_no_rack_tile(slot, side):
    from test_not_a_tile import rack_screen

    from tilelens.vision.autoread import ViewReader

    img = rack_screen(slot=slot)
    reader = new_reader()
    first = reader.read(img)
    reader.learn(img, first, {}, {slot: ""})
    for share in (0.1, 0.35):
        for cut in (slot, slot + 1):
            frame = covered(img, first.rack[cut].rect, side, share)
            for look in (reader, ViewReader(copy.deepcopy(reader.cal), reader.profile)):
                reading = look.read(frame)
                assert reading.rack_covered == int(cut != slot), (share, cut)
        real = covered(gameui.screen(bag_at=None), first.rack[slot].rect, side, share)
        assert reader.read(real).rack_covered == 1


@pytest.mark.parametrize("gap,under", [(2, -20), (2, -45), (2, -90), (5, -20), (5, -90)])
def test_a_sign_returning_from_under_the_rack_keeps_its_answer(gap, under):
    from test_not_a_tile import ODD, Game, on_board

    game = Game(new_reader())

    def frame(distance, sign=True):
        down = round(gameui.RACK_AT[1] - distance - 642.7)
        return gameui.screen(bag_at=None, down=down, world=on_board(ODD) if sign else None)

    def settle(img):
        game.show(img, 6)
        game.now += 17
        return game.show(img, 8)

    start = round(gameui.RACK_AT[1] - gameui.TOP - 642.7)
    game.show(frame(start, False))
    for distance in range(start, gap, -150):
        game.show(frame(distance, False), 2)
    game.show(frame(gap, False), 4)
    sign = frame(gap)
    assert settle(sign) == [("cell", ODD)]
    assert game.loop.confirm_tile("cell", ODD, "")
    assert not settle(sign)
    game.show(sign, 2)
    hidden = frame(under)
    settle(hidden)
    game.show(hidden, 2)
    assert not settle(sign)
    assert game.at(ODD) is None


@pytest.mark.parametrize("theme,col", [("meadow", 12), ("ember", 8), ("apricot", 8)])
def test_a_tile_reaching_the_top_of_the_rack_stays_hidden(theme, col):
    scene = random_scene(23, theme=theme, cell=48, tentative=False, min_turn=8)
    img, labels = render_view(scene, random_view(random.Random(23), (1500, 1000)))
    assert not labels["view"]["visible"][7][col]
    assert scanned(theme).read(img).cells[7][col].state == UNSEEN


def test_a_tile_reaching_the_left_of_the_rack_stays_hidden():
    scene = random_scene(10, theme="apricot", cell=48, tentative=False, min_turn=8)
    img, labels = render_view(scene, random_view(random.Random(10), (960, 640)))
    assert not labels["view"]["visible"][8][1]
    assert scanned("apricot").read(img).cells[8][1].state == UNSEEN


@pytest.mark.parametrize("theme,frame", [("ember", 2), ("meadow", 3)])
def test_the_rack_backing_stays_in_place_during_a_pan(theme, frame):
    from tilelens.vision.autoread import _rack_bounds

    scene = random_scene(31, theme=theme, cell=40, tentative=False)
    center = 0.3 + 0.08 * frame
    img, _ = render_view(scene, ViewSpec(zoom=1.8, center=(center, center)))
    rects = [tile.rect for tile in scanned(theme).read(img).rack]
    assert _rack_bounds(img, rects)[2:4] == (557, 627)
