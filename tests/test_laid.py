"""Which squares show a tile that the player laid in this turn, in the look of the rack."""

import random
from pathlib import Path

import cv2
import gameui
import numpy as np
import pytest

from tilelens.rules.profile import BLANK, load_profile
from tilelens.synth.lively import LivelyGame
from tilelens.synth.render import _rounded, layout
from tilelens.synth.scenes import random_scene
from tilelens.synth.views import ViewSpec, render_view, with_appearance
from tilelens.vision.autoread import Calibration, ViewReader, calibrate_auto
from tilelens.vision.cells import SOLID, find_tile_blobs
from tilelens.vision.recognizer import UNSEEN, CellRead

FIXTURES = Path(__file__).parent / "fixtures" / "discord"
RACKS = {p.stem[5:].upper(): p for p in sorted(FIXTURES.glob("rack-*.png"))}


def new_reader():
    profile = load_profile(FIXTURES / "growing-profile.toml")
    return ViewReader(Calibration.load(FIXTURES / "calibration.json"), profile)


@pytest.fixture(scope="module")
def real():
    reader, img = new_reader(), cv2.imread(str(FIXTURES / "board-grown.png"))
    return reader, img, reader.read(img)


def in_view(reading):
    return [
        (r, c)
        for r, row in enumerate(reading.cells)
        for c, cell in enumerate(row)
        if cell.state != UNSEEN
    ]


def lay(img, grid, square, tile, size=1.0, lift=0.07):
    x, y = grid.cell_center(*square)
    side = round(size * grid.pitch_x)
    x0, y0 = round(x - side / 2), round(y - side / 2 - lift * grid.pitch_y)
    img[y0 : y0 + side, x0 : x0 + side] = cv2.resize(
        tile, (side, side), interpolation=cv2.INTER_AREA
    )


def test_the_real_board_shows_no_laid_tile(real):
    reader, img, reading = real
    squares = in_view(reading)
    assert len(squares) > 500 and reader.laid(img, reading, squares) == {}
    assert reader.strays(img, reading) == []


@pytest.mark.parametrize("scale", [1.0, 0.5])
@pytest.mark.parametrize("letters", RACKS)
def test_real_rack_tiles_on_the_real_board_are_found(real, letters, scale):
    reader, img, reading = real
    strip = cv2.imread(str(RACKS[letters]))
    h, w = strip.shape[:2]
    blobs = find_tile_blobs(strip, (0, 0, w, h), reader.rack_lab, 22.0, (60, 300))
    blobs = [b for b in blobs if b.fill >= SOLID]
    assert len(blobs) == 7
    grid = reading.grid
    empty = [
        (r, c)
        for r, c in in_view(reading)
        if reading.cells[r][c] == CellRead() and grid.cell_rect(r, c)[1] > grid.pitch_y
    ]
    img = img.copy()
    squares = random.Random(letters).sample(empty, 7)
    for blob, square in zip(blobs, squares, strict=True):
        x, y, bw, bh = blob.rect
        lay(img, grid, square, strip[y : y + bh, x : x + bw])
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        reader = ViewReader(reader.cal, reader.profile)
    now = reader.read(img)
    # a large board repeats, so a smaller picture can get other numbers
    dr = round((now.grid.y0 / scale - grid.y0) / grid.pitch_y)
    dc = round((now.grid.x0 / scale - grid.x0) / grid.pitch_x)
    squares = [(r - dr, c - dc) for r, c in squares]
    asked = {(r - dr, c - dc) for r, c in in_view(reading)}
    found = reader.laid(img, now, asked)
    assert set(found) == set(squares)
    read = [found[square] for square in squares]
    assert all(a in ("", b) for a, b in zip(read, letters, strict=True)), read
    assert sum(map(bool, read)) >= 4


# in the lively game

NOW = 50.0


class Shown:
    def __init__(self, theme, cell, points=1, seed=3):
        self.game = LivelyGame(seed=seed, theme=theme, cell=cell, clock=lambda: NOW)
        self.game.rack = list("AEIRTSN")
        self.game.says = ""
        self.points = points
        profile = with_appearance(self.game.profile, theme)
        img = self.picture()
        self.reader = ViewReader(calibrate_auto(img, profile, "AEIRTSN"), profile)
        self.squares = [(r, c) for r in range(self.game.board.height) for c in range(13)]
        self.free = [sq for sq in self.squares if not self.game.board.occupied(*sq)]
        # in a game whose played tiles look like rack tiles, read() names those
        self.asked = self.squares if theme == "apricot" else self.free

    def picture(self):
        img = self.game.frame()
        if self.points == 1:
            return img
        return cv2.resize(img, None, fx=self.points, fy=self.points, interpolation=cv2.INTER_CUBIC)

    def laid(self, img=None):
        img = self.picture() if img is None else img
        reading = self.reader.read(img)
        assert reading.visible
        return self.reader.laid(img, reading, self.asked)

    def kinds(self):
        """One free square of each kind, in the upper part."""
        profile, out = self.game.profile, {}
        for r, c in self.free:
            premium = profile.premium_at(r, c)
            if r < 10:
                out.setdefault(premium and premium.name, (r, c))
        return out


LOOKS = [("apricot", 36, 1), ("apricot", 60, 2), ("meadow", 36, 2), ("meadow", 60, 1)]


@pytest.mark.parametrize(("theme", "cell", "points"), LOOKS)
def test_a_laid_tile_is_seen_on_each_kind_of_square(theme, cell, points):
    shown = Shown(theme, cell, points)
    kinds = shown.kinds()
    assert len(kinds) >= 5
    letters = iter("AEIRTSN")
    shown.game.tentative = {sq: (next(letters), False) for sq in kinds.values()}
    shown.game.pointer = tuple(v + 5 for v in shown.game.geometry.cell_rect(*kinds[None])[:2])
    assert shown.game.laid_rect(kinds[None])[2] > cell  # the one under the pointer is larger
    found = shown.laid()
    assert found == {sq: letter for sq, (letter, _) in shown.game.tentative.items()}


@pytest.mark.parametrize(("theme", "cell", "points"), LOOKS)
def test_the_tile_in_the_hand_is_seen_on_the_square_that_gets_it(theme, cell, points):
    shown = Shown(theme, cell, points)
    game = shown.game
    x, y, w, h = game.geometry.rack_slots[0]
    game.press(x + w / 2, y + h / 2)
    for square in shown.kinds().values():
        x, y, w, h = game.geometry.cell_rect(*square)
        game.pointer = game.held_at = (x + 0.6 * w, y + 0.4 * h)
        assert game.target() == square and set(shown.laid()) == {square}
        game.pointer = game.held_at = (x - 0.1 * w, y + 0.5 * h)
        assert square not in shown.laid()


@pytest.mark.parametrize(("theme", "cell", "points"), LOOKS)
def test_effects_and_played_tiles_are_no_laid_tiles(theme, cell, points):
    shown = Shown(theme, cell, points)
    game = shown.game
    tiles = {(t.row, t.col) for t in game.board.tiles()}
    game.outlined = tiles | set(shown.free[::3])
    for age in (0.0, 0.2, 0.5, 0.9):
        game._judged_at = NOW - age
        game._landed = dict.fromkeys(shown.free[::4], NOW - age / 2)
        assert not shown.laid(), age


@pytest.mark.parametrize(("theme", "cell", "points"), LOOKS)
def test_the_speech_bubble_is_no_laid_tile(theme, cell, points):
    shown = Shown(theme, cell, points)
    for text in ("It's your turn!", "Invalid Placement", "Invalid Word"):
        shown.game.says = text
        assert not shown.laid(), text


@pytest.mark.parametrize(("theme", "cell", "points"), LOOKS)
def test_a_dark_ghost_tile_and_the_violet_line_are_no_laid_tiles(theme, cell, points):
    shown = Shown(theme, cell, points)
    img = shown.picture()
    geo = layout(shown.game.profile, cell).scaled(points)
    for i, square in enumerate(shown.kinds().values()):
        x, y, w, h = geo.cell_rect(*square)
        if i % 2:
            _rounded(img, (x, y, w, h), w // 5, (45, 33, 30))
            cv2.circle(img, (x + w // 2, y + h // 2), w // 5, (255, 255, 255), w // 12)
        else:
            _rounded(img, (x, y, w, h), w // 5, (220, 60, 120), max(2, w // 16))
    assert not shown.laid(img)


@pytest.mark.parametrize("theme", ["apricot", "meadow"])
def test_a_blank_is_a_tile_without_a_letter_until_it_has_one(theme):
    shown = Shown(theme, 44)
    square = shown.free[30]
    shown.game.tentative = {square: ("", True)}
    assert shown.laid() == {square: BLANK}
    shown.game.tentative = {square: ("E", True)}
    assert shown.laid() == {square: "E"}


def test_the_last_tiles_of_the_rack_are_not_mistaken_for_a_row_on_the_board():
    shown = Shown("meadow", 44, seed=5)
    game, reader = shown.game, shown.reader
    img = shown.picture()
    size = img.shape[1], img.shape[0]
    reader.keep_rack(reader.read(img), size)
    slots = [rect[0] + rect[2] / 2 for rect in game.geometry.rack_slots]
    for left in ("AEIRTSN", "A..R..N", "A.....N", "...R...", "......."):
        game.rack = [None if ch == "." else ch for ch in left]
        rack = reader.read(shown.picture()).rack
        assert "".join(t.letter for t in rack) == left.replace(".", "")
        at = [x for x, ch in zip(slots, left, strict=True) if ch != "."]
        assert [t.rect[0] + t.rect[2] / 2 for t in rack] == pytest.approx(at, abs=3)
    reader.keep_rack(None)
    assert len(reader.read(shown.picture()).rack) > 3  # a word on the board has the same color


def on_a_desk(scene, zoom=1.4, center=(0.5, 0.5), at=(150, 260), size=1.0):
    """The game in a window on a larger display, and the middles of the places in its rack."""
    img, labels = render_view(scene, ViewSpec((1100, 800), zoom, center))
    img = cv2.resize(img, None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
    (h, w), (x, y) = img.shape[:2], at
    desk = np.full((1300, 1500, 3), 40, np.uint8)
    desk[y : y + h, x : x + w] = img
    slots = labels["view"]["rack_slots"]
    return desk, [(x + (a + c / 2) * size, y + (b + d / 2) * size) for a, b, c, d in slots]


@pytest.mark.parametrize(
    "then",
    [
        {"at": (150, 100)},
        {"at": (230, 420)},
        {"at": (150, 280)},
        {"center": (0.4, 0.62)},
        {"zoom": 1.8},
        {"at": (190, 300), "size": 0.85},
    ],
    ids=["window up", "window down", "window a little", "pan", "zoom", "smaller"],
)
def test_the_rack_is_found_when_the_game_moved(then):
    """The window moves with the rack, but the board also moves alone. Its tiles look the same."""
    scene = random_scene(1, theme="meadow", cell=48, tentative=False, min_turn=8)
    scene.rack = list("AEIRTSN")
    img, _ = on_a_desk(scene)
    profile = with_appearance(scene.profile, "meadow")
    reader = ViewReader(calibrate_auto(img, profile, "AEIRTSN"), profile)
    for left in ("...R...", "A....S.", "AE.RT.N", "AEIRTSN", "......."):
        scene.rack = list("AEIRTSN")
        img, _ = on_a_desk(scene)
        reader.keep_rack(None)
        reader.read(img)
        reader.keep_rack(reader.read(img), (img.shape[1], img.shape[0]))
        for letters in (left, "AEIRTSN", "......."):
            scene.rack = [None if ch == "." else ch for ch in letters]
            img, slots = on_a_desk(scene, **then)
            rack = reader.read(img).rack
            assert "".join(t.letter for t in rack) == letters.replace(".", ""), (left, letters)
            places = [at for at, ch in zip(slots, letters, strict=True) if ch != "."]
            for tile, place in zip(rack, places, strict=True):
                x, y, w, h = tile.rect
                assert (x + w / 2, y + h / 2) == pytest.approx(place, abs=4)


def kept_on_a_desk():
    """A reader that keeps the place of a rack, which lies over the board of a zoomed game."""
    scene = random_scene(1, theme="meadow", cell=48, tentative=False, min_turn=8)
    scene.rack = list("AEIRTSN")
    profile = with_appearance(scene.profile, "meadow")
    reader = ViewReader(calibrate_auto(on_a_desk(scene, 1.0)[0], profile, "AEIRTSN"), profile)

    def rack(**game):
        img, _ = on_a_desk(scene, **game)
        return "".join(t.letter for t in reader.read(img).rack)

    img, _ = on_a_desk(scene, 1.25, (0.5, 0.45))
    reader.read(img)
    reader.keep_rack(reader.read(img), (img.shape[1], img.shape[0]))
    return scene, rack


@pytest.mark.parametrize("by", [(4, 0), (8, 3), (10, 0), (0, 9), (-11, 6)])
def test_the_rack_over_the_board_is_whole_after_the_window_moved_a_little(by):
    _, rack = kept_on_a_desk()
    for _ in range(2):
        at = 150 + by[0], 260 + by[1]
        assert rack(zoom=1.25, center=(0.5, 0.45), at=at) == "AEIRTSN"


def test_the_rack_over_the_board_is_whole_after_small_moves_in_a_row():
    """The board is found with an error of some pixels, which can hide that the window moved."""
    _, rack = kept_on_a_desk()
    for x in range(158, 240, 8):
        assert rack(zoom=1.25, center=(0.5, 0.45), at=(x, 260)) == "AEIRTSN", x


def test_a_new_rack_is_whole_after_the_window_and_the_board_moved():
    """Each moved by its own way while no tile was in the rack."""
    scene, rack = kept_on_a_desk()
    letters, scene.rack = scene.rack, [None] * 7
    for game in ({"zoom": 1.4}, {"at": (200, 120)}, {"at": (200, 120), "zoom": 1.0}):
        assert rack(**game) == ""
    scene.rack = letters
    for _ in range(3):
        assert rack(at=(200, 120), zoom=1.0) == "AEIRTSN"


@pytest.mark.parametrize("kept", ["A....S.", "AE...S."])
def test_a_tile_level_with_the_rack_but_past_its_end_is_on_the_board(kept):
    shown = Shown("meadow", 44, seed=5)
    shown.reader.read(shown.picture())
    shown.game.rack = [None if ch == "." else ch for ch in kept]
    img = shown.picture()
    shown.reader.keep_rack(shown.reader.read(img), (img.shape[1], img.shape[0]))
    (x, y, w, h), *_, (before, *_), (last, *_) = shown.game.geometry.rack_slots
    tile = img[y : y + h, x : x + w].copy()
    shown.game.rack[1:] = [None] * 6
    img = shown.picture()
    past = 3 * last - 2 * before if kept[1] == "." else 2 * last - before
    img[y : y + h, past : past + w] = tile
    assert "".join(t.letter for t in shown.reader.read(img).rack) == "A"


def test_reading_is_the_same_after_a_look_for_laid_tiles():
    shown, other = Shown("apricot", 44), Shown("apricot", 44)
    for game in (shown.game, other.game):
        game.tentative = {game_sq: ("A", False) for game_sq in shown.free[20:23]}
    shown.laid()
    a, b = shown.reader.read(shown.picture()), other.reader.read(other.picture())
    assert a.cells == b.cells and a.rack == b.rack and np.array_equal(a.features, b.features)


# a tile that the player laid and that is not part of the play


@pytest.mark.parametrize("zoom", [1.0, 1.7])
def test_a_real_tile_beside_the_play_is_a_stray_and_the_bag_is_none(zoom):
    strip = gameui.load("rack-oanmorv.png")
    tile = strip[18:118, 24:123]
    view = {"zoom": zoom, "right": -500} if zoom > 1 else {}
    img = gameui.screen(taken=(0,), name="oanmorv", **view)
    reader = new_reader()
    reading = reader.read(img)
    assert len(reading.rack) == 6 and reader.strays(img, reading) == []
    empty = [sq for sq in in_view(reading) if reading.cells[sq[0]][sq[1]] == CellRead()]
    square = empty[len(empty) // 2]
    lay(img, reading.grid, square, tile)
    assert reader.strays(img, reader.read(img)) == [square]


def test_the_buttons_of_the_game_are_no_strays():
    shown = Shown("apricot", 44)
    game = shown.game
    game.rack[0] = None
    img = shown.picture()
    x, y, _, _ = game.geometry.cell_rect(5, 9)
    for down in (0, 10, 25):  # SWAP over the board, as when the player zooms in
        over = img.copy()
        cv2.rectangle(over, (x - 60, y + down), (x + 90, y + down + 40), (102, 142, 239), -1)
        cv2.putText(over, "SWAP", (x - 40, y + down + 33), 0, 1.1, (255, 255, 255), 4)
        reading = shown.reader.read(over)
        assert reading.visible and shown.reader.strays(over, reading) == []
    game.rack[1] = None
    game.tentative = {(5, 9): ("A", False), (5, 10): ("E", False)}
    img = shown.picture()
    assert shown.reader.strays(img, shown.reader.read(img)) == [(5, 9), (5, 10)]


def test_played_tiles_that_look_like_rack_tiles_are_no_strays():
    shown = Shown("harbor", 36)
    shown.game.rack[0] = None
    img = shown.picture()
    reading = shown.reader.read(img)
    assert len(reading.rack) == 6 and shown.reader.strays(img, reading) == []
