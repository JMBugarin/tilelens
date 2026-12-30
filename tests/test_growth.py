"""A board that grows: Letter League adds columns and rows as play nears an edge.

The profile describes the board it started with; `expand` gives room around it that repeats the
premium pattern. TileLens finds the board's real edges on screen, scans everything inside them,
and treats everything outside as wall.
"""

import copy
import random
import tomllib
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from conftest import TINY_RAW, make_profile
from test_start_round import VIOLET, with_star

from tilelens.capture.source import CallableSource
from tilelens.rules.board import WALL_CELL, Board, Tile
from tilelens.rules.lexicon import Lexicon
from tilelens.rules.profile import ProfileError, demo_profile, load_profile, parse_profile
from tilelens.solver.movegen import MoveGenerator
from tilelens.state.controller import LiveController, Status
from tilelens.state.memory import NAMED
from tilelens.state.position import position_id
from tilelens.state.worker import InlineSolver
from tilelens.synth.scenes import random_scene
from tilelens.synth.themes import THEMES
from tilelens.synth.views import ViewSpec, random_view, render_view, with_appearance
from tilelens.vision.autoread import ViewReader
from tilelens.vision.lexfix import drop_isolated
from tilelens.vision.locate import BoardHint, BoardNotFound, _register, locate_board
from tilelens.vision.recognizer import Calibration

FIXTURES = Path(__file__).parent / "fixtures" / "discord"


def grown_raw(**board):
    raw = copy.deepcopy(TINY_RAW)
    raw["board"]["expand"] = 6
    raw["board"]["period"] = [3, 3]
    raw["board"]["layout"] = [
        "d..d..d",
        ".D..D..",
        "..t..t.",
        "d..*..d",
        ".D..D..",
        "..t..t.",
        "d..d..d",
    ]
    raw["board"].update(board)
    return raw


def test_the_profile_repeats_its_pattern_into_the_room_around_the_board():
    p = parse_profile(grown_raw())
    assert (p.width, p.height) == (7 + 12, 7 + 12) and p.core == (7, 7) and p.expand == 6
    assert p.start_squares == ((9, 9),)
    # inside the core nothing changed; outside, the same premiums repeat with the period
    assert p.layout_chars[6][6:13] == "d..d..d" and p.layout_chars[9][9] == "*"
    for r in range(p.height):
        for c in range(p.width):
            rr, cc = r - 6, c - 6
            if 0 <= rr < 7 and 0 <= cc < 7:
                continue
            assert p.layout[r][c] == p.layout[(r - 6) % 3 + 6][(c - 6) % 3 + 6]
    # room for growth does not change how the game looks, so a calibration stays valid
    plain = parse_profile({**grown_raw(), "board": {**grown_raw()["board"], "expand": 0}})
    assert p.fingerprint() == plain.fingerprint()


def test_a_layout_that_does_not_repeat_is_rejected_with_the_square():
    raw = grown_raw()
    raw["board"]["layout"][0] = "d..d.td"
    with pytest.raises(ProfileError) as err:
        parse_profile(raw)
    assert "breaks the 3x3 period" in str(err.value)


def test_growing_needs_a_period():
    raw = grown_raw()
    del raw["board"]["period"]
    with pytest.raises(ProfileError):
        parse_profile(raw)


def test_squares_outside_the_real_board_are_walls():
    board = Board.from_rows(["." * 8 for _ in range(8)]).with_bounds((1, 1, 6, 6))
    assert board.get(0, 0) == WALL_CELL and board.get(1, 1) is None
    assert not board.in_bounds(0, 3) and board.in_bounds(3, 3)
    assert board.transpose().bounds == (1, 1, 6, 6)
    assert board != Board.from_rows(["." * 8 for _ in range(8)])
    assert Board.from_rows(["." * 8 for _ in range(8)]).with_bounds((1, 1, 6, 6)) == board
    assert not board.has_unknown()  # being outside the board is not being unseen


def test_no_move_leaves_the_real_board():
    profile = make_profile()
    words = Lexicon.from_words(["AT", "TA", "TAT", "TATA", "ATT", "AA"])
    gen = MoveGenerator(profile, words, use_cache=False)
    rows = ["." * 7 for _ in range(7)]
    rows[3] = "..TA..."
    board = Board.from_rows(rows).with_bounds((2, 1, 4, 5))
    moves = gen.all_moves(board, Counter("ATTA"))
    assert moves
    for key in moves:
        assert all(2 <= t.row <= 4 and 1 <= t.col <= 5 for t in key)
    unbounded = gen.all_moves(Board.from_rows(rows), Counter("ATTA"))
    assert len(unbounded) > len(moves)
    first = gen.solve(Board(7, 7).with_bounds((2, 2, 4, 4)), Counter("TAT")).moves
    assert first and all(2 <= t.row <= 4 and 2 <= t.col <= 4 for m in first for t in m.tiles)


def test_the_bounds_are_part_of_the_position():
    profile = make_profile()
    a = Board.from_rows(["." * 7 for _ in range(7)])
    assert position_id(a, Counter("A"), profile, "v") != position_id(
        a.with_bounds((1, 1, 5, 5)), Counter("A"), profile, "v"
    )


@pytest.fixture(scope="module")
def grown_profile():
    return load_profile(FIXTURES / "growing-profile.toml")


def test_the_screenshot_board_is_30_columns_wide_not_27(grown_profile):
    img = cv2.imread(str(FIXTURES / "board-grown.png"))
    view = locate_board(img, grown_profile)
    rows, cols = np.nonzero(view.visible)
    r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
    assert (r1 - r0 + 1, c1 - c0 + 1) == (19, 30)  # three columns more than the profile's 27
    assert view.visible.sum() == 19 * 30
    assert view.match_rate > 0.9 and view.margin > 0.25
    # the board starts at the core's own left edge, and its left, right and bottom are walls
    assert c0 == grown_profile.expand
    assert view.extent[1] == c0 and view.extent[3] == c1 and view.extent[2] == r1
    # every square in the three added columns is in view, so they are scanned
    assert view.visible[r0 + 3 : r1 + 1, c1 - 2 : c1 + 1].all()


def test_a_covered_line_is_not_taken_for_the_edge_of_the_board(grown_profile):
    """Only a line of plain background beyond the squares is an edge; a panel over the board's
    top rows leaves the top open instead of cutting the board short."""
    img = cv2.imread(str(FIXTURES / "board-grown.png"))
    view = locate_board(img, grown_profile)
    assert view.extent[0] == 0


def test_alignment_is_stable_frame_after_frame(grown_profile):
    """A board that is found must stay found: no locating again on every frame."""
    img = cv2.imread(str(FIXTURES / "board-grown.png"))
    reader = ViewReader(Calibration.load(FIXTURES / "calibration.json"), grown_profile)
    for _ in range(4):
        reader.read(img)
    assert reader.locates == 1 and reader.is_aligned(img)


def test_tiles_are_found_on_the_grown_board_and_nothing_outside_it(grown_profile):
    img = cv2.imread(str(FIXTURES / "board-grown.png"))
    reader = ViewReader(Calibration.load(FIXTURES / "calibration.json"), grown_profile)
    reading = reader.read(img)
    drop_isolated(reading)  # a lone tile-like shape (the timer's button) is not a tile
    board = reading.placed()
    rows = {}
    for t in board.tiles():
        rows.setdefault(t.row, []).append(t)
    words = [
        "".join(t.letter for t in sorted(ts, key=lambda t: t.col)) for _, ts in sorted(rows.items())
    ]
    assert words == ["FACIA", "DENIED", "UNROUGH"]
    assert board.bounds == reading.bounds
    start = grown_profile.start_squares[0]
    assert board.letter(*start) == "C" or board.letter(start[0], start[1]) is None
    far = [
        (r, c)
        for r in range(grown_profile.height)
        for c in range(grown_profile.width)
        if not board.inside(r, c)
    ]
    assert far and all(board.get(r, c) == WALL_CELL for r, c in far[:50])


def test_a_play_in_the_new_columns_is_possible(grown_profile):
    img = cv2.imread(str(FIXTURES / "board-grown.png"))
    reader = ViewReader(Calibration.load(FIXTURES / "calibration.json"), grown_profile)
    reading = reader.read(img)
    drop_isolated(reading)
    board = reading.placed()
    c1 = board.bounds[3]
    assert c1 - grown_profile.expand + 1 == 30
    # a long word along the UNROUGH row runs past the 27th column into the added ones
    words = Lexicon.from_words(["UNROUGHAAAAAA", "AA"])
    gen = MoveGenerator(grown_profile, words, use_cache=False)
    moves = gen.all_moves(board, Counter("AAAAAA"))
    reach = max((t.col for key in moves for t in key), default=0)
    assert reach - grown_profile.expand >= 27, "plays can use the columns the board grew"
    assert all(board.inside(t.row, t.col) for key in moves for t in key)
    # without growth room the same play is impossible
    short = board.with_bounds(
        (board.bounds[0], board.bounds[1], board.bounds[2], grown_profile.expand + 26)
    )
    assert not any(
        t.col - grown_profile.expand >= 27
        for key in gen.all_moves(short, Counter("AAAAAA"))
        for t in key
    )


def test_the_profile_file_of_the_fixture_is_valid_toml():
    tomllib.loads((FIXTURES / "growing-profile.toml").read_text())
    assert Tile(0, 0, "A")


BACKGROUND_BGR = (178, 214, 242)  # the peach around the board in the screenshot


def without_new_columns(img):
    """The screenshot as it looked before the board grew: its last three columns not there."""
    out = img.copy()
    out[75:1060, 1634:1796] = BACKGROUND_BGR
    return out


def test_the_board_growing_during_play_is_picked_up_without_losing_alignment(
    grown_profile, monkeypatch
):
    import tilelens.vision.autoread as autoread

    monkeypatch.setattr(autoread, "EXTENT_EVERY", 0.0)
    after = cv2.imread(str(FIXTURES / "board-grown.png"))
    before = without_new_columns(after)
    reader = ViewReader(Calibration.load(FIXTURES / "calibration.json"), grown_profile)
    first = reader.read(before)
    cols = np.nonzero(first.view.visible.any(axis=0))[0]
    assert cols.max() - cols.min() + 1 == 27
    assert first.view.visible.sum() == 19 * 27
    locates = reader.locates
    for _ in range(3):
        grown = reader.read(after)
    cols = np.nonzero(grown.view.visible.any(axis=0))[0]
    assert cols.max() - cols.min() + 1 == 30 and grown.view.visible.sum() == 19 * 30
    assert reader.locates == locates, "the board was not found again, only measured again"
    assert grown.bounds[3] - grown.bounds[1] + 1 == 30
    tiles = lambda r: {(t.row, t.col): t.letter for t in r.placed().tiles()}  # noqa: E731
    assert tiles(first).items() <= tiles(grown).items(), "tiles keep their squares"


def live(profile):
    """A loop with the real calibration, the frames that it sees, and its clock."""
    words = Lexicon.from_words(
        ["GO", "NO", "ON", "HO", "OH", "UH", "AT", "TA", "IN", "KIN", "WAIF"]
    )
    frames, clock = SimpleNamespace(frame=None), [0.0]
    ctrl = LiveController(
        CallableSource(lambda: frames.frame),
        ViewReader(Calibration.load(FIXTURES / "calibration.json"), profile),
        InlineSolver(MoveGenerator(profile, words, use_cache=False)),
        profile,
        words.version,
        clock=lambda: clock[0],
        stable_frames=2,
        lexicon=words,
    )
    return ctrl, frames, clock


def test_growth_is_noticed_by_the_live_loop(grown_profile, monkeypatch):
    import tilelens.vision.autoread as autoread

    monkeypatch.setattr(autoread, "EXTENT_EVERY", 0.0)
    after = cv2.imread(str(FIXTURES / "board-grown.png"))
    before = without_new_columns(after)

    ctrl, src, clock = live(grown_profile)
    reader = ctrl.recognizer
    seen = []
    for frame in [before] * 4 + [after] * 6:
        src.frame = frame
        clock[0] += 0.1
        ctrl.tick()
        seen.append((ctrl.snapshot.status, ctrl.snapshot.board and ctrl.snapshot.board.bounds))
    widths = {b[3] - b[1] + 1 for _, b in seen if b}
    assert 27 in widths and 30 in widths, widths
    assert reader.locates == 1
    assert not any(s == Status.NOT_VISIBLE for s, _ in seen)


def side_window(img, side, share, color=(40, 40, 40)):
    """The screenshot with a flat window over one side."""
    out = img.copy()
    h, w = img.shape[:2]
    x, y = round(share * w), round(share * h)
    area = {
        "left": np.s_[:, :x],
        "right": np.s_[:, w - x :],
        "top": np.s_[:y],
        "bottom": np.s_[h - y :],
    }[side]
    out[area] = color
    return out


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
@pytest.mark.parametrize("share", [0.3, 0.35, 0.4, 0.45])
def test_the_side_of_a_window_is_not_the_edge_of_the_board(grown_profile, monkeypatch, side, share):
    import tilelens.vision.autoread as autoread

    monkeypatch.setattr(autoread, "EXTENT_EVERY", 0.0)
    img = cv2.imread(str(FIXTURES / "board-grown.png"))
    reader = ViewReader(Calibration.load(FIXTURES / "calibration.json"), grown_profile)
    free = reader.read(img)
    for color in ((40, 40, 40), (255, 255, 255), BACKGROUND_BGR):
        for _ in range(3):
            covered = reader.read(side_window(img, side, share, color))
        assert covered.bounds == free.bounds
        assert covered.view.visible_count < free.view.visible_count
    again = reader.read(img)
    assert again.bounds == free.bounds and (again.view.visible == free.view.visible).all()


def with_rack(board):
    """This picture with a rack below it."""
    rack = cv2.imread(str(FIXTURES / "rack-anjaikw.png"))
    below = np.full((160, board.shape[1], 3), BACKGROUND_BGR, np.uint8)
    below[10 : 10 + rack.shape[0], 500 : 500 + rack.shape[1]] = rack
    return np.vstack([board, below])


OVER = [("left", 0.3), ("left", 0.45), ("right", 0.3), ("right", 0.45), ("top", 0.3), ("top", 0.45),
        ("top", 0.57), ("bottom", 0.3), ("bottom", 0.57)]  # fmt: skip


@pytest.mark.parametrize("side,share", OVER)
def test_a_window_over_one_side_does_not_change_the_position(
    grown_profile, monkeypatch, side, share
):
    """The board under it is remembered, so the plays stay as they are."""
    import tilelens.vision.autoread as autoread

    monkeypatch.setattr(autoread, "EXTENT_EVERY", 0.0)
    img = cv2.imread(str(FIXTURES / "board-grown.png"))[:1210]
    ctrl, frames, clock = live(grown_profile)
    shown = []
    for board in (img, side_window(img, side, share), img):
        frames.frame = with_rack(board)
        for _ in range(30):
            clock[0] += 0.1
            ctrl.tick()
        shown.append(ctrl.snapshot)
    first = shown[0]
    assert "".join(t.letter for t in first.board.tiles()) == "FACIADENIEDUNROUGH"
    assert first.status == Status.READY and first.result.moves
    for snap in shown[1:]:
        assert snap.status == Status.READY and snap.board == first.board
        assert snap.result.moves == first.result.moves


def test_a_window_with_the_board_on_both_sides_is_not_an_edge(grown_profile):
    img = cv2.imread(str(FIXTURES / "board-grown.png"))
    grid = locate_board(img, grown_profile).grid
    for first in range(14, 19):
        for last in range(first + 5, 26):
            out = img.copy()
            out[:, round(grid.cell_rect(12, first)[0]) : round(grid.cell_rect(12, last)[0])] = 40
            top, left, bottom, right = locate_board(out, grown_profile).extent
            assert left <= 12 and right >= 41, (first, last)


def test_tiles_beside_the_board_are_not_its_background(grown_profile, grown):
    grid, img = grown
    tile = real_tiles(grid, img)[0]
    full = img.copy()
    for r in range(12, 17):
        for c in range(12, 42):
            put(full, grid, (r, c), tile)
    assert locate_board(full, grown_profile).extent == (0, 12, 30, 41)
    # the screen around the board has the average color of a tile, and the last column is full
    (x0, y0, _, _), (x1, y1, w, h) = grid.cell_rect(12, 12), grid.cell_rect(30, 41)
    around = np.empty_like(img)
    around[:] = tile.mean((0, 1))
    around[y0 : y1 + h, x0 : x1 + w] = img[y0 : y1 + h, x0 : x1 + w]
    for r in range(12, 31):
        put(around, grid, (r, 41), tile)
    assert locate_board(around, grown_profile).extent[3] >= 41


def test_a_new_game_has_the_edges_of_its_own_board(grown_profile, monkeypatch):
    """In one view a board only grows. The next game starts with a small one again."""
    import tilelens.vision.autoread as autoread

    monkeypatch.setattr(autoread, "EXTENT_EVERY", 0.0)
    grown = cv2.imread(str(FIXTURES / "board-grown.png"))
    small = without_new_columns(grown)
    reader = ViewReader(Calibration.load(FIXTURES / "calibration.json"), grown_profile)
    widths = []
    for img in (small, grown, small):
        bounds = reader.read(img).bounds
        widths.append(bounds[3] - bounds[1] + 1)
    assert widths == [27, 30, 30]
    reader.new_game()
    bounds = reader.read(small).bounds
    assert bounds[3] - bounds[1] + 1 == 27


CROPS = {  # first and last row and column of a zoomed view
    "a": (16, 14, 24, 31),
    "b": (15, 20, 23, 31),
    "c": (20, 16, 27, 25),
    "d": (18, 25, 26, 35),
    "e": (16, 14, 26, 25),
}


def real_tiles(grid, img):
    """The first two words of the screenshot, tile by tile."""
    squares = [(21, c) for c in range(23, 28)] + [(22, c) for c in range(26, 32)]
    return [img[y : y + h, x : x + w] for x, y, w, h in (grid.cell_rect(*sq) for sq in squares)]


def put(img, grid, square, tile):
    x, y, w, h = grid.cell_rect(*square)
    img[y : y + h, x : x + w] = tile


def with_tiles(grid, img, share, seed):
    """The screenshot with a real tile on this share of its squares."""
    rng = random.Random(seed)
    tiles = real_tiles(grid, img)
    out = img.copy()
    for r in range(14, 31):
        for c in range(12, 42):
            if rng.random() < share:
                put(out, grid, (r, c), rng.choice(tiles))
    return out


def packed(grid, img, share, crop, seed):
    """A part of that."""
    r0, c0, r1, c1 = CROPS[crop]
    (x0, y0, _, _), (x1, y1, _, _) = grid.cell_rect(r0, c0), grid.cell_rect(r1 + 1, c1 + 1)
    return with_tiles(grid, img, share, seed)[y0:y1, x0:x1]


def window_around(grid, img, r0, c0, rows, cols):
    """A window that leaves only these squares in view."""
    out = np.full_like(img, 40)
    (x0, y0, _, _), (x1, y1, _, _) = grid.cell_rect(r0, c0), grid.cell_rect(r0 + rows, c0 + cols)
    out[y0:y1, x0:x1] = img[y0:y1, x0:x1]
    return out


@pytest.fixture(scope="module")
def grown(grown_profile):
    img = cv2.imread(str(FIXTURES / "board-grown.png"))
    return locate_board(img, grown_profile).grid, img


PACKED = [(0.5, "d", 32), (0.5, "d", 92), (0.7, "a", 87), (0.7, "a", 91), (0.7, "b", 68),
          (0.7, "d", 99), (0.7, "e", 11), (0.7, "e", 40)]  # fmt: skip


@pytest.mark.parametrize("share,crop,seed", PACKED)
def test_a_side_full_of_tiles_is_not_the_background(grown_profile, grown, share, crop, seed):
    """Many tiles have much the same average color. That is not the empty screen beyond the
    board."""
    view = locate_board(packed(*grown, share, crop, seed), grown_profile)
    left, top = round(-view.grid.x0 / view.grid.pitch_x), round(-view.grid.y0 / view.grid.pitch_y)
    r0, c0, r1, c1 = CROPS[crop]
    assert ((top - r0) % 12, (left - c0) % 12) == (0, 0)
    assert view.extent[0] <= top and view.extent[1] <= left
    assert view.extent[2] >= top + r1 - r0 and view.extent[3] >= left + c1 - c0


SIZES = [("a", 49), ("b", 19), ("c", 33), ("c", 48), ("d", 67), ("d", 93), ("e", 16)]


@pytest.mark.parametrize("crop,seed", SIZES)
def test_the_squares_have_the_size_that_the_grid_lines_show(grown_profile, grown, crop, seed):
    """In a small part of the board, squares a few percent off fit the pattern as well."""
    grid = locate_board(packed(*grown, 0.35, crop, seed), grown_profile).grid
    assert grid.pitch_x == pytest.approx(grown[0].pitch_x, rel=0.015)
    for start in (grid.x0, grid.y0):
        assert abs(start / grid.pitch_x - round(start / grid.pitch_x)) < 0.1


@pytest.mark.parametrize("crop,seed", [("a", 17), ("b", 5), ("c", 16), ("d", 94), ("e", 2)])
def test_a_chance_fit_of_a_few_squares_is_not_a_board(grown_profile, grown, crop, seed):
    with pytest.raises(BoardNotFound, match="too few board squares"):
        locate_board(packed(*grown, 0.7, crop, seed), grown_profile)


def same_squares(view, grid, squares, zoom=1.0, within=0.25):
    """Do these squares of the grid keep their row and column in the view?"""
    for r, c in squares:
        x, y, w, h = grid.cell_rect(r, c)
        now = view.grid
        row = (zoom * (y + h / 2) - now.y0) / now.pitch_y - 0.5
        col = (zoom * (x + w / 2) - now.x0) / now.pitch_x - 0.5
        if max(abs(row - r), abs(col - c)) > within:
            return False
    return True


# first row and column, rows and columns that a window leaves in view
OPENINGS = [(16, 32, 4, 8), (24, 24, 4, 7), (17, 36, 8, 4), (14, 38, 7, 4), (23, 30, 4, 8)]


@pytest.mark.parametrize("r0,c0,rows,cols", OPENINGS)
def test_a_window_over_most_of_the_board_does_not_move_it(grown_profile, grown, r0, c0, rows, cols):
    grid, img = grown
    reader = new_reader(grown_profile)
    before = reader.read(img)
    squares = [(r, c) for r in range(r0, r0 + rows) for c in range(c0, c0 + cols)]
    reading = reader.read(window_around(grid, img, r0, c0, rows, cols))
    assert reading.visible and same_squares(reader.view, before.grid, squares)
    letters = {sq: before.cells[sq[0]][sq[1]].letter for sq in squares}
    assert all(reading.cells[r][c].letter in (None, letters[r, c]) for r, c in squares)


TIGHT = [(0.4, 57, 17, 19, 8, 7), (0.6, 180, 15, 30, 8, 9), (0.3, 404, 16, 19, 9, 6)]


@pytest.mark.parametrize("share,seed,r0,c0,rows,cols", TIGHT)
def test_a_packed_board_stays_where_it_was_behind_a_window(
    grown_profile, grown, share, seed, r0, c0, rows, cols
):
    """The few squares in view also fit other sizes and places. The last ones count."""
    grid, img = grown
    img = with_tiles(grid, img, share, seed)
    reader = new_reader(grown_profile)
    reader.read(img)
    view = reader.locate(window_around(grid, img, r0, c0, rows, cols))
    squares = [(r, c) for r in range(r0, r0 + rows) for c in range(c0, c0 + cols)]
    assert same_squares(view, grid, squares)


@pytest.fixture
def noisy_correlations(monkeypatch):
    """Float32 template matches can fall just short of a whole number on x86."""
    match = cv2.matchTemplate

    def slightly_low(*args, **kwargs):
        return match(*args, **kwargs) * (1 - 1e-6)

    monkeypatch.setattr(cv2, "matchTemplate", slightly_low)


def test_three_of_five_hits_survive_roundoff(grown_profile, grown, noisy_correlations):
    with pytest.raises(BoardNotFound, match="too few board squares"):
        locate_board(packed(*grown, 0.7, "d", 94), grown_profile)

    grid, img = grown
    img = with_tiles(grid, img, 0.4, 57)
    reader = new_reader(grown_profile)
    reader.read(img)
    view = reader.locate(window_around(grid, img, 17, 19, 8, 7))
    assert same_squares(view, grid, [(r, c) for r in range(17, 25) for c in range(19, 26)])


def test_a_quarter_margin_survives_roundoff(noisy_correlations):
    # Four premiums score 12. Three premiums, one miss and three plain squares score 9.
    lattice = np.array([[0, 0, 0, 1, 1, 1, 1]])
    layout = np.array([[1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 2]])
    _, hits, total, margin = _register(lattice, layout, plain=0, n_classes=3)
    assert (hits, total, margin) == (4, 4, 0.25)


# right and down
MOVES = [("left", 0.23, 265, 282), ("right", 0.28, 313, 57), ("bottom", 0.34, -279, -395)]


@pytest.mark.parametrize("side,share,right,down", MOVES)
def test_a_window_does_not_show_where_a_moved_board_is(
    grown_profile, grown, side, share, right, down
):
    """The known tiles in view show it. Any place would do for the ones under the window."""
    grid, img = grown
    reader = new_reader(grown_profile)
    before = reader.read(img)
    reader.locate(side_window(zoomed(img, 1.0, right, down), side, share))
    there = replace(grid, x0=grid.x0 + right, y0=grid.y0 + down)
    assert same_squares(reader.view, there, np.argwhere(before.view.visible))


@pytest.mark.parametrize("right,down,popup", [(413, -127, (388, 303, 816, 271)),
                                              (277, -187, (384, 319, 732, 374))])  # fmt: skip
def test_a_popup_over_a_moved_board_does_not_count_as_its_tiles(
    grown_profile, grown, right, down, popup
):
    grid, img = grown
    reader = new_reader(grown_profile)
    before = reader.read(img)
    x, y, w, h = popup
    now = zoomed(img, 1.0, right, down)
    now[y : y + h, x : x + w] = 40
    there = replace(grid, x0=grid.x0 + right, y0=grid.y0 + down)
    assert same_squares(reader.locate(now), there, np.argwhere(before.view.visible))


def test_a_board_that_is_dragged_away_from_its_tiles_keeps_its_place(grown_profile, grown):
    grid, img = grown
    reader = new_reader(grown_profile)
    reader.read(img)
    lowest = max(y + h for _, y, _, h in (grid.cell_rect(*sq) for sq in reader.hint.tiles))
    for up in range(60, 800, 60):
        view = reader.locate(zoomed(img, 1.0, 0, -up))
        there = replace(grid, y0=grid.y0 - up)
        assert same_squares(view, there, [(30, c) for c in range(14, 40)]), up
    assert up > lowest  # no tile is in view now


@pytest.mark.parametrize("zoom", [0.97, 0.98, 1.02, 1.03])
def test_a_board_of_almost_the_same_size_is_measured_again(grown_profile, grown, zoom):
    grid, img = grown
    reader = new_reader(grown_profile)
    before = reader.read(img)
    reader.read(zoomed(img, zoom, 3, -2))
    assert reader.view.grid.pitch_x == pytest.approx(zoom * grid.pitch_x, rel=0.004)
    squares = np.argwhere(before.view.visible)
    assert same_squares(reader.view, grid, squares, zoom)


@pytest.mark.parametrize("theme", ["meadow", "slate", "harbor", "ember"])
def test_a_board_that_cannot_grow_has_the_edges_of_its_layout(theme):
    """Most of the left columns hold tiles here, and a panel lies over them."""
    profile = with_appearance(demo_profile("demo_garden"), theme)
    scene = random_scene(12, theme=theme, cell=48, tentative=False, min_turn=8)
    img, labels = render_view(scene, random_view(random.Random(12), (700, 470)))
    first = np.nonzero(np.any(labels["view"]["visible"], axis=0))[0][0]
    view = locate_board(img, profile)
    assert view.extent == (0, 0, 12, 12) and first < view.span[1]


@pytest.mark.parametrize("theme,lighter", [("mosaic", -20), ("apricot", 12), ("apricot", -16)])
def test_a_panel_beside_a_board_that_cannot_grow_is_not_its_edge(theme, lighter):
    """The panel has almost the color of an empty square."""
    profile = with_appearance(demo_profile("demo_garden"), theme)
    scene = random_scene(4, theme=theme, cell=48, tentative=False, min_turn=3)
    img, labels = render_view(scene, ViewSpec(size=(1300, 800)))
    place = labels["view"]
    panel = np.clip(np.add(THEMES[theme].square, lighter), 0, 255)
    img[:, round(place["x0"] + 5 * place["pitch"]) :] = panel
    view = locate_board(img, profile)
    assert view.extent == (0, 0, 12, 12) and view.span[3] < 6


def test_a_repeating_pattern_is_lined_up_with_where_tiles_were_seen(grown_profile):
    """The premium pattern repeats every 12 squares, so a view fits at several positions. The
    one that keeps remembered tiles on tiles is chosen, which keeps indices steady."""
    from tilelens.vision.locate import BoardHint

    img = cv2.imread(str(FIXTURES / "board-grown.png"))
    reader = ViewReader(Calibration.load(FIXTURES / "calibration.json"), grown_profile)
    reading = reader.read(img)
    tiles = frozenset(
        (r, c)
        for r, row in enumerate(reading.cells)
        for c, cell in enumerate(row)
        if cell.letter and not cell.uncertain
    )
    base = locate_board(img, grown_profile, hint=BoardHint(tiles))
    assert base.grid.x0 == pytest.approx(reader.view.grid.x0)
    shifted = locate_board(
        img, grown_profile, hint=BoardHint(frozenset((r + 12, c) for r, c in tiles))
    )
    # the same picture, indexed 12 rows further down
    assert shifted.grid.y0 == pytest.approx(base.grid.y0 - 12 * base.grid.pitch_y)
    assert shifted.grid.x0 == pytest.approx(base.grid.x0)


def new_reader(profile):
    return ViewReader(Calibration.load(FIXTURES / "calibration.json"), profile)


@pytest.fixture(scope="module")
def new_board(grown_profile):
    """The screenshot without its tiles, and with the star that shows where to start."""
    img = cv2.imread(str(FIXTURES / "board-grown.png"))
    reader = new_reader(grown_profile)
    reading = reader.read(img)
    grid, size = reading.grid, round(reading.grid.pitch_x)
    (row, col), out = grown_profile.start_squares[0], img.copy()
    squares = [(int(r), int(c)) for r, c in zip(*np.nonzero(reading.view.visible), strict=True)]
    free = [
        (r, c)
        for r, c in squares
        if reading.cells[r][c].letter is None and reading.cells[r][c].state is None
    ]
    for r, c in squares:
        if reading.cells[r][c].letter is None:
            continue
        x, y, w, h = grid.cell_rect(r, c)
        like = [sq for sq in free if reader.keys[sq[0]][sq[1]] == reader.keys[r][c]]
        if (r, c) != (row, col) and like:
            ex, ey, *_ = grid.cell_rect(*like[0])
            out[y : y + size, x : x + size] = img[ey : ey + size, ex : ex + size]
        else:
            color = cv2.cvtColor(np.float32([[reader.expected[r, c]]]), cv2.COLOR_LAB2BGR)
            out[y + 1 : y + h - 1, x + 1 : x + w - 1] = color[0, 0] * 255
    place = {"view": {"x0": grid.x0, "y0": grid.y0, "pitch": grid.pitch_x}}
    return img, with_star(out, place, (row, col), 0.8)


def zoomed(img, zoom, right, down):
    move = np.float32([[zoom, 0, right], [0, zoom, down]])
    size, background = img.shape[1::-1], (40, 40, 40)
    return cv2.warpAffine(img, move, size, flags=cv2.INTER_AREA, borderValue=background)


VIEWS = [
    (1.0, 0, 0),
    (0.9, 0, 0),
    (0.8, 60, 20),
    (0.7, 100, 60),
    (1.2, -200, -60),
    (1.4, -400, -160),
]


@pytest.mark.parametrize("view", VIEWS)
def test_the_star_of_a_new_game_places_the_board(grown_profile, new_board, view):
    """The tiles of the old game can put a repeating pattern one period off."""
    before, empty = new_board
    now = zoomed(empty, *view)
    fresh = new_reader(grown_profile).read(now)
    assert fresh.start_open and fresh.star_seen
    reader = new_reader(grown_profile)
    reader.read(before)
    reader.read(now)
    again = reader.read(now)
    assert again.start_open and (again.view.visible == fresh.view.visible).all()
    locates = reader.locates
    assert reader.read(now).start_open and reader.locates == locates
    assert not reader.hint.tiles  # the next view is not placed by the old tiles


@pytest.mark.parametrize("view", [(0.9, -500, 0), (1.4, -400, -160), (1.6, -900, -500)])
def test_a_wrong_place_ends_also_with_a_panel_beside_the_star(grown_profile, new_board, view):
    """The search does not see the star then, so the last place would count each time."""
    before, empty = new_board
    reader, now = new_reader(grown_profile), empty.copy()
    row, col = grown_profile.start_squares[0]
    x, y, w, h = reader.read(before).grid.cell_rect(row, col + 1)
    now[y : y + 2 * h, x : x + 2 * w] = VIOLET
    now = zoomed(now, *view)
    assert not reader.read(now).start_open
    reader.read(now)
    assert reader.read(now).start_open


def test_a_new_game_is_not_placed_by_the_tiles_of_the_old_one(grown_profile, new_board):
    reader = new_reader(grown_profile)
    reader.read(new_board[0])
    assert reader.hint.tiles
    reader.new_game()
    assert not reader.hint.tiles


@pytest.mark.parametrize("view", VIEWS[2:5])
def test_the_loop_finds_the_start_square_of_a_new_game(grown_profile, new_board, view):
    before, empty = new_board
    start = grown_profile.start_squares[0]
    x, y, *_ = new_reader(grown_profile).read(before).grid.cell_rect(*start)
    words, clock, shown = Lexicon.from_words(["GO", "NO"]), [0.0], [before]
    ctrl = LiveController(
        CallableSource(lambda: shown[0]),
        new_reader(grown_profile),
        InlineSolver(MoveGenerator(grown_profile, words, use_cache=False)),
        grown_profile,
        words.version,
        clock=lambda: clock[0],
        lexicon=words,
    )
    for picture in (before, zoomed(empty, *view)):
        shown[0] = picture
        for _ in range(20):
            clock[0] += 0.1
            ctrl.tick()
    assert ctrl.snapshot.status == Status.READY and not ctrl.snapshot.board.tiles()
    zoom, right, down = view
    found = ctrl.last_grid.cell_rect(*start)
    assert ctrl.last_reading.start_open
    assert found[:2] == pytest.approx((zoom * x + right, zoom * y + down), abs=3)


NEAR = [(1.6, -512, -840), (1.6, -1472, -840), (1.6, -112, -840)]  # tiles, but no edge, in view
WORDS = {(21, 23 + i): ch for i, ch in enumerate("FACIA")}
WORDS |= {(22, 26 + i): ch for i, ch in enumerate("DENIED")}
LAST_WORD = {(23, 28 + i): ch for i, ch in enumerate("UNROUGH")}


def taken_back(grid, img, squares):
    """The picture with empty squares there: the pattern is the same 12 columns to the left."""
    out = img.copy()
    for r, c in squares:
        (x, y, w, h), (x0, y0, *_) = grid.cell_rect(r, c), grid.cell_rect(r, c - 12)
        out[y : y + h, x : x + w] = img[y0 : y0 + h, x0 : x0 + w]
    return out


def moved_grid(grid, zoom, right, down):
    return replace(
        grid,
        x0=zoom * grid.x0 + right,
        y0=zoom * grid.y0 + down,
        pitch_x=zoom * grid.pitch_x,
        pitch_y=zoom * grid.pitch_y,
    )


def another_game(grid, img, squares):
    """The board with these tiles of the screenshot, each on its new square, and no others."""
    out = taken_back(grid, img, WORDS | LAST_WORD)
    for old, new in squares.items():
        x, y, w, h = grid.cell_rect(*old)
        put(out, grid, new, img[y : y + h, x : x + w])
    return out


@pytest.mark.parametrize("near", [(1.6, -512, -840), (1.6, -112, -840)])
@pytest.mark.parametrize("sure", [False, True])
def test_a_new_game_starts_at_the_last_sure_place(grown_profile, grown, near, sure):
    """The tiles of the old game put this look at the new one 12 columns off. Without them the
    board is again where the last confirmed look had it, or where the loop found it since."""
    grid, img = grown
    other = another_game(grid, img, {(r, c): (r, c - 12) for r, c in WORDS | LAST_WORD if c >= 24})
    now = zoomed(other, *near)
    reader = new_reader(grown_profile)
    reader.board_confirmed(reader.read(img))

    def columns_off():
        place = reader.read(now).grid
        return round((place.x0 - moved_grid(grid, *near).x0) / place.pitch_x)

    assert columns_off() == -12
    if sure:
        reader.shift(0, 0)
    reader.new_game()
    assert columns_off() == (-12 if sure else 0)


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("down,across", [(-12, 0), (0, -12), (0, 12)])
def test_a_whole_board_holds_its_layout(grown_profile, grown, down, across, last):
    """Tiles of another game can fit a period off, also where the last look had the board. The
    edges would then cut the layout, and a board only grows."""
    grid, img = grown
    tiles = frozenset((r + down, c + across) for r, c in WORDS | LAST_WORD)
    off = replace(grid, x0=grid.x0 - across * grid.pitch_x, y0=grid.y0 - down * grid.pitch_y)
    view = locate_board(img, grown_profile, hint=BoardHint(tiles, off if last else None))
    assert (view.grid.x0, view.grid.y0) == pytest.approx((grid.x0, grid.y0))
    assert view.extent == (0, 12, 30, 41) and view.span == (12, 12, 30, 41) and not view.stayed


def test_what_keeps_a_place_that_cuts_the_layout(grown_profile, grown):
    """A board that grew by a period shows a whole layout beside the real one. It is at that place
    if it did not move or if known tiles are there, but another game can have two by chance."""
    grid, img = grown
    left = round(grid.x0 + (grown_profile.expand - 0.2) * grid.pitch_x)
    part = img[:, left : left + int(29 * grid.pitch_x)]
    here = replace(grid, x0=grid.x0 - left)
    there = replace(here, x0=here.x0 + 12 * grid.pitch_x)
    near = moved_grid(there, 0.9, 0.05 * part.shape[1], 0.05 * part.shape[0])
    two, three = (frozenset((r, c - 12) for r, c in [*LAST_WORD][:n]) for n in (2, 3))
    covered = part.copy()
    for x, y, w, h in (there.cell_rect(*square) for square in three):
        covered[y : y + h, x : x + w] = (60, 40, 30)
    for picture, hint, place in [
        (part, None, here),
        (part, BoardHint(two), here),
        (part, BoardHint(three), there),
        (part, BoardHint(three, near), there),
        (covered, BoardHint(three, near), here),
        (part, BoardHint(grid=there), there),
    ]:
        view = locate_board(picture, grown_profile, hint=hint)
        assert view.grid.x0 == pytest.approx(place.x0, abs=5)


@pytest.mark.parametrize("last", [(30, 23), (30, 30), (23, 41)])
def test_known_tiles_can_end_at_the_edge_of_the_picture(grown_profile, grown, last):
    """Their line then counts as in view, although the search can end one line before it."""
    grid, img = grown
    x, y, w, h = grid.cell_rect(*last)
    tiles = frozenset(WORDS | LAST_WORD)
    view = locate_board(img[: int(y + h), : int(x + w)], grown_profile, hint=BoardHint(tiles))
    assert (view.grid.x0, view.grid.y0) == pytest.approx((grid.x0, grid.y0), abs=5)


@pytest.mark.parametrize("side", ["left", "right", "bottom"])
@pytest.mark.parametrize("share", [0.2, 0.3, 0.4])
def test_a_window_in_the_color_of_the_background_does_not_move_the_board(
    grown_profile, grown, side, share
):
    """Its side looks like an edge inside the layout. A period further the layout is cut too."""
    grid, img = grown
    background = tuple(int(v) for v in img[1100, 100])
    view = locate_board(side_window(img, side, share, background), grown_profile)
    assert (view.grid.x0, view.grid.y0) == pytest.approx((grid.x0, grid.y0), abs=5)


@pytest.mark.parametrize("view", [(0.8, 60, 20), (0.7, 250, 60)])
def test_a_game_that_is_already_running_is_found_in_another_view(grown_profile, grown, view):
    """No star shows the place, and the known tiles belong to the old game."""
    grid, img = grown
    squares = {(21, 23 + i): (21, 24 + i) for i in range(5)}
    ctrl, frames, clock = live(grown_profile)
    watch(ctrl, frames, clock, img, zoomed(another_game(grid, img, squares), *view))
    assert set(board_of_the_plays(ctrl, moved_grid(grid, *view))) == set(squares.values())


def watch(ctrl, frames, clock, *boards):
    for board in boards:
        frames.frame = with_rack(board)
        for _ in range(12):
            clock[0] += 0.1
            ctrl.tick()


def on_screen(ctrl, grid, squares):
    """The squares of this grid that lie where the loop has these squares."""
    rects = [ctrl.last_grid.cell_rect(*square) for square in squares]
    return [
        (round((y - grid.y0) / grid.pitch_y), round((x - grid.x0) / grid.pitch_x))
        for x, y, *_ in rects
    ]


def board_of_the_plays(ctrl, grid):
    tiles = ctrl.snapshot.board.tiles()
    squares = on_screen(ctrl, grid, [(t.row, t.col) for t in tiles])
    return dict(zip(squares, [t.letter for t in tiles], strict=True))


@pytest.mark.parametrize("near", NEAR)
def test_a_play_taken_back_in_a_near_view_leaves_every_tile_once(grown_profile, grown, near):
    """The loop takes the board for another game then. In the near view the pattern repeats, so
    the last place of the board shows which squares these are."""
    grid, img = grown
    after = taken_back(grid, img, LAST_WORD)
    ctrl, frames, clock = live(grown_profile)
    watch(ctrl, frames, clock, img, zoomed(img, *near))
    assert board_of_the_plays(ctrl, moved_grid(grid, *near)) == WORDS | LAST_WORD
    watch(ctrl, frames, clock, zoomed(after, *near), after)
    assert board_of_the_plays(ctrl, grid) == WORDS


@pytest.mark.parametrize("near", NEAR)
def test_a_start_in_a_near_view_leaves_every_tile_once(grown_profile, grown, near):
    """Nothing shows where that view is until the player zooms out. The tiles are known by then,
    and what the player said about one stays true."""
    grid, img = grown
    ctrl, frames, clock = live(grown_profile)
    watch(ctrl, frames, clock, zoomed(img, *near))
    first, place = ctrl.snapshot.board.tiles()[-1], moved_grid(grid, *near)
    ctrl.memory.remember(first.row, first.col, (first.letter, first.blank), 80.0)
    square = on_screen(ctrl, place, [(first.row, first.col)])
    watch(ctrl, frames, clock, img)
    assert board_of_the_plays(ctrl, grid) == WORDS | LAST_WORD
    named = [sq for sq, tile in ctrl.memory.tiles.items() if tile.score == NAMED]
    assert on_screen(ctrl, grid, named) == square


@pytest.mark.parametrize("hidden", [False, True])
def test_the_place_of_the_board_outlasts_its_tiles(grown_profile, grown, hidden):
    grid, img = grown
    reader = new_reader(grown_profile)
    before = reader.read(img)
    if hidden:
        assert not reader.read(np.full_like(img, 40)).visible
    reader.new_game()
    for view in NEAR:
        reader.read(zoomed(img, *view))
        there = np.argwhere(before.view.visible)
        assert same_squares(reader.view, moved_grid(grid, *view), there), view


def test_what_the_reader_knows_about_a_square_moves_with_it(grown_profile):
    reader = new_reader(grown_profile)
    reader.board_fixes = {(5, 6): ["fix"], (grown_profile.height - 5, 6): ["gone"]}
    reader.stamp_memory = {(5, 6, "A"): 3}
    reader.unconfirmed = {(5, 6, "A")}
    reader.shift(12, 0)
    assert reader.board_fixes == {(17, 6): ["fix"]}
    assert reader.stamp_memory == {(17, 6, "A"): 3} and reader.unconfirmed == {(17, 6, "A")}


def test_an_answer_counts_on_its_new_square_in_the_same_picture(grown_profile, grown):
    """The look that shows the right place is read before the answers move."""
    first, reader = new_reader(grown_profile), new_reader(grown_profile)
    square, img = (23, 28), grown[1]
    first.learn(img, first.read(img), {square: ("X", False)})
    reader.board_fixes = {(11, 28): first.board_fixes[square]}
    assert reader.read(img).cells[23][28].letter == "U"
    reader.shift(12, 0)
    assert reader.read(img).cells[23][28].letter == "X"


@pytest.mark.parametrize(
    "right,down", [(6, 0), (14, 0), (22, 0), (0, 4), (0, -6), (0, 10), (0, -14)]
)
def test_a_small_movement_along_one_side_is_seen(grown_profile, grown, right, down):
    """Most squares keep their color then. The word that is played after it counts."""
    grid, img = grown
    before = taken_back(grid, img, LAST_WORD)
    ctrl, frames, clock = live(grown_profile)
    move = 1.0, right, down
    watch(ctrl, frames, clock, before, zoomed(before, *move), zoomed(img, *move))
    there = moved_grid(grid, *move)
    squares = [(r, c) for r in range(15, 30) for c in range(14, 40)]
    assert same_squares(ctrl.recognizer.view, there, squares, within=0.06)
    assert board_of_the_plays(ctrl, there) == WORDS | LAST_WORD


def test_a_slow_movement_is_seen(grown_profile, grown):
    """Each look is nearly the same as the one before."""
    grid, img = grown
    reader = new_reader(grown_profile)
    for right in range(31):
        reader.read(zoomed(img, 1.0, 0.15 * right, 0))
    squares = [(r, c) for r in range(15, 30) for c in range(14, 40)]
    there = moved_grid(grid, 1.0, 0.15 * 30, 0)
    assert same_squares(reader.view, there, squares, within=0.06)


@pytest.mark.parametrize("over", ["the picture", "a window", "the light"])
def test_what_changes_in_each_look_is_not_a_movement(grown_profile, grown, over):
    """The noise of a stream, a video in a window over a part of the board, or its brightness."""
    rng, img = np.random.default_rng(4), grown[1]
    reader = new_reader(grown_profile)
    reader.read(img)
    for _ in range(6):
        look = img.copy()
        if over == "a window":
            video = rng.integers(0, 256, (20, 12, 3), np.uint8)
            look[200:1000, 900:1500] = cv2.resize(video, (600, 800))
        elif over == "the light":
            look = np.clip(img + rng.uniform(-14, 14), 0, 255).astype(np.uint8)
        else:
            look = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
        assert reader.read(look).visible
    assert reader.locates == 1
