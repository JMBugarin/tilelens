"""The one real board that is labelled by hand, read at native size and other sizes."""

import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tilelens.capture.source import CallableSource
from tilelens.rules.lexicon import Lexicon
from tilelens.rules.profile import load_profile
from tilelens.solver.movegen import MoveGenerator
from tilelens.state.controller import LiveController, Status
from tilelens.state.worker import InlineSolver
from tilelens.vision.autoread import ViewReader, cell_sample, work_frame
from tilelens.vision.recognizer import UNSEEN, Calibration, CellRead, RackRead

ROOT = Path(__file__).parents[1]
CASE = next(
    c
    for c in json.loads((ROOT / "benchmarks" / "real" / "cases.json").read_text())["cases"]
    if c["kind"] == "board"
)


def read_at(scale: float):
    img = cv2.imread(str(ROOT / CASE["frame"]))
    if scale != 1.0:
        how = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=how)
    profile = load_profile(ROOT / CASE["profile"])
    reader = ViewReader(Calibration.load(ROOT / CASE["calibration"]), profile)
    reading = reader.read(img)
    rows, cols = np.nonzero(reading.view.visible)
    tiles = {(t["r"] + int(rows.min()), t["c"] + int(cols.min())): t for t in CASE["tiles"]}
    return reader, img, reading, tiles


@pytest.mark.parametrize("scale", [0.5, 0.55, 0.65, 0.8, 1.0])
def test_blanks_are_told_from_normal_tiles(scale):
    _, _, reading, tiles = read_at(scale)
    for (r, c), want in tiles.items():
        cell = reading.cells[r][c]
        assert cell.letter == want["letter"]
        assert (cell.blank, cell.blank_unsure) == (bool(want.get("blank")), False), want


@pytest.mark.parametrize("color", [(242, 101, 88), (150, 70, 120), (60, 60, 220)])
@pytest.mark.parametrize(("right", "down"), [(0.7, 0.2), (0.75, 0.3), (0.8, 0.3)])
def test_a_window_over_the_number_does_not_make_a_blank(color, right, down):
    reader, img, reading, tiles = read_at(1.0)
    asked = 0
    for (r, c), want in tiles.items():
        x, y, w, h = reading.grid.cell_rect(r, c)
        out, bottom = img.copy(), y + round(down * h)
        out[max(0, bottom - 150) : bottom, x + round(right * w) : x + 3 * w] = color
        cell = reader._read_cell(r, c, *cell_sample(*work_frame(out, reading.grid), r, c))
        assert cell.letter == want["letter"]
        assert cell.blank_unsure or cell.blank == bool(want.get("blank")), want
        assert cell.only_blank == cell.blank_unsure
        asked += cell.blank_unsure
    assert asked == len([t for t in tiles.values() if not t.get("blank")])


PALE = (225, 236, 245)  # BGR; not quite the color of an empty square


def test_a_panel_in_nearly_the_color_of_the_board_hides_its_squares():
    reader, img, reading, tiles = read_at(1.0)
    (top, left), (bottom, right) = min(tiles), max(tiles)
    x0, y0, w, h = reading.grid.cell_rect(top, left)
    x1, y1, *_ = reading.grid.cell_rect(bottom, right)
    img[y0 - 5 : y1 + h + 5, x0 + w // 2 : x1 + w + 5] = PALE
    again = ViewReader(reader.cal, reader.profile).read(img)
    for r in range(top, bottom + 1):
        for c in range(left + 1, right + 1):
            assert again.cells[r][c].state == UNSEEN, (r, c)
    beside = [(r, c) for r in range(top, bottom + 1) for c in (left - 1, right + 2)]
    assert all(again.cells[r][c] == reading.cells[r][c] == CellRead() for r, c in beside)


@pytest.mark.parametrize("tint", [(6, 2, -6), (0, 6, 10), (12, 0, -10)])
def test_a_screen_with_other_colors_hides_no_square(tint):
    reader, img, reading, _ = read_at(1.0)
    tinted = np.clip(img.astype(int) + np.array(tint), 0, 255).astype(np.uint8)
    again = ViewReader(reader.cal, reader.profile).read(tinted)
    off = np.linalg.norm(again.features[:, :, :3] - reader.expected, axis=2)
    assert ((off > 4) & (off < 16)).sum() > 30
    for r, c in np.argwhere(reading.view.visible).tolist():
        if reading.cells[r][c] == CellRead():
            assert again.cells[r][c] == CellRead(), (r, c)


@pytest.mark.parametrize("alone", [True, False])
def test_a_board_without_lines_is_not_a_panel_if_all_its_squares_are_off(alone):
    reader, _, reading, _ = read_at(1.0)
    cells = [[CellRead() for _ in row] for row in reading.cells]
    colors = np.dstack([reader.expected, reader.expected])
    colors[..., 0] += 0 if alone else 6
    colors[3, 4, 0] = reader.expected[3, 4, 0] + 6
    flat = {k: (np.full((20, 20, 3), 90, np.uint8),) for k in range(colors[..., 0].size)}
    reader._mark_panels(cells, colors, flat)
    hidden = [(r, c) for r, row in enumerate(cells) for c, x in enumerate(row) if x.state == UNSEEN]
    assert hidden == ([(3, 4)] if alone else [])


def test_a_named_tile_keeps_its_name():
    reader, img, reading, tiles = read_at(0.5)
    for square in tiles:
        reader.learn(img, reading, {square: ("X", True)})
    again = reader.read(img)
    for r, c in tiles:
        cell = again.cells[r][c]
        assert (cell.letter, cell.blank, cell.uncertain) == ("X", True, False)


@pytest.mark.parametrize(
    ("scale", "least"), [(0.9, 10), (1.0, 13), (1.25, 13), (1.5, 14), (2.0, 14)]
)
def test_numbers_on_played_tiles_are_read(scale, least):
    reader, _, reading, tiles = read_at(scale)
    read = 0
    for (r, c), want in tiles.items():
        value = reading.cells[r][c].value
        if want["value"] in (0, reader.known_values[want["letter"]]):
            assert value is None, want
        else:
            assert value in (None, want["value"]), want
            read += value is not None
    assert read >= least  # of 14


@pytest.mark.parametrize("cached", [False, True])
def test_numbers_that_a_zoom_makes_readable_change_the_scores(cached):
    far, near = read_at(0.8)[2], read_at(1.0)[2]
    other = copy.deepcopy(far)
    for reading, letters in ((far, "CATSO"), (near, "CATSO"), (other, "XYZ")):
        reading.rack = [
            RackRead(ch, False, rect=(i * 40, 0, 36, 36)) for i, ch in enumerate(letters)
        ]
    stamps = near.placed().stamps
    assert len(stamps) == 14 and not far.placed().stamps
    profile = load_profile(ROOT / CASE["profile"])
    lexicon = Lexicon.from_words(["CAT", "CATS", "COAT", "TO", "SO", "OATS", "AT", "AS"])

    def controller(shown):
        clock, frames = [100.0], iter(range(1, 10**6))
        reader = SimpleNamespace(
            tracks_view=True, cal=None, read=lambda frame: copy.deepcopy(shown[0])
        )
        ctrl = LiveController(
            CallableSource(lambda: np.full((8, 8, 3), next(frames) * 40 % 256, np.uint8)),
            reader,
            InlineSolver(MoveGenerator(profile, lexicon, use_cache=False)),
            profile,
            lexicon.version,
            clock=lambda: clock[0],
        )

        def show(reading):
            shown[0] = reading
            for _ in range(6):
                clock[0] += 0.1
                ctrl.tick()
            return ctrl.snapshot

        return ctrl, show

    ctrl, show = controller([None])
    if cached:
        show(near), show(other)
    assert show(far).board.stamps == {}
    searches = ctrl.searches_started
    snap = show(near)
    assert snap.status == Status.READY and snap.detail == ""
    assert snap.board.stamps == stamps
    assert ctrl.searches_started == searches + (not cached)
    want = controller([None])[1](near)
    assert snap.pid == want.pid and snap.pid is not None
    assert [m.score for m in snap.result.moves] == [m.score for m in want.result.moves]


def without_tile(img, reading, square, empty):
    """The picture after the tile left: its square shows what an empty one shows."""
    out = img.copy()
    x, y, w, h = reading.grid.cell_rect(*square)
    ex, ey, ew, eh = reading.grid.cell_rect(*empty)
    out[y : y + h, x : x + w] = cv2.resize(img[ey : ey + eh, ex : ex + ew], (w, h))
    return out


def without_number(img, reading, square):
    out = img.copy()
    x, y, w, h = reading.grid.cell_rect(*square)
    corner = np.s_[y : y + round(0.32 * h), x + w // 2 : x + w]
    out[corner] = cv2.GaussianBlur(img, (0, 0), 4)[corner]
    return out


@pytest.fixture(scope="module")
def board():
    """The real board, the squares of its F (16) and G (8), and an empty square like the F's."""
    reader, img, reading, tiles = read_at(1.0)
    at = {t["letter"]: sq for sq, t in tiles.items()}
    keys = reader.keys
    empty = next(
        (r, c)
        for r, c in zip(*np.nonzero(reading.view.visible), strict=True)
        if keys[r][c] == keys[at["F"][0]][at["F"][1]]
        and reading.cells[r][c].letter is None
        and reading.cells[r][c].state is None
    )
    return img, reading, at["F"], at["G"], (int(empty[0]), int(empty[1]))


def new_reader():
    return read_at(1.0)[0]


def test_an_answered_tile_keeps_its_number(board):
    img, _, f_square, *_ = board
    reader = new_reader()
    reader.learn(img, reader.read(img), {f_square: ("F", False)})
    cell = reader.read(img).cells[f_square[0]][f_square[1]]
    assert (cell.letter, cell.value) == ("F", 16)


def test_the_last_answer_for_a_tile_counts(board):
    img, _, (r, c), *_ = board
    reader = new_reader()
    for answer in ("X", "Q"):
        reader.learn(img, reader.read(img), {(r, c): (answer, False)})
        assert reader.read(img).cells[r][c].letter == answer


@pytest.mark.parametrize("confirmed", [None, "clear", "unclear", "guessed", "out of view"])
def test_numbers_of_a_passing_look_do_not_reach_another_board(board, confirmed):
    img, _, f_square, (r, c), empty = board
    reader = new_reader()
    first = reader.read(img)
    assert first.cells[r][c].value == 8
    if confirmed:
        look = {"unclear": {"uncertain": True}, "out of view": {"letter": None, "state": UNSEEN}}
        for row in first.cells:
            row[:] = [replace(cell, **look.get(confirmed, {})) for cell in row]
        reader.board_confirmed(first, {f_square, (r, c)} if confirmed == "guessed" else ())
    unnumbered = without_number(img, first, (r, c))
    assert reader.read(unnumbered).cells[r][c].value == 8  # one tile, seen before
    other = without_tile(unnumbered, first, f_square, empty)  # a tile is gone: another board
    for _ in range(2):
        cell = reader.read(other).cells[r][c]
    # after a look that confirmed the tiles, the loop decides if this is another game
    assert (cell.letter, cell.value) == ("G", 8 if confirmed == "clear" else None)


def test_another_letter_that_may_be_a_blank_is_another_tile(board):
    """An E without its number, where a passing look showed an F with one."""
    img, first, (r, c), *_ = board
    e = next((a, b) for a, b in zip(*np.nonzero(first.view.visible), strict=True)
             if first.cells[a][b].letter == "E")  # fmt: skip
    reader = new_reader()
    reader.read(img)
    assert (r, c, "F") in reader.stamp_memory
    x, y, w, h = first.grid.cell_rect(r, c)
    other = without_tile(img, first, (r, c), e)
    other[y - 60 : y + round(0.3 * h), x + round(0.75 * w) : x + w] = (242, 101, 88)
    cell = reader.read(other).cells[r][c]
    assert cell.letter == "E" and cell.only_blank and "F" in cell.candidates
    assert (r, c, "F") not in reader.stamp_memory


def test_what_was_kept_for_a_tile_goes_with_it(board):
    img, _, (r, c), _, empty = board
    reader = new_reader()
    first = reader.read(img)
    reader.board_confirmed(first)
    reader.learn(img, first, {(r, c): ("F", True)})
    gone = reader.read(without_tile(img, first, (r, c), empty))
    assert gone.cells[r][c].letter is None and gone.cells[r][c].state is None
    assert reader.read(img).cells[r][c].blank and (r, c, "F") in reader.stamp_memory
    reader.board_confirmed(gone)
    assert (r, c, "F") not in reader.stamp_memory
    assert not reader.read(img).cells[r][c].blank


def test_a_new_game_starts_without_answers_and_numbers(board):
    img, _, f_square, g_square, _ = board
    reader = new_reader()
    first = reader.read(img)
    reader.board_confirmed(first)
    reader.learn(img, first, {f_square: ("X", True)})
    reader.new_game()
    again = reader.read(without_number(img, first, g_square))
    assert again.cells[f_square[0]][f_square[1]].blank is False
    assert again.cells[g_square[0]][g_square[1]].value is None


@pytest.mark.parametrize("wrong", [2, 3, 5, 8])
def test_the_numbers_are_read_again_when_the_letter_values_are_learned(board, wrong):
    img, first, *_ = board
    reader = new_reader()
    reader = ViewReader(reader.cal, reader.profile)
    right = dict(reader.known_values)
    reader.known_values = dict.fromkeys(right, wrong)
    assert reader.read(img).placed().stamps != first.placed().stamps
    reader.learn_values(right)
    assert reader.read(img).placed().stamps == first.placed().stamps


@pytest.mark.parametrize("number, kept", [(16, 16), (12, None)])
def test_a_number_from_before_counts_only_if_it_fits_the_learned_value(board, number, kept):
    img, first, (r, c), *_ = board  # an F, which counts 4
    reader = new_reader()
    reader.stamp_memory[(r, c, "F")] = number
    reader.learn_values({"F": 8})
    hidden = without_number(img, first, (r, c))
    assert reader.read(hidden).cells[r][c].value == kept


def test_a_tile_that_shows_its_letters_own_value_says_so(board):
    _, reading, *_ = board
    cells = [x for row in reading.cells for x in row if x.letter]
    own = [x for x in cells if x.own_value]
    assert len(own) >= 2 and all(x.value is None for x in own)
    assert reading.renumbered(own[0], 12)
