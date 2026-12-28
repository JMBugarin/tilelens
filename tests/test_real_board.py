"""The one real board that is labelled by hand, read at native size and other sizes."""

import copy
import json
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
from tilelens.vision.autoread import ViewReader
from tilelens.vision.recognizer import Calibration, RackRead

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
