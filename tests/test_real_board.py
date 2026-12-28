"""The one real board that is labelled by hand, read at native size and smaller."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tilelens.rules.profile import load_profile
from tilelens.vision.autoread import ViewReader
from tilelens.vision.recognizer import Calibration

ROOT = Path(__file__).parents[1]
CASE = next(
    c
    for c in json.loads((ROOT / "benchmarks" / "real" / "cases.json").read_text())["cases"]
    if c["kind"] == "board"
)


def read_at(scale: float):
    img = cv2.imread(str(ROOT / CASE["frame"]))
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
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
