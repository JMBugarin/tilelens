from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tilelens.rules.board import Board
from tilelens.rules.profile import (
    demo_profile_dir,
    learned_path,
    learned_values,
    load_profile,
    save_learned_values,
)
from tilelens.state.position import position_id
from tilelens.synth.render import UI_FONT, _text
from tilelens.vision import values
from tilelens.vision.autoread import ViewReader
from tilelens.vision.recognizer import RackRead
from tilelens.vision.values import MAX_STAMP, ValueVotes, tile_value

GREEN, GRAY, BLACK, WHITE = (134, 223, 150), (112, 112, 112), (0, 0, 0), (255, 255, 255)


def test_values_are_voted_and_need_agreement():
    v = ValueVotes()
    for _ in range(2):
        v.add("E", 2)
    assert v.trusted() == {}
    v.add("E", 2)
    assert v.trusted() == {"E": 2}
    for _ in range(3):
        v.add("E", 1)
    assert v.trusted() == {}  # 3 of 6 is not agreement


def test_learned_values_ride_beside_the_profile(tmp_path):
    src = demo_profile_dir() / "demo_garden.toml"
    path = tmp_path / "game.toml"
    path.write_text(src.read_text())
    (tmp_path / "demo_words.txt").write_text((demo_profile_dir() / "demo_words.txt").read_text())
    base = load_profile(path)
    save_learned_values(path, {"E": 7})
    assert learned_values(path) == {"E": 7}
    amended = load_profile(path)
    assert amended.letter_values["E"] == 7 and base.letter_values["E"] != 7
    assert amended.fingerprint() == base.fingerprint()  # calibration stays valid
    board = Board.empty_like(base)
    assert position_id(board, Counter("E"), base, "v") != position_id(
        board, Counter("E"), amended, "v"
    )


@pytest.mark.parametrize(
    "text", ['{"values": {"E": null}}', '{"values": {"E": [1]}}', "[]", "null"]
)
def test_learned_values_ignore_a_damaged_file(tmp_path, text):
    path = tmp_path / "game.toml"
    learned_path(path).write_text(text)
    assert learned_values(path) == {}


def stamped_tile(number: str, x: float, letter_ink=BLACK) -> np.ndarray:
    """A played tile with a label, and a letter that touches the middle digits of its number."""
    img = np.full((64, 64, 3), GREEN, np.uint8)
    _text(img, "2W", (17, 11), 9, UI_FONT, WHITE, 0.12)
    _text(img, "T", (33, 32), 25, UI_FONT, letter_ink, 0.12)
    _text(img, number, (x, 13), 13, UI_FONT, GRAY, 0.12)
    return img


@pytest.mark.parametrize(
    ("number", "base", "x", "letter_ink", "want"),
    [
        ("16", 4, 47, BLACK, 16),
        ("12", 1, 47, BLACK, 12),
        ("108", 4, 43, BLACK, 108),  # starts left of the corner
        ("16", 4, 47, GRAY, None),  # the 1 cannot be told from the letter
        ("12", 1, 47, GRAY, None),
        ("6", 4, 52, BLACK, None),  # not a value that premiums can give
    ],
)
def test_a_number_that_touches_its_letter(number, base, x, letter_ink, want):
    img = stamped_tile(number, x, letter_ink)
    assert tile_value(img, (0, 0, 64, 64), MAX_STAMP, base) == want


def worn_tile(number: str, digit: int, ink=GREEN, rows=slice(0, 64)) -> np.ndarray:
    """A played tile on which one digit of the number has another ink in these rows."""
    img = np.full((64, 64, 3), GREEN, np.uint8)
    _text(img, "T", (33, 42), 25, UI_FONT, BLACK, 0.12)
    for i, ch in enumerate(number):
        x = 54 - 10 * (len(number) - 1 - i)
        worn = img.copy()
        _text(img, ch, (x, 13), 12, UI_FONT, GRAY, 0.12)
        if i == digit:
            _text(worn, ch, (x, 13), 12, UI_FONT, ink, 0.12)
            img[rows] = worn[rows]
    return img


@pytest.mark.parametrize("inset", [0.06, 0.03])
@pytest.mark.parametrize(
    ("number", "base", "digit"), [("32", 1, 1), ("16", 2, 0), ("120", 5, 1), ("12", 2, 1)]
)
def test_no_digit_is_left_out(number, base, digit, inset):
    def read(img):
        return tile_value(img, (0, 0, 64, 64), MAX_STAMP, base, inset)

    assert read(worn_tile(number, digit, GRAY)) == int(number)
    broken = worn_tile(number, digit, rows=slice(12, 14))
    assert read(broken) in (None, int(number))
    faint = tuple(round(0.6 * a + 0.4 * b) for a, b in zip(GREEN, GRAY, strict=True))
    assert read(worn_tile(number, digit, faint)) in (None, int(number))


@pytest.mark.parametrize(
    ("place", "ink", "whole"),
    [
        (np.s_[8:24, 64:72], 0.0, True),
        (np.s_[8:24, 64:72], 20.0, False),  # strokes that are too faint for a shape
        (np.s_[14:17, 66:69], 40.0, False),  # a small part of a digit
        (np.s_[14:17, 40:43], 40.0, True),  # too far away
        (np.s_[8:24, 90:93], 90.0, True),  # the edge of the tile
        (np.s_[20:44, 61:67], 40.0, True),  # the letter goes on below
    ],
)
def test_ink_beside_a_digit_belongs_to_the_number(place, ink, whole):
    amount = np.zeros((44, 96))
    amount[place] = ink
    amount[8:24, 74:80] = 100.0
    digit = 74, 8, 6, 16, np.ones((16, 6), bool)
    assert values._whole([digit], amount, 100.0, 93) == whole


def test_a_narrow_digit_is_not_taken_for_a_one():
    for digit in "23456789":
        img = np.zeros((60, 60, 3), np.uint8)
        _text(img, digit, (30, 30), 40, UI_FONT, WHITE, 0.12)
        for width in range(24, 61, 4):
            narrow = cv2.resize(img[..., 0], (width, 60), interpolation=cv2.INTER_AREA) > 127
            assert values._digit_choices(narrow) != ["1"], (digit, width)


@pytest.mark.parametrize(
    ("scores", "choices"),
    [
        ({"3": 0.79}, ""),
        ({"3": 0.90, "8": 0.82}, "3"),
        ({"3": 0.90, "8": 0.85}, "38"),
        ({"3": 0.84, "8": 0.76}, "38"),  # a weak match must lead by more
        ({"3": 0.90, "1": 0.82}, "13"),  # and any digit must lead a 1 by more
        ({"1": 0.90, "3": 0.72}, "1"),
        ({"1": 0.90, "3": 0.75}, "13"),
        ({"1": 0.85, "3": 0.70}, ""),
        ({"1": 0.85, "3": 0.60}, "1"),
        ({"7": 0.84, "1": 0.65}, ""),
        ({"7": 0.90, "1": 0.65}, "7"),
    ],
)
def test_how_sure_a_digit_must_be(scores, choices, monkeypatch):
    vecs = np.array([[[scores.get(d, 0.0)] for d in "0123456789"]], np.float32)
    monkeypatch.setattr(values, "digit_priors", lambda: (list("0123456789"), vecs))
    monkeypatch.setattr(values, "mask_to_vec", lambda mask: np.ones(1, np.float32))
    assert "".join(values._digit_choices(np.zeros((9, 9), bool))) == choices


@pytest.mark.parametrize(
    ("digits", "base", "limit", "want"),
    [
        (["35"], 5, 999, 5),
        (["36"], 3, 999, None),
        (["35"], None, 20, None),
        (["1", "08"], None, 20, None),
        (["13", "0"], None, 20, 10),  # no letter is worth 30
        (["0", "5"], None, 20, None),  # no number starts with a 0
        (["03"], None, 20, 3),
        (["8", ""], None, 20, None),
    ],
)
def test_a_number_is_read_only_if_one_reading_fits(digits, base, limit, want, monkeypatch):
    monkeypatch.setattr(values, "_digit_choices", list)
    assert values._only_reading(digits, base, limit) == want


def rack_tile(number: str, width: float, size: int) -> np.ndarray:
    """A tile with a number that is narrower than the digits of the stock fonts."""
    img, drawn = np.full((64, 64, 3), GREEN, np.uint8), np.zeros((60, 100, 3), np.uint8)
    _text(img, "T", (30, 38), 25, UI_FONT, BLACK, 0.12)
    _text(drawn, number, (50, 30), 40, UI_FONT, WHITE, 0.12)
    ys, xs = np.nonzero(drawn[..., 0] > 127)
    ink = drawn[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    w = round(ink.shape[1] * 16 / ink.shape[0] * width)
    amount = cv2.resize(ink, (w, 16), interpolation=cv2.INTER_AREA) / 255
    corner = img[6:22, 60 - w : 60]
    corner[:] = corner * (1 - amount) + np.array(GRAY) * amount
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize(
    ("number", "width", "size", "want"),
    [
        ("5", 1.0, 64, 5),
        ("4", 0.7, 64, 4),
        ("4", 1.0, 34, 4),
        ("4", 1.0, 30, None),  # digits that are a few pixels tall
        ("3", 0.8, 64, None),  # like a 7
        ("3", 0.5, 64, None),  # like a 1
        ("8", 0.5, 64, None),
        ("10", 0.5, 64, None),  # like 11
    ],
)
def test_a_letter_takes_its_value_from_the_rack_only_if_the_number_is_certain(
    number, width, size, want
):
    img, votes = rack_tile(number, width, size), ValueVotes()
    rack = SimpleNamespace(rack=[RackRead("T", False, rect=(0, 0, size, size))])
    for _ in range(values.VOTES_NEEDED):  # one still picture is enough
        ViewReader._vote_values(SimpleNamespace(values=votes), img, rack, None)
    assert votes.trusted() == ({} if want is None else {"T": want})


def test_a_shape_that_is_no_digit_is_not_read():
    shape = np.zeros((20, 14), bool)  # a U, which looks most like a 0
    shape[:, :4] = shape[:, 10:] = shape[16:] = True
    assert values._digit_choices(shape) == []
