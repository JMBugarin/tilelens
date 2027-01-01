"""The letters that a question offers: the correct one is among them, and nearly always first."""

import copy
from collections import Counter

import pytest
from test_game_interface import watch

from tilelens.rules.profile import demo_profile
from tilelens.synth.render import render
from tilelens.synth.scenes import demo_engine, random_scene
from tilelens.synth.themes import THEMES
from tilelens.vision.answers import MOST, suggest
from tilelens.vision.evaluate import calibrate_on
from tilelens.vision.grid import Grid
from tilelens.vision.recognizer import COMMITTED, CellRead, RackRead, Reading, Recognizer

PROFILE, LEXICON, _ = demo_engine("demo_garden")
ALIKE = {"O": 0.9, "G": 0.88, "Q": 0.8, "C": 0.78, "D": 0.7, "U": 0.5}


def asked(tiles, rack=(), known=(), lexicon=LEXICON, likeness=None):
    cells = [[CellRead() for _ in range(PROFILE.width)] for _ in range(PROFILE.height)]
    for square, tile in tiles.items():
        cells[square[0]][square[1]] = (
            tile if isinstance(tile, CellRead) else CellRead(tile, state=COMMITTED)
        )
    grid = Grid(0, 0, 40, 40, PROFILE.height, PROFILE.width)
    reading = Reading(cells, list(rack), grid, True, 0.0)
    suggest(reading, lambda kind, where: dict(likeness or ALIKE), PROFILE, lexicon, known)
    return reading


def unclear(letter="O", **kw):
    return CellRead(letter, state=COMMITTED, uncertain=True, candidates=(letter,), **kw)


def test_the_likeliest_shape_is_first():
    assert asked({(5, 5): unclear()}).cells[5][5].answers == ("O", "G", "Q", "C", "D")


def test_a_letter_that_makes_a_word_goes_first():
    assert "EGG" in LEXICON and "EOG" not in LEXICON
    word = {(5, 4): "E", (5, 5): unclear(), (5, 6): "G"}
    assert asked(word).cells[5][5].answers[0] == "G"
    assert asked(word, lexicon=None).cells[5][5].answers[0] == "O"
    word[(5, 4)] = unclear("E")  # nobody knows the word yet
    assert asked(word).cells[5][5].answers[0] == "O"


def test_a_letter_that_is_used_up_goes_back():
    n = PROFILE.distribution["O"]
    tiles = {(0, 2 * i): "O" for i in range(n - 1)}
    rack = [RackRead("O", False), RackRead("O", False, uncertain=True)]
    assert asked(tiles, rack[1:]).rack[0].answers[0] == "O"
    assert asked(tiles, rack).rack[1].answers == ("G", "O", "Q", "C", "D")


def test_a_blank_is_offered_beside_its_letter():
    only = asked({(5, 5): unclear(blank=True, blank_unsure=True, only_blank=True)})
    assert only.cells[5][5].answers == ()  # its letter is certain
    both = asked({(5, 5): unclear(blank=True, blank_unsure=True)}).cells[5][5].answers
    assert both == ("O", "G", "o", "g", "Q")
    assert asked({(5, 5): unclear(blank=True)}).cells[5][5].answers == tuple("ogqcd")


def test_a_known_letter_stays_among_the_keys():
    """The square showed another letter before: the reader names both, whatever the shape says."""
    cell = CellRead("O", state=COMMITTED, uncertain=True, candidates=("O", "D"))
    assert asked({(5, 5): cell}, known={(5, 5)}).cells[5][5].answers == ("O", "D", "G", "Q", "C")


@pytest.mark.parametrize("theme", THEMES)
def test_letters_that_were_never_seen_are_offered(theme):
    """The calibration knows one board only. Of a letter it has not seen, the keys offered nothing
    but the letters it knew."""
    profile = demo_profile("demo_garden")
    cal = calibrate_on(theme, [1001], 36)
    n = Counter()
    for seed in range(4):
        img, labels = render(random_scene(seed, theme=theme, cell=36, tentative=False))
        _, loop = watch(Recognizer(copy.deepcopy(cal), profile), [img] * 12)
        for kind, where, guess, answers in loop.snapshot.unsure:
            tile = labels["rack"][where] if kind == "rack" else labels["board"][where[0]][where[1]]
            letter = tile["letter"].lower() if tile["blank"] else tile["letter"]
            assert letter in answers and len(answers) <= MOST and guess == answers[0]
            n["asked"] += 1
            n["first"] += guess == letter
    assert n["asked"] >= 5 and n["first"] >= 0.8 * n["asked"], n
