from dataclasses import replace

import pytest

from tilelens.rules.lexicon import Lexicon
from tilelens.vision.grid import Grid
from tilelens.vision.lexfix import settle
from tilelens.vision.recognizer import COMMITTED, UNSEEN, CellRead, Reading

LEX = Lexicon.from_words(["JOB", "JIB", "SIX", "WEB", "AT", "AN"])


def reading(rows):
    cells = []
    for line in rows:
        row = []
        for ch in line:
            if ch == ".":
                row.append(CellRead())
            elif ch == "#":
                row.append(CellRead(state=UNSEEN))
            elif ch.islower():
                row.append(
                    CellRead(ch.upper(), False, COMMITTED, True, "unclear", 0.6, ("I", "O", "S"))
                )
            else:
                row.append(CellRead(ch, False, COMMITTED, False, "", 0.99))
        cells.append(row)
    return Reading(cells, [], Grid(0, 0, 10, 10, len(rows), len(rows[0])), True, 0.0)


def test_unsure_letter_takes_the_only_candidate_that_makes_a_word():
    r = reading(["J.B", "..."])
    r.cells[0][1] = CellRead("S", False, COMMITTED, True, "unclear", 0.5, ("S", "O", "Q"))
    out = settle(r, LEX)
    assert r.cells[0][1].letter == "O" and not r.cells[0][1].uncertain
    assert out.changed == [(0, 1, "S", "O")]


@pytest.mark.parametrize(
    "read,score,candidates",
    [
        ("O", 0.5, ("O", "I")),
        ("O", 0.5, ("O", "S", "Q", "Z", "I")),  # the other one is not among the first few
        ("O", 0.85, ("O", "I")),
        ("S", 0.5, ("S", "O", "I")),
        ("S", 0.92, ("S", "O", "I")),  # a good match for a letter that cannot be there
    ],
)
def test_two_letters_that_make_words_are_asked_about(read, score, candidates):
    for uncertain in (True, False):
        r = reading(["J.B", "..."])
        r.cells[0][1] = CellRead(read, False, COMMITTED, uncertain, "", score, candidates)
        out = settle(r, LEX)
        if read == "O" and not uncertain:  # a word, read without a doubt
            assert not out.changed and not out.unresolved and r.confident
            continue
        assert out.unresolved == [(0, 1)] and not out.changed
        assert r.cells[0][1].uncertain and not r.confident


def test_a_good_shape_decides_between_two_letters_that_make_words():
    r = reading(["J.B", "..."])
    r.cells[0][1] = CellRead("O", False, COMMITTED, True, "unclear", 0.92, ("O", "I"))
    out = settle(r, LEX)
    assert r.cells[0][1].letter == "O" and r.confident and not out.unresolved


def test_two_unclear_letters_of_a_word_are_asked_about_together():
    r = reading(["J.B", "A.."])
    r.cells[0][1] = CellRead("O", False, COMMITTED, True, "unclear", 0.6, ("O", "I"))
    r.cells[1][1] = CellRead("T", False, COMMITTED, True, "unclear", 0.6, ("T", "N"))
    out = settle(r, Lexicon.from_words(["JOB", "JIB", "AT", "AN", "OT", "IN"]))
    assert out.unresolved == [(0, 1), (1, 1)] and not out.changed


def test_no_valid_word_leaves_square_unresolved():
    r = reading(["JXB", "..."])
    r.cells[0][1] = CellRead("X", False, COMMITTED, True, "unclear", 0.5, ("X", "Q", "Z"))
    out = settle(r, LEX)
    assert out.unresolved == [(0, 1)] and r.cells[0][1].uncertain
    assert out.bad_words[0][0] == "JXB"


def test_run_touching_unseen_square_is_not_judged():
    r = reading(["JS#", "..."])
    r.cells[0][1] = CellRead("S", False, COMMITTED, True, "unclear", 0.5, ("S", "O"))
    out = settle(r, LEX)
    assert out.unresolved == [(0, 1)]


def test_confident_letters_are_left_alone():
    r = reading(["QZ.", "..."])
    out = settle(r, LEX)
    assert not out.changed and r.cells[0][0].letter == "Q"


def test_a_number_read_for_another_letter_is_dropped():
    r = reading(["WEB", "..."])
    r.cells[0][0] = CellRead("V", False, COMMITTED, False, "", 0.9, ("V", "W"), value=12)
    settle(r, LEX)
    assert r.cells[0][0].letter == "W" and r.cells[0][0].value is None


def test_weak_letter_in_invalid_word_is_retried():
    r = reading(["WEB", "..."])
    r.cells[0][0] = CellRead("V", False, COMMITTED, False, "", 0.88, ("V", "W"))
    out = settle(r, LEX)
    assert r.cells[0][0].letter == "W" and out.changed


def test_lone_tile_with_nothing_beside_it_is_dropped():
    from tilelens.vision.lexfix import drop_isolated

    r = reading(["WEB..", ".....", "....X"])
    assert drop_isolated(r) == [(2, 4)]
    assert r.cells[2][4].letter is None and r.cells[0][0].letter == "W"


def test_tile_beside_unseen_square_is_kept():
    from tilelens.vision.lexfix import drop_isolated

    r = reading(["WEB..", ".....", "...#X"])
    assert drop_isolated(r) == []


def test_word_cannot_settle_a_possible_blank():
    for guess in ("O", "S"):
        for blank in (True, False):
            r = reading(["JOB", "..."])
            r.cells[0][1] = CellRead(
                guess, blank, COMMITTED, True, "blank?", 0.5, (guess, "O"), blank_unsure=True
            )
            out = settle(r, LEX)
            tile = r.cells[0][1]
            assert tile.letter == "O" and tile.blank == blank
            assert tile.uncertain and tile.reason == "blank?"
            assert tile.candidates == ("O",)
            assert out.unresolved == [(0, 1)]


@pytest.mark.parametrize("score, letter", [(0.97, "S"), (0.9, "O")])
def test_a_possible_blank_that_reads_well_keeps_its_letter(score, letter):
    r = reading(["JOB", "..."])
    tile = CellRead("S", True, COMMITTED, True, "blank?", score, ("S", "O"), blank_unsure=True)
    r.cells[0][1] = replace(tile, only_blank=True)
    out = settle(r, LEX)
    assert r.cells[0][1].letter == letter and r.cells[0][1].uncertain
    assert out.unresolved == [(0, 1)]


def test_word_settles_the_letter_of_a_certain_blank():
    r = reading(["JOB", "..."])
    r.cells[0][1] = CellRead("S", True, COMMITTED, True, "unclear", 0.5, ("S", "O"))
    out = settle(r, LEX)
    tile = r.cells[0][1]
    assert (tile.letter, tile.blank, tile.uncertain) == ("O", True, False)
    assert not out.unresolved
