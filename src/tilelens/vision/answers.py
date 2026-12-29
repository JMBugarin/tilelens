"""The letters to offer for a tile that could not be read, the likeliest first.

The reader names a letter only if it is sure, so its own guesses are few and in the order of one
measure. Here every letter of the game has a place: by its shape, by the words that it would make,
and by the tiles that are left. This never settles a tile; it only orders what the player can tap.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import replace

from tilelens.rules.lexicon import Lexicon
from tilelens.rules.profile import BLANK, Profile
from tilelens.vision.lexfix import _grid, _runs
from tilelens.vision.recognizer import CellRead, Reading

MOST = 5
NO_WORD = 0.15  # taken off the likeness of a letter that makes no word through its square
SPENT = 0.1  # taken off if the game has no such tile left
RARE = 0.05  # taken off a blank where the tile can also be a normal one


def _left(reading: Reading, profile: Profile) -> Counter:
    left = Counter(profile.distribution)
    left[BLANK] = profile.blanks
    for tile in (*(cell for row in reading.cells for cell in row), *reading.rack):
        if not tile.uncertain and (tile.letter or tile.blank):
            left[BLANK if tile.blank else tile.letter] -= 1
    return left


def _words(reading: Reading) -> dict[tuple[int, int], list[tuple[str, str]]]:
    """The letters before and after each unclear square, in each word that is clear beside it."""
    letters, blocked = _grid(reading)
    out: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for cells, complete in _runs(letters, blocked):
        unclear = [(r, c) for r, c in cells if reading.cells[r][c].uncertain]
        if complete and len(unclear) == 1:
            at = cells.index(unclear[0])
            word = "".join(letters[r][c] for r, c in cells)
            out.setdefault(unclear[0], []).append((word[:at], word[at + 1 :]))
    return out


def _order(tile, likeness: dict[str, float], left: Counter, fits, first=()) -> tuple[str, ...]:
    scores: dict[str, float] = {}
    for letter, score in likeness.items():
        if not fits(letter):
            score -= NO_WORD
        unsure = getattr(tile, "blank_unsure", False)
        if unsure or not tile.blank:
            scores[letter] = score - SPENT * (left[letter] <= 0)
        if unsure or tile.blank:
            scores[letter.lower()] = score - RARE * unsure - SPENT * (left[BLANK] <= 0)
    ranked = sorted(scores, key=scores.get, reverse=True)
    if first:
        ranked.sort(key=lambda ch: first.index(ch.upper()) if ch.upper() in first else len(first))
    return tuple(ranked[:MOST])


def suggest(
    reading: Reading,
    likeness: Callable[[str, object], dict[str, float]],
    profile: Profile,
    lexicon: Lexicon | None = None,
    known=(),
) -> None:
    """Put the answers to offer on each unclear tile of a reading. likeness(kind, where) tells how
    well each letter fits the shape there. A square in known showed another letter before, so its
    own candidates come first."""
    left = _left(reading, profile)
    words = _words(reading) if lexicon is not None else {}
    for r, c in reading.uncertain_cells:
        cell: CellRead = reading.cells[r][c]
        if not cell.letter or cell.only_blank:
            continue
        around = words.get((r, c), ())

        def fits(letter, around=around):
            return all(before + letter + after in lexicon for before, after in around)

        first = tuple(dict.fromkeys((cell.letter, *cell.candidates))) if (r, c) in known else ()
        answers = _order(cell, likeness("cell", (r, c)), left, fits, first)
        reading.cells[r][c] = replace(cell, answers=answers)
    for i, tile in enumerate(reading.rack):
        if tile.uncertain and tile.letter:
            answers = _order(tile, likeness("rack", i), left, lambda _: True)
            reading.rack[i] = replace(tile, answers=answers)


__all__ = ["MOST", "suggest"]
