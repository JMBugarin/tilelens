"""Remembers squares that are out of view while the player is zoomed in or panned.

Squares seen in earlier views are kept only while nothing can have changed out of sight:

- After the player's own move (the rack changed, or new tiles appeared that the unchanged rack
  could have supplied, as when the player draws back the letters just played), the others move
  next, possibly where the view does not reach. Out-of-view squares are unknown until a change
  by someone else is seen.
- A change in view that the player did not make starts a new record from that frame; panning
  and zooming then fill it in.

Squares never seen since the last change stay walls, so the search cannot use them.

The tiles themselves never leave their squares or change during a game. So every tile that was
read without a doubt, or named by the player, is kept until the view shows another game.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping
from enum import StrEnum
from typing import NamedTuple

from tilelens.rules.board import Board
from tilelens.rules.profile import BLANK
from tilelens.vision.grid import move_squares
from tilelens.vision.recognizer import COMMITTED, RECENT, UNSEEN, Reading


class Coverage(StrEnum):
    FULL = "full"  # the whole board is in view
    TRACKING = "tracking"  # every square is in view or remembered
    PARTIAL = "partial"  # some squares are unknown


COVERAGE_NOTES = {
    Coverage.FULL: "Board aligned",
    Coverage.TRACKING: "Partial view · tracking",
    Coverage.PARTIAL: "Partial view · zoom out briefly to check the whole board",
}


class KnownTile(NamedTuple):
    letter: str
    blank: bool
    size: float  # pixels per square in the view that showed it best
    score: float  # how well the letter matched there
    stamp: int | None = None  # its printed number, if that is not the letter's own value


NAMED = float("inf")  # the score of a tile that the player named


class BoardMemory:
    def __init__(self) -> None:
        self.forget()

    def forget(self) -> None:
        self.board: Board | None = None
        self.rack: Counter | None = None
        self.open = False
        self.tiles: dict[tuple[int, int], KnownTile] = {}
        self.unclear: dict[tuple[int, int], set[str]] = {}  # square: what its tile can be

    def kept(self) -> dict[tuple[int, int], tuple[str, bool, float, float | None]]:
        """The tiles as a calibration keeps them: without their numbers, which are read again."""
        return {
            square: (t.letter, t.blank, float(t.size), None if t.score == NAMED else float(t.score))
            for square, t in self.tiles.items()
        }

    def recall(
        self,
        kept: Mapping[tuple[int, int], tuple[str, bool, float, float | None]],
        rows: int,
        cols: int,
    ) -> None:
        """Know the tiles that a calibration kept, as if this memory had seen them. The profile
        can give the board another size since then: a square that it does not have is left out."""
        self.tiles = {
            (r, c): KnownTile(letter, blank, size, NAMED if score is None else score)
            for (r, c), (letter, blank, size, score) in kept.items()
            if 0 <= r < rows and 0 <= c < cols
        }

    def shift(self, down: int, across: int, rows: int, cols: int) -> None:
        """The view before was placed wrongly: its tiles move to their squares. Which other
        squares it showed does not count."""
        tiles, unclear = (
            move_squares(known, down, across, rows, cols) for known in (self.tiles, self.unclear)
        )
        self.forget()
        self.tiles, self.unclear = tiles, unclear

    def remember(self, row: int, col: int, tile: tuple[str, bool] | None, size: float) -> None:
        """Keep a tile the player named, as if it had been read there. None: there is no tile."""
        if tile is None:
            self.tiles.pop((row, col), None)
        else:
            self.tiles[(row, col)] = KnownTile(*tile, size, NAMED)
        self.unclear.pop((row, col), None)
        mem = self.board
        if mem is None:
            return
        cells = [list(line) for line in mem.cells]
        stamps = {k: v for k, v in mem.stamps.items() if k != (row, col) or cells[row][col] == tile}
        cells[row][col] = tile
        self.board = Board(mem.width, mem.height, cells, stamps, mem.bounds)

    def keep(
        self,
        reading: Reading,
        guessed: Collection[tuple[int, int]],
        unclear: Mapping[tuple[int, int], set[str]],
    ) -> None:
        """Keep the clear tiles of a confirmed reading, and what the unclear ones can be. guessed
        are those that only the word list settled; the next look decides again."""
        size = reading.grid.pitch_x
        for r, c in list(self.unclear):
            if reading.cells[r][c].state != UNSEEN:
                del self.unclear[(r, c)]
        self.unclear.update(unclear)
        for r, row in enumerate(reading.cells):
            for c, cell in enumerate(row):
                square = (r, c)
                if cell.uncertain or cell.state == UNSEEN:
                    continue
                if cell.state not in (COMMITTED, RECENT) or not cell.letter or square in guessed:
                    self.tiles.pop(square, None)
                    continue
                stamp = reading.stamp(cell)
                old = self.tiles.get(square)
                new = KnownTile(cell.letter, cell.blank, size, cell.letter_score, stamp)
                if old is not None and old[:2] == new[:2] and old.score >= new.score:
                    new = old._replace(stamp=stamp)
                self.tiles[square] = new

    def update(
        self,
        seen: Board,
        rack: Counter,
        doubted: Collection[tuple[int, int]] = (),
    ) -> tuple[Board, Coverage]:
        """Combine a confirmed reading with what is remembered.

        doubted are squares whose tile is unclear: they stay walls, even if they were empty the
        last time. Returns the board to search (unknown squares are walls) and how much of it is
        known.
        """
        rack = Counter(rack)
        mem = self.board
        if mem is None or (mem.width, mem.height) != (seen.width, seen.height):
            self.board, self.rack, self.open = seen, rack, True
        elif rack != self.rack:
            self.board, self.rack, self.open = seen, rack, False
        elif changed := [
            (r, c)
            for r in range(seen.height)
            for c in range(seen.width)
            if not mem.is_unknown(r, c)
            and (
                mem.cells[r][c] is None and (r, c) in doubted
                if seen.is_unknown(r, c)
                else seen.cells[r][c] != mem.cells[r][c]
            )
        ]:
            self.board, self.open = seen, not self._own_play(mem, seen, changed)
        elif self.open:

            def hidden(r: int, c: int) -> bool:
                return seen.is_unknown(r, c) and (r, c) not in doubted

            self.board = Board(
                seen.width,
                seen.height,
                [
                    [(mem if hidden(r, c) else seen).cells[r][c] for c in range(seen.width)]
                    for r in range(seen.height)
                ],
                {**{k: v for k, v in mem.stamps.items() if hidden(*k)}, **seen.stamps},
                seen.bounds,
            )
        else:
            self.board = seen
        if not seen.has_unknown():
            return seen, Coverage.FULL
        if self.open and not self.board.has_unknown():
            return self.board, Coverage.TRACKING
        return self.board, Coverage.PARTIAL

    def _own_play(self, mem: Board, seen: Board, changed: list[tuple[int, int]]) -> bool:
        """Every change is a new tile on an empty square, and the rack held them all. An unclear
        tile can be any of them."""
        played = Counter()
        for r, c in changed:
            if seen.is_unknown(r, c):
                continue
            if mem.cells[r][c] is not None or seen.cells[r][c] is None:
                return False
            letter, blank = seen.cells[r][c]
            played[BLANK if blank else letter] += 1
        return not played - (self.rack or Counter())


__all__ = ["COVERAGE_NOTES", "NAMED", "BoardMemory", "Coverage", "KnownTile"]
