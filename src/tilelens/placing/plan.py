"""Which tiles go from the rack to which squares. No screen, clock or mouse in here."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field

from tilelens.platforms.base import Region
from tilelens.rules.board import WALL_CELL, Board
from tilelens.rules.profile import BLANK
from tilelens.solver.movegen import Move
from tilelens.state.names import square_name
from tilelens.vision.recognizer import UNSEEN, Reading

Point = tuple[float, float]
Square = tuple[int, int]

UNCLEAR = ""


class CannotPlace(Exception):
    """The reason, as the player reads it in the panel."""


@dataclass(frozen=True)
class RackTile:
    letter: str  # BLANK for a blank, UNCLEAR if it is hard to read
    at: Point
    width: float


@dataclass(frozen=True)
class View:
    """What one look at the game shows, and where, in screen points."""

    squares: dict[Square, Point]  # the centre of each square in view
    pitch: float
    # a capital letter, a small one for a blank, UNCLEAR if it is hard to read
    tiles: dict[Square, str] = field(default_factory=dict)
    rack: tuple[RackTile, ...] = ()


@dataclass(frozen=True)
class Step:
    square: Square
    letter: str
    blank: bool
    start: Point
    end: Point


def view_of(reading: Reading, frame_size: tuple[int, int], region: Region) -> View:
    sx, sy = region.width / frame_size[0], region.height / frame_size[1]
    squares, tiles = {}, {}
    for r, row in enumerate(reading.cells):
        for c, cell in enumerate(row):
            if cell.state == UNSEEN:
                continue
            x, y = reading.grid.cell_center(r, c)
            squares[(r, c)] = (region.x + x * sx, region.y + y * sy)
            if cell.letter or cell.blank or cell.uncertain:
                shown = "" if cell.uncertain else cell.letter or ""
                tiles[(r, c)] = shown.lower() if cell.blank else shown
    rack = []
    for tile in reading.rack:
        x, y, w, h = tile.rect
        letter = UNCLEAR if tile.uncertain else BLANK if tile.blank else tile.letter or UNCLEAR
        at = (region.x + (x + w / 2) * sx, region.y + (y + h / 2) * sy)
        rack.append(RackTile(letter, at, w * sx))
    return View(squares, reading.grid.pitch_x * sx, tiles, tuple(rack))


def plan(
    play: Move,
    board: Board,
    rack: Counter,
    view: View,
    laid: Collection[Square] = (),
    unread: int = 0,
) -> list[Step]:
    """The tiles of the play that are not on their squares yet, with the way for each one.

    Blanks come last, because the game then asks for their letter. The others are taken from the
    right end of the rack: a rack that closes its gaps to the left keeps the rest in place. For a
    rack that moves in another way, make the plan again from the next look and use its first step.

    `laid` are squares where a tile was put already; it can be hard to read there. `unread` is
    how many rack tiles were unclear when the play was found. Raises CannotPlace if the view does
    not show the position of the play.
    """
    own = {(t.row, t.col): t for t in play.tiles}
    _same_board(own, board, view)
    todo, lying = [], Counter()
    for square, tile in own.items():
        name = square_name(*square)
        if square not in view.squares:
            raise CannotPlace(f"Square {name} is not in view")
        shown = view.tiles.get(square)
        want = tile.letter.lower() if tile.blank else tile.letter
        if shown is None:
            todo.append(tile)
        elif shown == want or (shown == UNCLEAR and square in laid):
            lying[BLANK if tile.blank else tile.letter] += 1
        elif shown == UNCLEAR:
            raise CannotPlace(f"Square {name} is hard to read")
        else:
            raise CannotPlace(f"Square {name} shows {shown.upper()}, not {tile.letter}")
    seen = Counter(t.letter for t in view.rack if t.letter != UNCLEAR)
    if sum((seen + lying - rack).values()) > unread:
        raise CannotPlace("The rack has changed")
    free = sorted(view.rack, key=lambda t: t.at[0])
    steps = []
    for tile in todo:
        want = BLANK if tile.blank else tile.letter
        found = next((t for t in reversed(free) if t.letter == want), None)
        if found is None:
            what = "A blank" if tile.blank else tile.letter
            raise CannotPlace(f"{what} is not in the rack, or it is hard to read")
        free.remove(found)
        square = (tile.row, tile.col)
        steps.append(Step(square, tile.letter, tile.blank, found.at, view.squares[square]))
    return sorted(steps, key=lambda s: (s.blank, -s.start[0]))


def _same_board(own: Collection[Square], board: Board, view: View) -> None:
    for square in view.squares:
        was, shown = board.get(*square), view.tiles.get(square)
        if square in own or was == WALL_CELL:
            continue
        if was is None:
            if shown:
                name = square_name(*square)
                raise CannotPlace(f"The tile on {name} is not part of this play. Take it back")
        elif shown is None or (shown and shown.upper() != was[0]):
            raise CannotPlace("The board has changed")
