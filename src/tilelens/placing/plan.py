"""Which tiles go from the rack to which squares. No screen, clock or mouse in here."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field

from tilelens.platforms.base import Region
from tilelens.rules.board import WALL_CELL, Board, Tile
from tilelens.rules.profile import BLANK
from tilelens.solver.movegen import Move
from tilelens.state.names import square_name
from tilelens.vision.recognizer import UNSEEN, Reading

Point = tuple[float, float]
Square = tuple[int, int]

UNCLEAR = ""
# what a letter can look like while something hides a part of it
PART_OF = {
    "B": "IPR",
    "D": "I",
    "E": "FIL",
    "F": "I",
    "G": "C",
    "H": "I",
    "K": "I",
    "L": "I",
    "M": "IN",
    "N": "I",
    "O": "C",
    "P": "FI",
    "Q": "CO",
    "R": "IP",
    "T": "I",
    "U": "IJ",
    "W": "V",
}
MORE_LIE = "The board shows more tiles of this play than left your rack"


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
    # a capital letter, a small one for a blank, BLANK for no letter, UNCLEAR if it is hard to read.
    # A look that cannot tell a blank with a letter from another tile shows a capital letter
    tiles: dict[Square, str] = field(default_factory=dict)
    rack: tuple[RackTile, ...] = ()
    covered: int = 0  # more rack tiles, which something hides in part
    # the best letter for an unclear tile: a tile of an open turn has a colour of its own
    guesses: dict[Square, str] = field(default_factory=dict, compare=False)
    # the middle of a rack tile that the game holds selected after a click, if a look can tell
    picked: Point | None = None
    # the middle of the whole rack with its empty places, and the width of one tile, if a look
    # can tell
    whole_rack: tuple[Point, float] | None = None
    # the middle of each letter that the look shows in the game's list of letters for a blank
    letters: dict[str, Point] = field(default_factory=dict)


@dataclass(frozen=True)
class Step:
    square: Square
    letter: str
    blank: bool
    start: Point
    end: Point


def view_of(
    reading: Reading,
    frame_size: tuple[int, int],
    region: Region,
    laid: dict[Square, str | None] | None = None,
) -> View:
    """`laid` is for a reader that leaves out the tiles of an open turn: what it sees on each
    square of the play, None if that is no tile."""
    laid = laid or {}
    sx, sy = region.width / frame_size[0], region.height / frame_size[1]
    squares, tiles, guesses = {}, {}, {}
    for r, row in enumerate(reading.cells):
        for c, cell in enumerate(row):
            if cell.state == UNSEEN:
                continue
            x, y = reading.grid.cell_center(r, c)
            squares[(r, c)] = (region.x + x * sx, region.y + y * sy)
            if cell.letter or cell.blank or cell.uncertain:
                shown = BLANK if not cell.letter else UNCLEAR if cell.uncertain else cell.letter
                tiles[(r, c)] = shown.lower() if cell.blank else shown
                if cell.uncertain and cell.letter:
                    guesses[(r, c)] = cell.letter
    for square, shown in laid.items():
        if tiles.get(square, UNCLEAR) not in (UNCLEAR, BLANK):
            continue
        tiles.pop(square, None)
        guesses.pop(square, None)
        if shown is not None:
            x, y = reading.grid.cell_center(*square)
            squares[square] = (region.x + x * sx, region.y + y * sy)
            tiles[square] = shown
    rack = []
    for tile in reading.rack:
        x, y, w, h = tile.rect
        letter = UNCLEAR if tile.uncertain else BLANK if tile.blank else tile.letter or UNCLEAR
        at = (region.x + (x + w / 2) * sx, region.y + (y + h / 2) * sy)
        rack.append(RackTile(letter, at, w * sx))
    pitch = reading.grid.pitch_x * sx
    return View(squares, pitch, tiles, tuple(rack), reading.rack_covered, guesses)


def plan(
    play: Move,
    board: Board,
    rack: Counter,
    view: View,
    unread: int = 0,
    covered: int = 0,
    mine: Collection[Square] = (),
) -> list[Step]:
    """The tiles of the play that are not on their squares yet, with the way for each one.

    Blanks come last, because the game then asks for their letter. The others are taken from the
    right end of the rack: a rack that closes its gaps to the left keeps the rest in place. For a
    rack that moves in another way, make the plan again from the next look and use its first step.

    `unread` and `covered` are how many rack tiles were unclear or hidden in part when the play was
    found: `rack` does not have them. `mine` are the squares for which the hand itself took a tile
    out of the rack. Raises CannotPlace if the view does not show the position of the play.
    """
    own = {(t.row, t.col): t for t in play.tiles}
    _same_board(own, board, view)
    seen = Counter(t.letter for t in view.rack if t.letter != UNCLEAR)
    gone, missing = rack - seen, rack.total() + unread + covered - len(view.rack)
    out = missing - view.covered  # so many can lie on the board
    todo, lying, unclear, wrong = [], Counter(), [], []
    sure = set(mine)  # squares whose tile is known, whatever a misread one shows
    for square, tile in own.items():
        name = square_name(*square)
        if square not in view.squares:
            raise CannotPlace(f"Square {name} is not in view")
        shown = view.tiles.get(square)
        if shown is None:
            todo.append(tile)
        elif shown in (UNCLEAR, BLANK):
            unclear.append(tile)
        elif shown.upper() == tile.letter:
            if shown != tile.letter and not tile.blank:
                raise CannotPlace(blank_on(square, tile.letter))
            lying[_kind(tile)] += 1
            others = (k for k in gone if k != tile.letter)
            if shown != tile.letter or not any(_can_show(k, shown) for k in others):
                sure.add(square)
        elif tile.blank or shown not in PART_OF.get(tile.letter, ""):
            raise CannotPlace(shows_other(square, shown, tile.letter))
        else:
            wrong.append((tile, shown))
    loose = gone - Counter(_kind(own[square]) for square in sure)
    for tile, shown in wrong:
        # the letter was misread if exactly its tile left a rack that is read in full
        whole = not (unread or covered or view.covered) and seen.total() == len(view.rack)
        # another tile that the player laid can look like this, for example a blank
        if (tile.row, tile.col) not in mine:
            whole = whole and not any(_can_show(k, shown) for k in loose if k != tile.letter)
        if not whole or gone[tile.letter] <= lying[tile.letter] or gone[shown] > lying[shown]:
            raise CannotPlace(shows_other((tile.row, tile.col), shown, tile.letter))
        lying[tile.letter] += 1
    for tile in unclear:
        # a tile that was just laid can be hard to read, but its letter left the rack
        if gone[_kind(tile)] <= lying[_kind(tile)] or lying.total() >= out:
            raise CannotPlace(f"Square {square_name(tile.row, tile.col)} is hard to read")
        lying[_kind(tile)] += 1
    if (seen + lying - rack).total() > unread + covered or out < 0:
        raise CannotPlace("The rack has changed")
    if lying.total() > out:
        raise CannotPlace(MORE_LIE)
    if (strayed := out - lying.total()) > 0:
        raise CannotPlace(
            "A tile of your rack lies on another square. Take it back"
            if strayed == 1
            else f"{strayed} tiles of your rack lie on other squares. Take them back"
        )
    free = sorted(view.rack, key=lambda t: t.at[0])
    steps = []
    for tile in todo:
        found = next((t for t in reversed(free) if t.letter == _kind(tile)), None)
        if found is None:
            what = "A blank" if tile.blank else tile.letter
            raise CannotPlace(f"{what} is not in the rack, or it is hard to read")
        free.remove(found)
        square = (tile.row, tile.col)
        steps.append(Step(square, tile.letter, tile.blank, found.at, view.squares[square]))
    return sorted(steps, key=lambda s: (s.blank, -s.start[0]))


def astray(square: Square) -> str:
    return f"The tile on {square_name(*square)} is not part of this play. Take it back"


def shows_other(square: Square, shown: str, letter: str) -> str:
    return f"Square {square_name(*square)} shows {shown.upper()}, not {letter}"


def blank_on(square: Square, letter: str) -> str:
    name = square_name(*square)
    return f"The blank on {name} lies where the {letter} of your rack belongs. Take it back"


def _can_show(kind: str, shown: str) -> bool:
    return kind in (BLANK, shown) or shown in PART_OF.get(kind, "")


def _kind(tile: Tile) -> str:
    return BLANK if tile.blank else tile.letter


def _same_board(own: Collection[Square], board: Board, view: View) -> None:
    for square in view.squares:
        was, shown = board.get(*square), view.tiles.get(square)
        if square in own or was == WALL_CELL:
            continue
        if was is None:
            if shown not in (None, UNCLEAR, BLANK):
                raise CannotPlace(astray(square))
        elif shown is None or shown.upper() not in (was[0], UNCLEAR, BLANK):
            raise CannotPlace("The board has changed")
