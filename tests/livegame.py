"""A small word game for the live loop, without pictures.

A frame is only a number, and the readers here know what that frame shows. They have the kinds of
memory that the real readers have: answers kept with a square and the shape on it, and printed
numbers that were read before. So a random game takes milliseconds.
"""

import random
from collections import Counter
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
from conftest import make_profile

from tilelens.rules.board import Board, rack_to_str
from tilelens.rules.lexicon import Lexicon
from tilelens.solver.movegen import MoveGenerator
from tilelens.state.controller import WAITING, LiveController
from tilelens.state.phase import phase_of
from tilelens.state.worker import InlineSolver
from tilelens.vision.grid import Grid
from tilelens.vision.recognizer import (
    COMMITTED,
    OTHER_COLOR,
    RECENT,
    SCALE_CHANGED,
    TENTATIVE,
    UNKNOWN,
    UNSEEN,
    CellFix,
    CellRead,
    RackRead,
    Reading,
)

PROFILE = make_profile()
VALUES = PROFILE.letter_values
WORDS = """AT TA CAT ACT TAC CATS SCAT CAST COT TO SO OS AS TAO OAT OATS COAT COATS TACO TACOS
COST COTS SOT OAST ASCOT OCA CO AX OX SAX SOX COX TAX COAX"""
LEX = Lexicon.from_words(WORDS.split())
W, H = PROFILE.width, PROFILE.height
RACK = 5
BAG = "AAACCOOOSSTTTX"
LOOKS = {"A": "O", "O": "C", "C": "O", "S": "X", "T": "X", "X": "T"}
NEAR, FAR = 60, 30  # pixels per square; printed numbers cannot be read from afar


class Search:
    """The real move search, which solves each position only once."""

    def __init__(self):
        self.gen = MoveGenerator(PROFILE, LEX, use_cache=False)
        self.known = {}

    def solve(self, board, rack, top_k=3, should_stop=None):
        key = board, rack_to_str(rack), top_k
        if key not in self.known:
            self.known[key] = self.gen.solve(board, rack, top_k)
        return self.known[key]


SEARCH = Search()


class SlowSolver(InlineSolver):
    """Answers some looks later: the first plays, and the longer list some looks after them. A
    search that has started ends even if it is cancelled."""

    def __init__(self, delay):
        super().__init__(SEARCH)
        self.delay, self.running, self.left = delay, None, 0
        self.first = False

    def poll(self):
        if self.running is None:
            self.running, self._pending, self.left = self._pending, None, self.delay
            self.first = self.delay > 0
        if self.running is None or self.left > 0:
            self.left -= 1
            return []
        waiting, self._pending = self._pending, self.running
        (out,) = super().poll()
        self._pending = waiting
        if self.first and len(out.result.moves) > 3:
            self.first, self.left = False, self.delay
            return [replace(out, result=replace(out.result, moves=out.result.moves[:3], more=True))]
        self.running = None
        return [out]


@dataclass(frozen=True)
class Tile:
    id: int
    letter: str
    blank: bool = False
    value: int | None = None  # the printed number, if it is not the letter's own
    doubt: str = ""  # "letter": unclear; "blank": may be a blank
    far: str = ""  # the same from afar; "look": reads as another letter without a doubt


@dataclass(frozen=True)
class View:
    tiles: tuple = ()  # (square, tile, submitted)
    rack: tuple = ()
    fresh: frozenset = frozenset()  # squares of the last move
    dim: frozenset = frozenset()  # tiles that are unclear for a moment
    over: tuple = ()  # squares under a tile in the player's hand
    far: bool = False
    window: tuple = (0, 0, H - 1, W - 1)
    hidden: bool = False
    resized: bool = False
    place: tuple = (0, 0)  # of the board, in pixels
    label: tuple | None = None  # an empty square that looks a little like a letter
    top: Tile | None = None  # the tile in the hand, if it lies exactly over that square
    cut: tuple | None = None  # a square under it that shows a part of a tile, like another letter

    def sees(self, square):
        r0, c0, r1, c1 = self.window
        return r0 <= square[0] <= r1 and c0 <= square[1] <= c1

    def clear(self, square, tile):
        return self.sees(square) and not self.doubt(tile) and square not in self.over

    def doubt(self, tile):
        return "letter" if tile.id in self.dim else (self.far and tile.far) or tile.doubt


class Known(NamedTuple):
    """A tile that the loop read clearly, or that the player named."""

    tile: Tile
    number: int | None
    far: bool


class Reader:
    """Like the calibrated reader: the board stays in place, the last move has a highlight and a
    tile that is not submitted has a color of its own. The reader can know that color or not."""

    tracks_view = False

    def __init__(self, shots, knows_color=True):
        self.shots = shots
        self.knows_color = knows_color
        self.cal = SimpleNamespace(
            image_size=(16, 16),
            grid=Grid(0, 0, 16 / W, 16 / H, H, W),
            rack_band=(0, 0, 16, 16),
            masks=[],
        )
        self.locates = 0
        self.taught = set()
        self.numbers = set()  # the tiles whose printed number was read
        self.most = None  # copies of a letter in the set; more of them need a check
        self.says = None  # or the warnings that another reader gave

    def view(self, frame):
        return self.shots[int(frame[0, 0, 0]) * 256 + int(frame[0, 0, 1])]

    def read(self, frame):
        view = self.view(frame)
        pitch = FAR if view.far else NEAR
        cells = [
            [CellRead(state=None if view.sees((r, c)) else UNSEEN) for c in range(W)]
            for r in range(H)
        ]
        out = Reading(cells, [], Grid(*view.place, pitch, pitch, H, W), not view.hidden, 0.0)
        out.base_values = VALUES
        if view.hidden:
            return out
        for square, tile, submitted in view.tiles:
            if view.sees(square) and square not in view.over:
                cells[square[0]][square[1]] = self.cell(view, square, tile, submitted)
        for r, c in (*view.over, *([view.label] if view.label else [])):
            if view.sees((r, c)):
                look = "SO" if (r, c) in view.over else "XS"
                cells[r][c] = CellRead(look[0], False, COMMITTED, True, "unclear", 0.5, (*look,))
                if view.top and (r, c) in view.over:
                    cells[r][c] = self.cell(view, (r, c), view.top, True)
                elif view.cut and (r, c) == view.cut[0]:
                    cells[r][c] = CellRead(view.cut[1], False, COMMITTED, False, "", 0.99)
        for i, tile in enumerate(view.rack):
            out.rack.append(self.slot(view, i, tile))
        if self.says is not None:
            out.warnings = self.says
        elif self.most is not None:
            tiles = [tile for row in (*cells, out.rack) for tile in row if not tile.uncertain]
            letters = Counter(tile.letter for tile in tiles if tile.letter)
            out.warnings = [f"too many {ch}" for ch, n in letters.items() if n > self.most]
            out.warnings += [SCALE_CHANGED] * view.resized
        return out

    def cell(self, view, square, tile, submitted):
        state = COMMITTED if submitted else TENTATIVE
        if submitted and square in view.fresh:
            state = RECENT
        doubt = view.doubt(tile)
        if tile.id in self.taught and doubt == "letter":
            doubt = ""
        cell = self.show(tile, doubt, state)
        if submitted or self.knows_color:
            return cell
        why = cell.reason if doubt == "letter" else OTHER_COLOR
        return replace(cell, state=UNKNOWN, uncertain=True, only_blank=False, reason=why)

    @staticmethod
    def show(tile, doubt, state):
        look = LOOKS[tile.letter]
        if doubt == "letter":
            why = "letter is unclear"
            return CellRead(look, tile.blank, state, True, why, 0.5, (look, tile.letter))
        if doubt == "blank":
            best = tile.letter, look
            read = CellRead(tile.letter, True, state, True, "possible blank", 0.99, best)
            return replace(read, blank_unsure=True, only_blank=True)
        if doubt == "look":
            return CellRead(look, tile.blank, state, False, "", 0.95, (look, tile.letter))
        return CellRead(tile.letter, tile.blank, state, False, "", 0.99, (tile.letter, look))

    def slot(self, view, i, tile):
        rect = (i * 12, 0, 10, 10)
        if tile.letter == "?":
            return RackRead(None, True, rect=rect)
        look = LOOKS[tile.letter]
        if view.doubt(tile) and tile.id not in self.taught:
            why = "letter is unclear"
            return RackRead(look, False, True, why, rect, 0.5, (look, tile.letter))
        return RackRead(tile.letter, False, False, "", rect, 0.99, (tile.letter, look))

    def learn_from_corrections(self, frame, reading, board_fixes, rack_fixes=None):
        view = self.view(frame)
        for square, _ in board_fixes.items():
            self.taught |= {t.id for sq, t, _ in view.tiles if sq == square}
        for i in rack_fixes or {}:
            self.taught.add(view.rack[i].id)


class ViewReader(Reader):
    """Like the reader that finds the board itself: the view zooms and moves, placed tiles look
    like played ones, and numbers are printed on them."""

    tracks_view = True

    def __init__(self, shots, blind=False):
        super().__init__(shots)
        self.blind = blind  # it reads no letter on a square under a tile in the player's hand
        self.fixes, self.stamps, self.seen = {}, {}, None
        self.unconfirmed = set()  # the numbers since the last confirmed look

    def is_aligned(self, frame):
        view = self.view(frame)
        return self.seen == (view.far, view.window, view.place)

    def read(self, frame):
        view = self.view(frame)
        if self.seen != (view.far, view.window, view.place):
            self.locates += 1
        self.seen = (view.far, view.window, view.place)
        reading = super().read(frame)
        for r, c in view.over if self.blind and not view.top else ():
            if view.sees((r, c)) and reading.cells[r][c].uncertain:
                reading.cells[r][c] = CellRead(state=UNSEEN, under=True)
        if any(gone(reading.cells[r][c], letter) for (r, c), letter in self.unconfirmed):
            for shape in self.unconfirmed:
                self.stamps.pop(shape, None)
            self.unconfirmed.clear()
        return reading

    def cell(self, view, square, tile, submitted):
        shape = (square, tile.letter)
        if shape in self.fixes:
            letter, blank = self.fixes[shape]
            cell = CellRead(letter, blank, COMMITTED, letter_score=1.0)
        else:
            cell = self.show(tile, view.doubt(tile), COMMITTED)
        if cell.uncertain or cell.blank or cell.letter != tile.letter:
            return cell
        if not view.far:
            if shape not in self.stamps or self.stamps[shape] != tile.value:
                self.unconfirmed.add(shape)
            self.stamps[shape] = tile.value
            self.numbers.add((tile.id, tile.value))
        cell.value = self.stamps.get(shape)
        cell.own_value = shape in self.stamps and cell.value is None
        return cell

    def learn_from_corrections(self, frame, reading, board_fixes, rack_fixes=None):
        view = self.view(frame)
        for square, fix in board_fixes.items():
            shapes = [(sq, t.letter) for sq, t, _ in view.tiles if sq == square]
            self.fixes.update(dict.fromkeys(shapes, fix))
        for i in rack_fixes or {}:
            self.taught.add(view.rack[i].id)

    def board_confirmed(self, reading, guessed=()):
        for shape in [s for s in self.unconfirmed if s[0] not in guessed]:
            cell = reading.cells[shape[0][0]][shape[0][1]]
            if cell.letter == shape[1] and not cell.uncertain:
                self.unconfirmed.remove(shape)
        for memory in (self.fixes, self.stamps):
            for shape in [k for k in memory if reading.cells[k[0][0]][k[0][1]] == CellRead()]:
                del memory[shape]

    def new_game(self):
        self.fixes.clear()
        self.stamps.clear()
        self.unconfirmed.clear()


def shown(snap):
    """All that the player sees of a snapshot."""
    result = snap.result
    moves = None if result is None else [(m.tiles, m.score) for m in result.moves]
    return {
        "phase": (snap.status, snap.detail, phase_of(snap).label),
        "board": snap.board,
        "rack": snap.rack,
        "plays": moves,
        "coverage": snap.coverage,
        "asks": [(kind, where) for kind, where, *_ in snap.unsure],
        "notice": snap.notice[:4],  # which of the letters it names is not important
        "held": snap.held,
    }


class Game:
    """Plays random events on a table and shows each one to a controller. With checks, the reader
    warns about some positions, so the player has to use the check window. With more, there are
    also events in which nothing is played, and a play is taken back in a near view."""

    def __init__(
        self,
        seed,
        follows,
        equal_frames=0.5,
        checks=False,
        more=False,
        knows_color=True,
        blind=False,
    ):
        self.rng = random.Random(seed)
        self.follows = follows
        self.blind = blind
        self.equal_frames = equal_frames
        self.checks = checks
        self.more = more
        self.place, self.label, self.top, self.cut = (0, 0), None, None, None
        self.resized = False
        self.checking = None, None  # a reading that needs a check, and its view
        self.checked = ()  # the position that the player checked, then and when it was applied
        self.log = []
        self.shots = []
        self.time = 100.0
        self.frame = None
        self.ids = 0
        self.epoch = 0  # counts the times that tiles left the board
        self.old = {}  # square: Known
        self.lately = {}  # those that it read since a tile was last seen to go
        self.printed = {}  # square: tile, of the numbers that were close enough to read
        self.answered = {}  # tile id: epoch in which the player named it
        self.numbers = {}  # tile id and number: epoch in which the loop saw it
        self.asked, self.asking, self.asked_far = {}, (), False
        self.on_board = set()
        self.base = self.confirmed = None  # the position that the loop confirmed last
        self.at = None  # and the table then
        self.held = None
        self.counted = False  # the loop knew all tiles before the player put some down
        self.faults = []
        self.lost = 0  # answers that still applied when the loop asked again
        self.board, self.placed, self.hand = {}, {}, None
        self.fresh, self.dim, self.over = frozenset(), frozenset(), ()
        self.far, self.window, self.hidden = False, View.window, False
        self.rack, self.last_play = self.deal(RACK), None
        see = ViewReader(self.shots, blind) if follows else Reader(self.shots, knows_color)
        self.reader = see
        self.reader.most = 3 if checks else None
        self.ctrl = self.controller(self.reader, self.rng.choice((0, 0, 1, 3)))

    def controller(self, reader, delay=0):
        source = SimpleNamespace(grab=lambda: self.frame)
        return LiveController(
            source, reader, SlowSolver(delay), PROFILE, "v", clock=lambda: self.time, lexicon=LEX
        )

    # the table

    def tile(self, letter, blank=False, played=False):
        self.ids += 1
        roll, far = self.rng.random(), self.rng.random()
        if not played:
            return Tile(self.ids, letter, doubt="letter" if roll < 0.04 and letter != "?" else "")
        doubt = "letter" if roll < 0.1 else "blank" if roll < (0.5 if blank else 0.15) else ""
        kinds = {0: "letter", 1: "look", 2: "blank"}
        return Tile(
            self.ids,
            letter,
            blank,
            None if blank else self.rng.choice((None, 2, 3, 6)) or None,
            doubt,
            doubt or kinds.get(int(far * 20), ""),
        )

    def played(self, letter, blank=False):
        tile = self.tile(letter, blank, played=True)
        return replace(tile, value=tile.value and tile.value * VALUES[letter])

    def deal(self, n):
        return [
            self.tile("?" if self.rng.random() < 0.06 else self.rng.choice(BAG)) for _ in range(n)
        ]

    def view(self):
        tiles = [(sq, t, True) for sq, t in self.board.items()]
        tiles += [(sq, t, self.follows) for sq, t in self.placed.items()]
        return View(
            tuple(sorted(tiles, key=lambda x: x[0])),
            tuple(self.rack),
            frozenset() if self.follows else self.fresh,
            self.dim,
            self.over,
            self.far,
            self.window,
            self.hidden,
            self.resized,
            self.place,
            self.label if self.free(self.label) else None,
            self.top,
            self.cut,
        )

    def free(self, square):
        """Labels of the board are seen away from the tiles."""
        there = {*self.board, *self.placed, *self.over}
        return len(self.board) > 1 and square and not there & {square, *beside(square)}

    def moves(self, rack):
        cells = [[None] * W for _ in range(H)]
        for (r, c), t in self.board.items():
            cells[r][c] = (t.letter, t.blank)
        return sorted(SEARCH.gen.all_moves(Board(W, H, cells), rack))

    # what the controller sees

    def show(self, frames=None, least=1):
        """Let the controller look at the table some times."""
        view = self.view()
        still = self.rng.random() < self.equal_frames
        looks = self.rng.choice((1, 1, 2, 3, 4, 8, 20)) if frames is None else frames
        for _ in range(max(looks, least)):
            if not still or not self.shots or self.shots[-1] != view:
                self.shot(view)
            self.look(view)

    def rest(self):
        """The player needs more than three looks for the next move. The loop does not count what
        is shorter."""
        self.show(least=4)

    def shot(self, view):
        self.shots.append(view)
        n = len(self.shots) - 1
        self.frame = np.full((16, 16, 3), 20 + n * 37 % 200, np.uint8)
        self.frame[0, 0] = n // 256, n % 256, 0

    def look(self, view):
        self.time += 0.1
        self.ctrl.tick()
        self.note(view)

    def note(self, view):
        """What the loop may keep: tiles it showed rightly, and numbers it could read."""
        ctrl, snap = self.ctrl, self.ctrl.snapshot
        if snap.reading is not self.checking[0]:
            self.checking = snap.reading, view
        if not view.hidden and not ctrl.paused:
            now = {t.id for _, t, submitted in view.tiles if submitted}
            if self.on_board - now:
                self.epoch += 1
            self.on_board = now
            clear = {sq: t for sq, t, _ in view.tiles if view.clear(sq, t)}
            there = {sq for sq, *_ in view.tiles}
            for sq, t in [x for x in self.printed.items() if view.sees(x[0])]:
                if sq not in there or clear.get(sq, t).letter != t.letter:
                    self.printed = {}
            self.printed.update({} if view.far else clear)
        if snap.unsure is not self.asking:
            self.asking, self.asked_far = snap.unsure, view.far
            squares = {sq: t for sq, t, _ in view.tiles}
            self.asked = {
                (kind, where): view.rack[where] if kind == "rack" else squares.get(where)
                for kind, where, *_ in snap.unsure
            }
            for kind, where, _, answers in snap.unsure:
                tile = self.asked[kind, where]
                if tile and where not in view.over and self.name(tile) not in answers:
                    self.faults.append(f"{answers} are offered at {where}, not {self.name(tile)}")
        if self.held is not None and (snap.held is None or self.position() != self.held[:2]):
            misread = any(view.doubt(t) == "look" for _, t, _ in view.tiles)
            now = self.position() == self.held[:2] and not self.renumbered(view)
            if snap.held is None and now and not misread and not self.at_edge(view):
                self.faults.append("a hold ended by itself")
            self.held = None if snap.held is None else self.held
        if ctrl.last_confirmed is self.confirmed:
            return
        self.confirmed = ctrl.last_confirmed
        if self.other_board(view, self.old):
            now = {sq: t.id for sq, t, _ in view.tiles}
            self.old = {sq: x for sq, x in self.old.items() if x.tile.id == now.get(sq)}
            self.numbers = {}
        if self.other_board(view, self.lately):
            self.lately = {}
        near = {sq: t for sq, t, _ in view.tiles if not view.far and view.clear(sq, t)}
        misread = [sq for sq, t in near.items() if t.far == "look" and sq not in self.old]
        if misread and len(misread) >= len(near.keys() & self.old.keys()):
            # from afar they looked like other tiles: it can be another game
            self.lately, self.numbers = {}, {}
        if self.confirmed is None:
            return
        board, rack, _ = self.confirmed
        before = self.base[0] if self.base else board
        self.base, self.seen = (board, rack), view
        whole = not self.hand and not self.placed
        for r, c in ((r, c) for r in range(H) for c in range(W) if not board.is_unknown(r, c)):
            tile = self.board.get((r, c))
            whole = whole and board.cells[r][c] == (tile and face(tile))
        self.at = self.position() if whole else None
        if not self.placed:
            self.counted = len(view.rack) == RACK
        clear = {
            sq: t
            for sq, t, _ in view.tiles
            if view.clear(sq, t) or (view.sees(sq) and sq in self.old and t.id in self.answered)
        }
        read = {(t.row, t.col): (t.letter, t.blank) for t in board.tiles()}
        there = {sq for sq, *_ in view.tiles} | set(view.over)
        asks = {where for kind, where, *_ in snap.unsure if kind == "cell"}
        for sq, t in clear.items():
            if read.get(sq) == face(t):
                # a number can also be known from a near look that was not confirmed
                was = self.old.get(sq, Known(t, None, view.far))
                known = not view.far or board.stamp(*sq) == t.value
                far = was.far if face(was.tile) == face(t) else view.far
                self.old[sq] = Known(t, t.value if known else was.number, far)
                self.lately |= {sq: self.old[sq]} if view.clear(sq, t) else {}
                if not view.far:
                    self.numbers[t.id, t.value] = self.epoch
            elif not view.clear(sq, t):
                self.lost += 1
            elif (sq in self.old and (self.alike(view, self.old[sq], t) or self.in_hand(t))) or (
                sq in asks and self.disputed(view, sq, t)
            ):
                continue
            elif sq in self.board and any(n in there for n in beside(sq)):
                self.faults.append(f"confirmed {read.get(sq)} at {sq}, which shows {face(t)}")
        for sq in read:
            stays = sq == view.label and before.get(*sq) == read[sq]  # it can look like that tile
            if view.sees(sq) and sq not in there and not stays:
                self.faults.append(f"confirmed {read[sq]} at {sq}, which is empty")

    @staticmethod
    def name(tile):
        return tile.letter.lower() if tile.blank else tile.letter

    def disputed(self, view, sq, tile):
        """How a clear tile looks if it can also be the tile that the loop knows, from another
        zoom. Then the loop may ask which of them it is."""
        known = self.ctrl.memory.tiles.get(sq)
        look = LOOKS[tile.letter]
        seen = look if view.doubt(tile) == "look" else tile.letter
        if view.doubt(tile) not in ("", "look") or known is None:
            return ""
        if known.size == (FAR if view.far else NEAR) or known.letter not in (tile.letter, look):
            return ""
        return "blank" if seen == known.letter else "letter"

    def renumbered(self, view):
        """A near view shows that the confirmed numbers are another game's."""
        board, near = self.base[0], not view.far
        clear = [(sq, t) for sq, t, _ in view.tiles if near and view.clear(sq, t)]
        return any(board.stamp(*sq) not in (None, t.value) for sq, t in clear)

    def position(self):
        """The board and all of the player's tiles, wherever they are."""
        mine = Counter(t.letter for t in self.rack + ([self.hand] if self.hand else []))
        mine += Counter("?" if t.blank else t.letter for t in self.placed.values())
        return {sq: face(t) for sq, t in self.board.items()}, mine

    # events

    def step(self):
        events = [
            (self.they_play, 5),
            (self.i_play, 6),
            (self.exchange, 1.5),
            (self.undo, 1),
            (self.lift, 2),
            (self.shuffle, 0.5),
            (self.hold, 2),
            (self.answer, 5),
            (self.blur, 2),
            (self.pause, 1),
            (self.cover, 1),
            (self.new_game, 1),
            (self.rescan, 0.5),
        ]
        if self.follows:
            events.append((self.zoom, 4))
        if self.checks:
            events += [(self.check, 20), (self.resize, 3)]
        if self.more:
            events += [(self.slide, 3), (self.mark, 2), (self.blink, 3), (self.drag, 3)]
        if self.more and self.follows:
            events += [(self.undo_near, 4), (self.hover, 3)]
        event = self.rng.choices([e for e, _ in events], [w for _, w in events])[0]
        self.log.append(event.__name__)
        event()

    def put(self, move):
        return {(t.row, t.col): self.played(t.letter, t.blank) for t in move}

    def they_play(self, show=True):
        moves = self.moves(Counter(self.rng.choice(BAG) for _ in range(4)))
        moves = [m for m in moves if not any((t.row, t.col) in self.placed for t in m)]
        if not moves:
            return
        move = self.rng.choice(moves)
        tiles = self.put(move)
        self.last_play = dict(tiles), None
        self.fresh = frozenset()
        for square, tile in tiles.items() if show and self.rng.random() < 0.3 else ():
            self.board[square] = tile
            self.fresh |= {square}
            self.show(self.rng.randint(1, 3))
        self.board.update(tiles)
        self.fresh = frozenset(tiles)
        if show:
            self.show()

    def i_play(self):
        self.recall()
        before = list(self.rack)
        moves = self.moves(Counter(t.letter for t in self.rack))
        if not moves:
            return self.exchange()
        for t in self.rng.choice(moves):
            want = "?" if t.blank else t.letter
            self.rack.remove(next(x for x in self.rack if x.letter == want))
            if self.rng.random() < 0.5:
                self.show(self.rng.randint(1, 4))
            self.placed[(t.row, t.col)] = replace(self.played(t.letter, t.blank), value=None)
            if self.rng.random() < 0.7:
                self.show(self.rng.randint(1, 4))
        self.show()
        end = self.rng.random()
        if end < 0.2:
            self.recall()
            self.show()
        elif end < 0.9:
            self.submit(before)

    def recall(self):
        """Take the tiles that were not submitted back into the rack. The next tile comes later
        than in three looks: nobody is faster, and the loop does not count shorter events."""
        placed = self.placed
        self.rack += [self.tile("?" if t.blank else t.letter) for t in placed.values()]
        self.rack += [self.hand] if self.hand else []
        self.placed, self.hand, self.over, self.cut = {}, None, (), None
        view = self.view()
        for _ in range(4 if placed else 0):
            self.shot(view)
            self.look(view)

    def submit(self, before):
        tiles = {
            sq: t if t.blank else replace(t, value=self.played(t.letter).value)
            for sq, t in self.placed.items()
        }
        self.board.update(tiles)
        self.fresh, self.last_play, self.placed = frozenset(tiles), (dict(tiles), before), {}
        for tile in self.deal(len(before) - len(self.rack)):
            if self.rng.random() < 0.4:
                self.show(self.rng.randint(1, 4))
            self.rack.append(tile)
        self.rest()

    def exchange(self):
        self.recall()
        n = self.rng.randint(1, max(1, len(self.rack)))
        old = Counter(t.letter for t in self.rack)
        while True:
            rack = self.rack[n:] + self.deal(n)
            if Counter(t.letter for t in rack) != old:
                break
        if self.rng.random() < 0.5:
            self.rack = self.rack[n:]
            self.show()
        self.rack = rack
        self.rest()

    def undo(self):
        """The last play is taken back."""
        self.recall()
        if self.last_play is None:
            return
        tiles, rack = self.last_play
        self.last_play = None
        if any(self.board.get(sq) != t for sq, t in tiles.items()):
            return
        for square in tiles:
            del self.board[square]
        self.rack, self.fresh, self.counted = rack or self.rack, frozenset(), False
        self.rest()

    def lift(self):
        """A tile is in the player's hand, sometimes over the board."""
        self.recall()
        if not self.rack:
            return
        self.hand = self.rack.pop(self.rng.randrange(len(self.rack)))
        for _ in range(self.rng.randint(1, 2)):
            self.move_hand()
            self.show()
        self.over, self.cut = (), None
        if self.rng.random() < 0.6:
            self.recall()
        self.show()

    def move_hand(self):
        """The tile in the hand lies over up to 2 x 2 squares. What is in view of one of them can
        look like another letter without a doubt, if another one was clear and now is not."""
        r, c = self.rng.randrange(H - 1), self.rng.randrange(W - 1)
        around = [(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)]
        self.over, self.cut = tuple(around[: self.rng.choice((0, 0, 1, 2, 4))]), None
        inside = [sq for sq in self.over if View(window=self.window).sees(sq)]
        if len(inside) > 1 and self.rng.random() < 0.5:
            square = self.rng.choice(inside)
            under = self.board.get(square)
            others = [
                ch for ch in BAG if not under or ch not in (under.letter, LOOKS[under.letter])
            ]
            letter, view = self.rng.choice(others), self.view()
            doubted = {sq for sq, tile in self.board.items() if view.doubt(tile)} | {self.label}
            if {*inside} - {square} - doubted:
                self.cut = square, letter

    def drag(self):
        """The player moves a tile over the board and puts it back. The plays stay in view, also
        while it rests over empty squares."""
        settled, before = self.settled(), shown(self.ctrl.snapshot)
        odd = before["asks"] or self.ctrl.last_reading.warnings
        if not settled or before["plays"] is None or odd or not self.rack:
            return
        self.hand = self.rack.pop(self.rng.randrange(len(self.rack)))
        for _ in range(4):
            self.move_hand()
            empty = all(self.view().sees(sq) and sq not in self.board for sq in self.over)
            shows = {*self.over} - {self.label}  # a label looks the same with a tile over it
            looks = self.rng.randint(1, 6)
            self.show(60 if shows and empty and not self.cut else looks)
            if shown(self.ctrl.snapshot)["plays"] != before["plays"]:
                self.faults.append("the plays went while a tile was in the player's hand")
        self.recall()
        self.show()

    def undo_near(self):
        """The last play is taken back while only a part of the board is in view."""
        if self.last_play is not None:
            r, c = self.rng.choice(sorted(self.last_play[0]))
            r, c = min(max(r - 1, 0), H - 4), min(max(c - 1, 0), W - 4)
            self.far, self.window = False, (r, c, r + 3, c + 3)
            self.show()
            self.undo()

    def slide(self):
        """The board moves by less than a square."""
        self.place = self.rng.randint(-20, 20), self.rng.randint(-20, 20)
        self.show()

    def mark(self):
        """From now on, a label can look a little like a letter. The loop sees it with all tiles in
        the rack: later it could not tell it from a tile that is put down."""
        self.recall()
        self.label = self.rng.randrange(H), self.rng.randrange(W)
        self.settled()

    def settled(self):
        """All tiles are in the rack, and the loop had the time to confirm this position."""
        self.show(12)
        return not self.hand and not self.placed and self.at == self.position()

    def blink(self):
        """A tile that the loop knows is hard to read for 0.4 seconds, some times."""
        settled, before = self.settled(), shown(self.ctrl.snapshot)
        known = [t for t in self.rack if not self.view().doubt(t)]
        known += [x.tile for sq, x in self.old.items() if self.board.get(sq) == x.tile]
        odd = before["asks"] or self.ctrl.last_reading.warnings
        if not settled or before["plays"] is None or odd or not known:
            return
        dim = frozenset({self.rng.choice(known).id})
        for _ in range(3):
            self.dim = dim
            self.show(4)
            now, self.dim = shown(self.ctrl.snapshot), frozenset()
            first = now["plays"] and now["plays"][: len(before["plays"])]  # the later ones can come
            if (first, now["asks"]) != (before["plays"], []):
                self.faults.append("the plays went while a known tile was unclear for a moment")
            self.show(self.rng.randint(1, 6))

    def hover(self):
        """The tile in the player's hand lies exactly over a played one."""
        self.recall()
        settled, view = self.settled(), self.view()
        board = self.ctrl.snapshot.board or Board.empty_like(PROFILE)
        there = [sq for sq in self.old if view.sees(sq) and self.board.get(sq) == self.old[sq].tile]
        there = [sq for sq in there if board.get(*sq) == face(self.board[sq])]
        clear = [sq for sq in there if view.clear(sq, self.board[sq]) and not self.old[sq].far]
        letters = [t for t in self.rack if t.letter != "?"]
        if not settled or not letters or len(there) < 4 or len(clear) < 3:
            return  # from afar, too few tiles would look as they did
        self.hand = self.rng.choice(letters)
        self.rack.remove(self.hand)
        self.top, self.over = self.hand, (self.rng.choice(clear),)
        self.show()
        board = self.ctrl.snapshot.board
        if board is not None and board.get(*self.over[0]) != face(self.board[self.over[0]]):
            self.faults.append(f"{self.over[0]} shows the tile in the hand")
        self.top = None
        self.recall()
        self.show()

    def shuffle(self):
        self.rng.shuffle(self.rack)
        self.show()

    def hold(self):
        moves = self.ctrl.snapshot.result.moves if self.ctrl.snapshot.result else ()
        if moves and self.ctrl.hold_move(self.rng.randrange(len(moves))):
            self.held, self.kept = None, self.position()
            if self.position() == self.at:
                self.held = *self.at, shown(self.ctrl.snapshot)["plays"]
        self.show()

    def answer(self):
        """The player names a tile that the panel asks about, as it was when it was asked."""
        snap = self.ctrl.snapshot
        if not snap.unsure or snap.held is not None:
            return
        kind, where, *_ = self.rng.choice(snap.unsure)
        tile = self.asked[kind, where]
        if tile is None or where in self.placed:
            return  # the player's own tile
        if self.ctrl.confirm_tile(kind, where, self.name(tile)):
            self.answered[tile.id] = self.epoch
            if kind == "cell":
                self.lately[where] = self.old[where] = Known(tile, None, self.asked_far)
        self.show()

    def check(self):
        """The player fills in the check window. The game can go on while it is open."""
        asked, view = self.checking
        if asked is None:
            return
        there = {sq: (t, submitted) for sq, t, submitted in view.tiles}
        unclear = {sq: there.get(sq) for sq in asked.uncertain_cells}
        rack = "".join(t.letter for t in view.rack)
        for _ in range(self.rng.choice((0, 0, 1, 2))):
            self.step()
        if self.hand:  # it has to be free to type
            self.recall()
            self.show()
        typed = {sq: x and CellFix(*face(x[0]), played=x[1]) for sq, x in unclear.items()}
        if self.ctrl.apply_corrections(typed, rack=rack, asked=asked):
            self.checked = like(view), like(self.view())
            for sq, (tile, submitted) in ((sq, x) for sq, x in unclear.items() if x):
                self.answered[tile.id] = self.epoch
                if submitted:
                    self.lately[sq] = self.old[sq] = Known(tile, None, view.far)
        self.show()

    def resize(self):
        self.resized = not self.resized
        self.show()

    def blur(self):
        """A tile is hard to read for a moment."""
        tiles = [*self.rack, *self.board.values()]
        self.dim = frozenset({self.rng.choice(tiles).id}) if tiles else frozenset()
        self.show()
        self.dim = frozenset()
        self.show()

    def zoom(self):
        roll = self.rng.random()
        self.far, self.window = roll < 0.4, View.window
        if roll > 0.7:
            r, c = self.rng.randint(0, 3), self.rng.randint(0, 3)
            self.window = (r, c, r + 3, c + 3)
        self.show()

    def unseen(self):
        """What happens while the loop cannot see the table."""
        for _ in range(self.rng.randint(0, 2)):
            roll = self.rng.random()
            if roll < 0.5:
                self.recall()
                self.they_play(show=False)
            elif roll < 0.8:
                self.start()

    def pause(self):
        self.held = None
        self.ctrl.pause()
        self.show(2)
        self.unseen()
        if self.rng.random() < 0.5:
            self.show(2)
        self.ctrl.resume()
        self.show()

    def cover(self):
        self.hidden = True
        self.show()
        self.unseen()
        self.hidden = False
        self.show()

    def rescan(self):
        self.held = None
        self.ctrl.rescan()
        self.show()

    def start(self):
        """Another game: every tile is new, and at least one old square is not as it was."""
        old = {sq: t.letter for sq, t in self.board.items()}
        while True:
            self.recall()
            self.board, self.fresh, self.last_play = {}, frozenset(), None
            for _ in range(self.rng.choice((0, 1, 1, 2, 3))):
                self.they_play(show=False)
            now = {sq: t.letter for sq, t in self.board.items()}
            if not old or any(now.get(sq) != ch for sq, ch in old.items()):
                break
        self.rack, self.counted = self.deal(RACK), False

    def new_game(self):
        self.start()
        self.show()

    # the comparison

    def play(self, most=6):
        """Play up to that many events, and tell what is wrong at the end."""
        self.show()
        for _ in range(self.rng.randint(1, most)):
            self.step()
        self.finish()
        return self.problems()

    def finish(self, whole=True):
        """Leave the table as it is until the loop must have settled."""
        if whole:
            self.window = View.window
        self.show(120)

    def problems(self):
        """Compare the controller with a new one that sees only the last view."""
        view, snap = self.view(), self.ctrl.snapshot
        got, want = shown(snap), self.fresh_look(view)
        if self.held is not None and self.held[:2] == self.position() and got["held"] is None:
            return [*self.faults, "a hold ended"]
        if self.placed:
            # a first look cannot always tell that these are the player's tiles
            if got["phase"][1] == WAITING and (got["plays"] is None or self.waits(view, got)):
                return self.faults
            left_out = self.counted and not self.reader.knows_color
            if left_out and not self.holds(view, got):
                return [*self.faults, "the placed tiles are left out"]
        if got == want or self.waits(view, got) or self.holds(view, got):
            return self.faults
        if like(view) in self.checked:
            sure = self.fresh_look(view, warned=False)
            if got == {**sure, "notice": got["notice"]}:
                return self.faults  # the player said that this position is right
        if got == self.fresh_look(view, lately=True):
            return self.faults  # the loop forgets the tiles when a play is taken back
        if got == self.fresh_look(view, known=False):
            self.lost += 1
            return self.faults
        wrong = [f"{k}: shows {got[k]!r}, not {want[k]!r}" for k in got if got[k] != want[k]]
        return self.faults + wrong

    def fresh_look(self, view, known=True, lately=False, warned=True):
        """What a new controller shows for this view, with what the loop may know: the player's
        answers, and the tiles and numbers from other views of this board. An unclear tile that
        can be the known one can be taken for it, also if that one is another game's, as long as
        nothing in view tells the games apart. A tile that the loop asks about is not known."""
        snap = self.ctrl.snapshot
        board = snap.board or Board.empty_like(PROFILE)
        asks = {where for kind, where, *_ in snap.unsure if kind == "cell"}
        if snap.reading is not None:
            board, asks = snap.reading.placed(), set(snap.reading.uncertain_cells)
        old = self.lately if lately else self.old
        old = {} if not known or self.other_board(view, old) else old
        tiles, numbers = [], {}
        for sq, tile, submitted in view.tiles:
            was = old.get(sq)
            stamp, printed = board.stamp(*sq), (tile.id, tile.value)
            number, passing = was and was.number, self.printed.get(sq, tile)
            open_to_doubt = was and (
                view.doubt(tile) == "letter" or self.alike(view, was, tile) or self.in_hand(tile)
            )
            if sq in asks:
                self.lost += self.answered.get(tile.id) == self.epoch
                if doubt := self.disputed(view, sq, tile):
                    tile = replace(tile, doubt=doubt, far=doubt)
            elif known and tile.id in self.answered and (sq in self.lately or not lately):
                tile = replace(tile, doubt="", far="")
            elif open_to_doubt and face(was.tile) == board.get(*sq):
                tile = Tile(tile.id, *face(was.tile), number)
            if stamp and stamp in (printed[1], number, passing.value):
                numbers[(sq, tile.letter)] = stamp
            elif self.numbers.get(printed) == self.epoch:
                numbers[(sq, tile.letter)] = printed[1]
            tiles.append((sq, tile, submitted))
        rack = tuple(replace(t, doubt="") if t.id in self.reader.taught else t for t in view.rack)
        view = replace(view, tiles=tuple(tiles), rack=rack)
        return shown(self.watch(view, numbers, warned))

    def other_board(self, view, old):
        """A square that showed a tile clearly is empty now, or clearly shows another tile or
        number, or a tile that is not submitted."""
        tiles = {sq: (t, submitted) for sq, t, submitted in view.tiles}
        out = len(view.rack) < RACK
        for sq, was in old.items():
            t, submitted = tiles.get(sq, (None, False))
            if view.sees(sq) and not submitted:
                return True
            if not view.sees(sq) or sq in view.over or view.doubt(t) in ("letter", "look"):
                continue
            # from afar it can be one misread tile, or the tile in the player's hand lies there
            similar = view.far != was.far and LOOKS[t.letter] == was.tile.letter
            if not self.alike(view, was, t) and not (out and (similar or self.in_hand(t))):
                return True
            near = self.follows and not view.far and view.clear(sq, t)
            if near and was.number and t.value != was.number:
                return True
        return False

    def in_hand(self, tile):
        """The tile in the player's hand can look like this one, and lie over a known tile."""
        return self.hand is not None and self.hand.letter in ("?", tile.letter)

    def alike(self, view, was, tile):
        """It can be the known tile. A blank can look like a normal tile of the same letter from
        afar, and the reader takes one for the other after the player named it."""
        same = was.tile.letter == tile.letter
        open_blank = view.far or view.doubt(tile) == "blank" or was.tile.id in self.answered
        return face(was.tile) == face(tile) or (same and open_blank)

    def watch(self, view, numbers=None, warned=True):
        shots, frame, time = [view], self.frame, self.time
        color = self.reader.knows_color
        reader = ViewReader(shots, self.blind) if self.follows else Reader(shots, color)
        if self.checks:
            # the reader warns about what it reads, before the loop puts a known tile there
            reader.says = self.reader.read(frame).warnings if warned else []
        if self.follows:
            reader.stamps.update(numbers or {})
        self.frame = np.zeros((16, 16, 3), np.uint8)
        ctrl = self.controller(reader)
        for _ in range(14):
            self.time += 0.1
            ctrl.tick()
        self.frame, self.time = frame, time
        return ctrl.snapshot

    def waits(self, view, got):
        """The plays from before stay until the player submits: tiles are out of the rack, and
        all that is new on the board can be those tiles."""
        if got["phase"][1] != WAITING or self.base is None or not self.mine(view):
            return False
        label = self.new_label(view) and len(view.rack) < self.size()
        if not label and all(self.base[0].get(*sq) for sq, *_ in view.tiles if view.sees(sq)):
            return False  # nothing is new
        return got["plays"] is None or (got["board"], got["rack"]) == self.base

    def mine(self, view):
        """As unsubmitted(), or one tile in the hand makes up to 2 x 2 squares unclear and shows its
        letter on one of them, but not in the color of a tile that was put down. If that color is
        not known, what shows there can be any tile."""
        unclear = {sq for sq, t, _ in view.tiles if view.doubt(t) and view.sees(sq)}
        out = self.base[1] - Counter(t.letter for t in view.rack)
        known = self.reader.knows_color
        put_down = self.placed if known and not self.follows else ()
        named = {
            sq
            for sq, t, _ in view.tiles
            if view.sees(sq) and sq not in unclear and sq not in put_down
            if self.base[0].get(*sq) is None
            and (out["?"] or out[t.letter] or (sq in self.placed and not known))
        }
        hands = [set()]
        for r, c in {(r - i, c - j) for r, c in unclear for i in (0, 1) for j in (0, 1)}:
            block = {(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)}
            hands += [block & unclear | {*one} for one in ((), *((sq,) for sq in block & named))]
        return any(self.unsubmitted(view, hand) for hand in hands)

    def unsubmitted(self, view, hand=()):
        """All that is new on the board can be the tiles that are out of the rack, one of them in
        the player's hand over these squares."""
        board, rack = self.base
        hidden = {*hand, *self.lone(view)}
        out = rack - Counter(t.letter for t in view.rack if not self.unclear(view, t))
        now = {sq: face(t) for sq, t, _ in view.tiles if view.sees(sq)}
        new = {sq: t for sq, t in now.items() if board.get(*sq) is None and sq not in hidden}
        letters = Counter("?" if t[1] else t[0] for t in new.values())
        odd = sum((letters - out).values()) > out["?"] + self.doubts(view)
        gone = any(view.sees((t.row, t.col)) and (t.row, t.col) not in now for t in board.tiles())
        return not gone and not odd and len(new) + bool(hand) <= self.size() - len(view.rack)

    def lone(self, view):
        """Unclear tiles that had no other one beside them in the confirmed look, and that are
        still unclear. The loop takes them for labels."""
        there = {sq: t for sq, t, _ in self.seen.tiles}
        return {
            sq
            for sq, t in there.items()
            if self.seen.doubt(t) == view.doubt(t) == "letter"
            and self.unclear(view, t)
            and not there.keys() & {*beside(sq)}
        }

    def new_label(self, view):
        """A label is in view that the confirmed look did not show. It can be a tile that was put
        down."""
        known = self.seen.label == view.label and view.label and self.seen.sees(view.label)
        return bool(view.label and view.sees(view.label) and not known)

    def at_edge(self, view):
        """A tile that is out of view can be beside the label."""
        near = beside(view.label) if view.label and view.sees(view.label) else ()
        return any(not view.sees((r, c)) for r, c in near if 0 <= r < H and 0 <= c < W)

    def unclear(self, view, tile):
        return view.doubt(tile) and tile.id not in self.reader.taught

    def size(self):
        return self.ctrl._confirmed_rack_size

    def doubts(self, view):
        """Rack tiles that were unclear, and new tiles that are, can be any letter."""
        return (
            self.size()
            - sum(self.base[1].values())
            + sum(bool(view.doubt(t)) for sq, t, _ in view.tiles if self.base[0].get(*sq) is None)
        )

    def holds(self, view, got):
        """The held play stays while the board and all the player's tiles are as they were, or
        can be: an unclear rack tile can be the one that left."""
        if got["held"] is None or self.base is None:
            return False
        if view == self.seen or self.position() in (self.at, self.kept) or self.mine(view):
            return True
        same_board = self.at is not None and self.position()[0] == self.at[0]
        return same_board and pair_up(looks(self.seen), looks(view))


def face(tile):
    return tile.letter, tile.blank


def like(view):
    """What the player checks: the board, the rack and the size."""
    tiles = {sq: (face(t), submitted) for sq, t, submitted in view.tiles}
    return tiles, sorted(t.letter for t in view.rack), view.resized


def gone(cell, letter):
    """The square cannot show this letter."""
    if cell.uncertain:
        return letter not in cell.candidates
    return cell.state != UNSEEN and cell.letter != letter


def beside(square):
    r, c = square
    return (r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)


def looks(view):
    """The letters that each rack tile can be."""
    return [{t.letter, LOOKS.get(t.letter) if view.doubt(t) else t.letter} for t in view.rack]


def pair_up(some, others):
    if not some:
        return True
    return any(
        some[0] & look and pair_up(some[1:], others[:i] + others[i + 1 :])
        for i, look in enumerate(others)
    )
