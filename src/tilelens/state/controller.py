from __future__ import annotations

import copy
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Collection
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import partial

import numpy as np

from tilelens import telemetry
from tilelens.capture.change import ChangeDetector
from tilelens.rules.board import WALL_CELL, Board, Cell, rack_to_str
from tilelens.rules.profile import BLANK, Profile
from tilelens.solver.movegen import SearchResult
from tilelens.state.memory import NAMED, BoardMemory, Coverage, KnownTile
from tilelens.state.names import square_name
from tilelens.state.position import position_id
from tilelens.vision.answers import suggest
from tilelens.vision.grid import move_squares
from tilelens.vision.lexfix import (
    LexResult,
    drop_isolated,
    isolated,
    settle,
    valid_word_cells,
)
from tilelens.vision.recognizer import (
    COMMITTED,
    RECENT,
    SCALE_CHANGED,
    TENTATIVE,
    UNKNOWN,
    UNSEEN,
    Calibration,
    CellFix,
    CellRead,
    Reading,
    Recognizer,
    as_fix,
)

MIN_HZ, MAX_HZ = 8.0, 12.0
IDLE_AFTER = 2.0
IDLE_INTERVAL = 0.5
WATCH_INTERVAL = 0.25  # the game is in view and the next move can come at any time
SOLVE_INTERVAL = 0.04  # a search takes a few hundredths of a second
CACHE_SIZE = 64
SHAPES = COMMITTED, RECENT, TENTATIVE, UNKNOWN  # all that can be a tile
SAME_SIZE = 0.03  # squares that differ less in size show a tile in the same way
ASSUMED_SHOWN = 8.0
SOFT_AFTER = 0.6
HAND_AFTER = 5.0
HAND_LONG = 15.0  # what lies over the board for longer is more likely a sign of the game
HELD_UNSEEN = 4.0
LAST_LOOK = 0.8  # after a change; the reader measures the board's edges every 0.7 s


class Status(StrEnum):
    READING = "Reading"
    SOLVING = "Solving"
    READY = "Ready"
    CHECK = "Check tiles"
    PAUSED = "Paused"
    NOT_VISIBLE = "Game not visible"


NO_TILE = ""  # the answer that something is no tile
WAITING = "Waiting for board"
HELD = "Holding this suggestion"


def tile_answers(cell: CellRead) -> tuple[str, tuple[str, ...]]:
    """The best guess for an unclear square, and all it can be. A small letter is a blank."""
    if cell.answers:
        return cell.answers[0], cell.answers
    letters = dict.fromkeys(ch for ch in (cell.letter, *cell.candidates) if ch)
    if cell.blank_unsure:
        out = tuple(shown for ch in letters for shown in (ch, ch.lower()))[:4]
    else:
        out = tuple(ch.lower() if cell.blank else ch for ch in letters)
    return (out[0] if out else ""), out


def _look(reading: Reading) -> tuple:
    """All of a reading that decides what the player is shown and asked."""
    return reading.signature(), reading.guesses(), reading.rack_order()


def _alone(some: list[set], others: list[set]) -> list[int]:
    """Where the first list has sets without a partner, if each one gets a partner of its own
    from the second list that shares an item with it. The first ones come first."""
    partner: dict[int, int] = {}

    def find(i: int, tried: set[int]) -> bool:
        for j, other in enumerate(others):
            if j not in tried and some[i] & other:
                tried.add(j)
                if j not in partner or find(partner[j], tried):
                    partner[j] = i
                    return True
        return False

    return [i for i in range(len(some)) if not find(i, set())]


def _new_tiles(
    known: Counter,
    size: int,
    unsure: list[set],
    rack: Counter,
    unclear: list[set],
    shown: list[set],
) -> int:
    """How many clear tiles, in the rack or shown on the board, were not in a rack of that size
    with these known and unsure tiles. An unsure one can have any letter by now, if no unclear tile
    in the rack can still be it, or if that one can also be a known tile that is not clear any
    more. Other unclear tiles tell nothing: the player's hand can cover a part of them."""
    clear = [{ch} for ch in rack.elements()] + shown
    gone = [{ch} for ch in (known - rack).elements()]
    free = [i for i in _alone(gone + unsure, unclear) if i >= len(gone)]
    left = size - known.total() - len(unsure) + len(free)
    then = [{ch} for ch in known.elements()] + [set().union(*clear)] * left
    return len(_alone(clear, then))


def _hands(squares: Collection[tuple[int, int]], unclear: Collection[tuple[int, int]]) -> list[set]:
    """Where a tile in the player's hand can lie over some of these squares: on up to 2 x 2, and
    one of them is unclear then. What it leaves in view of the others can look like any letter."""
    corners = {(r - i, c - j) for r, c in squares for i in (0, 1) for j in (0, 1)}
    blocks = [{(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)} for r, c in corners]
    return [block for block in blocks if not block.isdisjoint(unclear)]


def _looks(reading: Reading) -> tuple[Counter, list[set]]:
    """The clear tiles in the rack, and what each unclear one can be."""
    unclear = [{t.letter, *t.candidates} for t in reading.rack if t.uncertain]
    return reading.rack_counter(clear=True), unclear


def _shows(cell: CellRead) -> set:
    """What the tile on a square can be in the rack. A blank can show any letter."""
    if cell.unclear_letter:
        return {BLANK, cell.letter, *cell.candidates}
    if cell.only_blank or cell.only_color:
        return {BLANK, cell.letter}
    return {BLANK} if cell.blank else {BLANK, cell.letter}


@dataclass(frozen=True)
class Snapshot:
    status: Status
    detail: str = ""
    pid: str | None = None
    board: Board | None = None
    rack: Counter | None = None
    result: SearchResult | None = None
    reading: Reading | None = field(default=None, compare=False)
    confirmed_at: float | None = None
    published_at: float | None = None
    solve_ms: float | None = None
    coverage: Coverage | None = None
    notice: str = ""
    unsure: tuple = ()
    held: int | None = None

    @property
    def showing_result(self) -> bool:
        return self.result is not None


@dataclass
class HeldPlay:
    """A suggestion the player chose to place: everything is frozen until the rack refills."""

    index: int
    rack_size: int
    seen_short: bool = False
    short: bool = False  # what the last look showed, and in how many looks in a row
    short_frames: int = 0
    other: float | None = None  # another position is on the board: how long that must last
    other_frames: int = 0
    clear_frames: int = 0
    other_since: float = 0.0
    unseen_since: float | None = None


@dataclass
class BoardNews:
    clear: set[tuple[int, int]] = field(default_factory=set)
    unclear: set[tuple[int, int]] = field(default_factory=set)
    highlighted: set[tuple[int, int]] = field(default_factory=set)  # all tiles of the last move
    shown: dict[tuple[int, int], set] = field(default_factory=dict)  # what certain letters can be
    changed: set[tuple[int, int]] = field(default_factory=set)  # known tiles, now another one
    same: int = 0  # known tiles that look as they did


class LiveController:
    """Turns captured frames into at most one current, never-stale search result.

    Pure logic with injected source, recognizer, solver and clock so replays can drive it.
    """

    def __init__(
        self,
        source,
        recognizer: Recognizer,
        solver,
        profile: Profile,
        lexicon_version: str,
        clock: Callable[[], float] = time.monotonic,
        hz: float = 10.0,
        stable_frames: int = 3,
        on_update: Callable[[Snapshot], None] | None = None,
        lexicon=None,
        soft: bool = True,
    ):
        self.lexicon = lexicon
        self.soft = soft
        self.on_misaligned: Callable[[], None] | None = None
        self.on_event: Callable[[str], None] | None = None
        self.on_answers: Callable[[], None] | None = None  # the reader learned or forgot one
        self.events: list[tuple[float, str]] = []
        self.source = source
        self.recognizer = recognizer
        self.solver = solver
        self.profile = profile
        self.lexicon_version = lexicon_version
        self.clock = clock
        self.hz = min(MAX_HZ, max(MIN_HZ, hz))
        self.stable_frames = max(1, stable_frames)
        self.on_update = on_update
        self.cache: OrderedDict[str, SearchResult] = OrderedDict()
        self.paused = False
        self.stale_discarded = 0
        self.searches_started = 0
        self._change: ChangeDetector | None = None
        self._watched: tuple[int, int] | None = None  # frame size of the change detector
        self._snapshot = Snapshot(Status.READING, "Starting")
        self._candidate_sig = None
        self._candidate_since = 0.0
        self._count = 0
        self._stable_sig = None
        self._guesses: tuple = ()  # what the unclear tiles look like, and in how many looks
        self._guess_count = 0
        self._stable_guesses: tuple = ()
        self._stable_frame: np.ndarray | None = None
        self._check_reading: Reading | None = None
        self._last_change = clock()
        self._looked_at = clock()
        self._force = False
        self._confirmed_rack_size: int | None = None
        self._own = Counter()  # the player's tiles, in the rack and in the hand
        self._own_tiles = 0  # how many these are, with the unclear ones
        self._unsure_rack: list[set] = []  # what each unclear tile of the confirmed rack can be
        self._familiar = False  # more known tiles look as they did than not
        self._disputed = False  # too little in view tells a known tile from another game's
        self._under_hand = False  # a known tile changed, and the player's hand can explain it
        self._covered: set[tuple[int, int]] = set()  # known tiles that are under it for sure
        # where a letter is unclear before known tiles settle it, or where something lies over the
        # square, now and in the confirmed look
        self._unclear: set[tuple[int, int]] = set()
        self._unclear_then: set[tuple[int, int]] = set()
        self._off: tuple[int, int] | None = None  # rows and columns that a view was placed off
        self._searching: str | None = None  # the position the solver works on for us
        self._read: tuple[np.ndarray, Reading] | None = None  # reused for an identical frame
        self._confirmed_at: float | None = None
        self.last_confirmed: tuple[Board, Counter, list[str]] | None = None
        self.last_grid = None
        self.last_frame: np.ndarray | None = None
        self.last_frame_size: tuple[int, int] | None = None
        self.last_read_ms: float | None = None
        self.memory = BoardMemory()
        if self._calibration is not None:
            self.memory.recall(self._calibration.known_tiles, profile.height, profile.width)
        self._refining: tuple[str, dict] | None = None
        self.last_reading: Reading | None = None
        self._aligned_at = -1e9
        self._rack_tiles = 0
        self._star_logged = False
        self._relocated: list[float] = []
        self._warned_at = -1e9
        self._bounds_logged = None
        self._soft_sig = None
        self._soft_since = 0.0
        self._confirmed_sig = None  # of the look that the confirmed position comes from
        self._assumed: tuple[str, float] | None = None
        self._guessing = False  # the note is about a letter that the word list settles now
        self._guessed: set[tuple[int, int]] = set()
        # what the confirmed look showed on squares where the position has something else
        self._read_as: dict[tuple[int, int], str | None] = {}
        self.notice = ""
        self._walled: list = []
        self.unsure: tuple = ()
        self.rack_covered = 0  # rack tiles that the plays leave out, as something covers them
        self._unclear_rack: list[set] = []  # what each of its unclear rack tiles can be
        self.hold: HeldPlay | None = None
        self._asked: tuple[Reading, np.ndarray] | None = None
        self._answered = False

    @property
    def snapshot(self) -> Snapshot:
        return self._snapshot

    def _set(self, status: Status, detail: str = "", **kw) -> None:
        kw.setdefault("notice", self.notice)
        kw.setdefault("unsure", self.unsure)
        if self.hold is not None:
            kw.setdefault("held", self.hold.index)
        self._publish(Snapshot(status, detail, **kw))

    def _publish(self, snap: Snapshot) -> None:
        # the check window opens with the reading, so it has to be the last one
        if snap != self._snapshot or snap.reading is not self._snapshot.reading:
            self._snapshot = snap
            if self.on_update:
                self.on_update(snap)

    def interval(self) -> float:
        if self.paused:
            return IDLE_INTERVAL
        status = self._snapshot.status
        if status == Status.SOLVING:
            return SOLVE_INTERVAL
        if self.clock() - self._last_change > IDLE_AFTER:
            if status == Status.NOT_VISIBLE:
                return IDLE_INTERVAL
            if status in (Status.READY, Status.CHECK):
                return WATCH_INTERVAL
        return 1.0 / self.hz

    def pause(self) -> None:
        if self.hold is not None:
            self.event("hold released: paused")
        self.hold = None
        self.paused = True
        self._cancel_search()
        self._reset_stability()
        self._set(Status.PAUSED, "Paused")

    def resume(self) -> None:
        if self.paused:
            self.paused = False
            self._set(Status.READING, "Reading")

    def rescan(self, take_back: bool = False) -> None:
        """Read again. take_back: also what the player called no tile."""
        forget = getattr(self.recognizer, "forget_no_tiles", None)
        if take_back and forget is not None:
            forget()
            self._answers_changed()
        if self.hold is not None:
            self.event("hold released: rescan")
        self.hold = None
        self._reset_stability()
        self._force = True
        self._set(Status.READING, "Reading")

    def read_next(self) -> None:
        """Read the next frame, also one that seems the same as the last."""
        self._force = True

    def _answers_changed(self) -> None:
        if self.on_answers is not None:
            self.on_answers()

    @property
    def _calibration(self) -> Calibration | None:
        cal = getattr(self.recognizer, "cal", None)
        return cal if isinstance(cal, Calibration) else None

    def _keep_tiles(self, new: bool = True) -> None:
        """The calibration keeps the tiles that are known at an answer for a square. The loop
        that starts with it knows them then, and tells this game from another one as this loop
        does. new: this is such an answer; if not, the tiles that it has are brought up to date."""
        cal = self._calibration
        if cal is not None and (new or cal.known_tiles):
            cal.known_tiles = self.memory.kept()

    def set_recognizer(self, recognizer: Recognizer) -> None:
        self.recognizer = recognizer
        self._change = None
        self.rescan()

    def _reset_stability(self) -> None:
        self._drop_question()
        self._candidate_sig = None
        self._count = 0
        self._stable_sig = None
        self._check_reading = None
        self._searching = None
        self._read = None
        self._answered = False

    def _watch_regions(self, frame) -> ChangeDetector:
        h, w = frame.shape[:2]
        if self._change is None or self._watched != (w, h):
            self._watched = (w, h)
            cal = self.recognizer.cal
            if getattr(self.recognizer, "tracks_view", False):
                # the board moves with zoom and pan, so any pixel may matter
                self._change = ChangeDetector([(0, 0, w, h)])
                return self._change
            cw, ch = cal.image_size
            fx, fy = w / cw, h / ch
            gx, gy, gw, gh = cal.grid.rect
            x0, y0, x1, y1 = cal.rack_band

            def sc(r):
                return (round(r[0] * fx), round(r[1] * fy), round(r[2] * fx), round(r[3] * fy))

            regions = [sc((gx, gy, gw, gh)), sc((x0, y0, x1 - x0, y1 - y0))]
            self._change = ChangeDetector(regions, [sc(m) for m in cal.masks])
        return self._change

    def tick(self) -> None:
        """Capture and read first, then accept search results, so a result is only published
        if the newest frame still shows the position it was computed for."""
        now = self.clock()
        self._observe(now)
        if not getattr(self.solver, "closed", False):
            self._drain(self.clock())

    def _read_frame(self, frame) -> Reading:
        reading = self.recognizer.read(frame)
        rows = enumerate(reading.cells)
        self._unclear = {
            (r, c) for r, row in rows for c, x in enumerate(row) if x.unclear_letter or x.under
        }
        return reading

    def _unfinished(self, now: float) -> bool:
        """A still picture is not read completely yet: the reader skipped a square in a covered
        area, or has not measured the board's edges since the last change."""
        if not getattr(self.recognizer, "tracks_view", False):
            return False
        if getattr(self.recognizer, "unchecked", False):
            return True
        return self._looked_at < self._last_change + LAST_LOOK <= now

    def _observe(self, now: float) -> None:
        if self.paused:
            self._set(Status.PAUSED, "Paused")
            return
        t_grab = time.perf_counter()
        frame = self.source.grab()
        grab_ms = (time.perf_counter() - t_grab) * 1000
        self.last_frame = frame
        if self.hold is not None:
            self._observe_held(frame, now)
            return
        if frame is None:
            self._not_visible(getattr(self.source, "last_error", None) or "Capture failed")
            return
        self._end_notice(now)
        detector = self._watch_regions(frame)
        changed = detector.update(frame)
        if changed:
            self._last_change = now
        if telemetry.enabled():
            telemetry.emit("frame", grab_ms=round(grab_ms, 2), changed=bool(changed))
        snap = self._snapshot
        settled = (
            self._stable_sig is not None
            and self._candidate_sig == self._stable_sig
            and self._guesses == self._stable_guesses
            and (snap.status != Status.READING or snap.detail == WAITING)
        )
        if not changed and settled and not self._force and not self._unfinished(now):
            return
        self._looked_at = now
        locates = getattr(self.recognizer, "locates", 0)
        aligned = getattr(self.recognizer, "is_aligned", None)
        if aligned is not None and not aligned(frame):
            # the board moved (zoom, pan, resize): drop the preview before finding it again
            self.last_grid = None
            if self.on_misaligned:
                self.on_misaligned()
        same = not changed and self._read is not None and np.array_equal(frame, self._read[0])
        reading = self._read[1] if same else self._read_frame(frame)
        if not getattr(self.recognizer, "tracks_view", False):
            self._read = (frame, reading)
        if getattr(self.recognizer, "locates", 0) != locates:
            self._aligned_at = now
            self._relocated.append(now)
            del self._relocated[:-6]
            lately = len(self._relocated) >= 4 and now - self._relocated[-4] < 5.0
            if lately and now - self._warned_at > 30.0:
                self._warned_at = now
                self.event("the board was found again 4 times in 5 s: the view keeps changing")
        self.last_reading = reading
        self.last_grid = reading.grid
        self.last_frame_size = (frame.shape[1], frame.shape[0])
        self.last_read_ms = reading.elapsed * 1000
        if telemetry.enabled() and not same:
            telemetry.emit(
                "read",
                read_ms=round(self.last_read_ms, 2),
                relocated=getattr(self.recognizer, "locates", 0) != locates,
                visible=bool(reading.visible),
            )
        bounds = getattr(reading, "bounds", None)
        if bounds != self._bounds_logged:
            if self._bounds_logged is not None and bounds is not None:
                top, left, bottom, right = bounds
                self.event(f"board edges: rows {top}-{bottom}, columns {left}-{right}")
            self._bounds_logged = bounds
        if getattr(reading, "star_seen", False) != self._star_logged:
            self._star_logged = bool(getattr(reading, "star_seen", False))
            self.event(
                "starting round: the star is on the start square"
                if self._star_logged
                else "starting round over: the start square is covered"
            )
        if not reading.visible:
            self._not_visible("Board not found in the captured region")
            return
        other = self._another_board(reading)
        sig = reading.signature()
        if sig == self._candidate_sig:
            self._count += 1
        else:
            self._candidate_sig = sig
            self._candidate_since = now
            self._count = 1
            self._searching = None
            if sig == self._confirmed_sig and self._showing():
                self._soft_sig = None  # the look was only different for a moment
        if self._answered and not changed:
            # the answer changed the reading, not the picture, which was stable already
            self._count = self.stable_frames
            self._soft_sig, self._soft_since = sig, float("-inf")
        self._answered = False
        guesses = reading.guesses()
        self._guess_count = self._guess_count + 1 if guesses == self._guesses else 1
        self._guesses = guesses
        # an unclear tile can look different from frame to frame; only a look that lasts counts
        same_guesses = guesses == self._stable_guesses or self._guess_count < self.stable_frames
        shown = self._snapshot.status != Status.READING and not self._force
        # Search ignores shuffles, but the check window teaches by rack slot.
        shuffled = (
            self._snapshot.status == Status.CHECK
            and self._check_reading is not None
            and reading.rack_order() != self._check_reading.rack_order()
        )
        if sig == self._stable_sig and shown and same_guesses and not shuffled:
            return
        if self._count >= self.stable_frames:
            self._force = False
            if other or (self._under_hand and now - self._candidate_since >= HAND_AFTER):
                reading = self._start_over(frame)
                sig = self._candidate_sig = reading.signature()
            self._on_stable(reading, frame, sig, now)
        elif self._showing() and self._consistent(reading):
            pass  # zooming, panning or placing: the shown result still holds
        else:
            detail = WAITING if reading.tentative_squares() else "Reading"
            if detail == "Reading" and now - self._aligned_at < 1.0:
                detail = "Aligning"
            self._drop_plays(detail)
            self._stable_sig = None  # what was settled for that view is not on show any more
            if self._count == self.stable_frames - 1:
                self._look_ahead(reading, BoardMemory() if other else copy.copy(self.memory))

    def hold_move(self, index: int) -> bool:
        """Freeze the shown suggestion while the player places its tiles."""
        snap = self._snapshot
        if (
            snap.status != Status.READY
            or snap.result is None
            or not 0 <= index < len(snap.result.moves)
        ):
            return False
        size = self._confirmed_rack_size or self.profile.rack_size
        if self.hold is None:
            self.hold = HeldPlay(index, size)
            self.event(f"hold started on card {index + 1}")
        else:
            self.hold.index = index
        self._keep_only_later_plays()
        self._refining = None
        self._force = True  # the last look can differ from the position, and stay on screen
        self._set(Status.READY, HELD, result=snap.result, published_at=snap.published_at,
                  solve_ms=snap.solve_ms, **self._keep(snap))  # fmt: skip
        return True

    def release_hold(self, reason: str = "released") -> None:
        """Back to live tracking: read the board and rack afresh."""
        if self.hold is None:
            return
        self.hold = None
        self.event(f"hold released: {reason}")
        self._reset_stability()
        self._force = True
        self._set(Status.READING, "Reading")

    def event(self, text: str) -> None:
        self.events.append((self.clock(), text))
        del self.events[:-200]
        if self.on_event:
            self.on_event(text)

    def _observe_held(self, frame, now: float) -> None:
        """While held only the board's position is followed, so the ghost tiles stay put.

        The hold ends when the view shows another position for several looks in a row. A flicker,
        a hover, a dragged tile hiding the board or a recalled tile never ends it.
        """
        hold = self.hold
        if frame is None:
            self._held_unseen(now)
            return
        changed = self._watch_regions(frame).update(frame)
        if changed:
            self._last_change = now
        if changed or self._force or self._unfinished(now):
            self._force, self._looked_at = True, now  # the next look too, if this one fails
            reading = self._read_frame(frame)
            self._force = False
            self.last_reading = reading
            if not reading.visible:
                self._held_unseen(now)
                return
            hold.unseen_since = None
            self.last_grid = reading.grid
            self.last_frame_size = (frame.shape[1], frame.shape[0])
            self._another_board(reading)
            hold.short = len(reading.rack) < hold.rack_size
            other = self._left_held_position(reading)
            if None in (other, hold.other):
                hold.other_frames = hold.clear_frames = 0
            hold.other = other
        elif hold.unseen_since is not None:
            self._held_unseen(now)
            return
        # a still screen keeps confirming what the last look showed
        hold.short_frames = hold.short_frames + 1 if hold.short else 0
        if hold.short_frames >= self.stable_frames and not hold.seen_short:
            hold.seen_short = True
            self.event("hold: tiles are being placed")
        if hold.other is None:
            return
        if not hold.other_frames:
            hold.other_since = now
        hold.other_frames += 1
        if hold.other == 0:
            hold.clear_frames += 1
        if hold.other_frames >= self.stable_frames and (
            hold.clear_frames >= 2 or now - hold.other_since >= HAND_AFTER
        ):
            self.release_hold("another position is on the board")

    def _left_held_position(self, reading: Reading) -> float | None:
        """None while the view fits the held position and the player's tiles for it. Otherwise
        the seconds that the view must stay: none if the rack is full and the board or the rack
        is clearly another one, and HAND_AFTER if a tile that is hard to read, or that was read in
        a nearer view, can explain it."""
        hold = self.hold
        if self._off is not None:
            return 0.0  # the play was held at a wrong place
        if hold.short:
            moved = self._moved(reading, held=True)
            fits = moved is not None and self._fewest(reading, moved[1]) <= moved[0]
            return None if fits else HAND_AFTER
        news = self._news(reading, hand=False, held=True)
        if (
            news is None
            or (news.changed and not self._from_afar(reading, news))
            or self._fresh_letters(reading) > (not hold.seen_short)
        ):
            return 0.0
        own = {
            (r, c) for r, c in reading.tentative_squares() if reading.cells[r][c].state == TENTATIVE
        }
        if news.clear - own:
            return 0.0
        doubt = news.changed or news.unclear - own or not self._same_rack(reading)
        return HAND_AFTER if doubt else None

    def _from_afar(self, reading: Reading, news: BoardNews) -> bool:
        """The tiles that changed were read in a nearer view, and more tiles look as they did."""
        known = [self.memory.tiles.get(square) for square in news.changed]
        size = reading.grid.pitch_x
        nearer = all(tile and size < (1 - SAME_SIZE) * tile.size for tile in known)
        return nearer and len(known) < news.same

    def _fewest(self, reading: Reading, new: set[tuple[int, int]]) -> int:
        """How many tiles are necessary to make these squares new: each one lies on a square, but
        one can be in the hand and make up to 2 x 2 squares unclear. It shows its letter on one of
        them at most, and not in the color of a tile that was put down."""

        def named(r: int, c: int) -> bool:
            cell = reading.cells[r][c]
            old = cell.state != TENTATIVE and not self._fresh_letters(reading, [_shows(cell)])
            return cell.only_color or old

        cells = {(r, c): reading.cells[r][c] for r, c in new}
        unclear = {square for square, x in cells.items() if x.unclear_letter or x.own_look}
        shown = {square for square in {*new} - unclear if named(*square)}
        hands = (len(hand & unclear) + bool(hand & shown) for hand in _hands(unclear, unclear))
        return len(new) - max(hands, default=1) + 1

    def _same_rack(self, reading: Reading) -> bool:
        """The rack can still be the confirmed one, if each unclear tile is one that it can be."""
        known, (clear, unclear) = self.last_confirmed[1], _looks(reading)
        then = [{ch} for ch in (known - clear).elements()] + self._unsure_rack
        now = [{ch} for ch in (clear - known).elements()] + unclear
        return len(reading.rack) <= self._confirmed_rack_size and not _alone(then, now)

    def _held_unseen(self, now: float) -> None:
        """The board is hidden for a moment (a hand over it): keep the last alignment."""
        hold = self.hold
        hold.short, hold.other = False, None
        if hold.unseen_since is None:
            hold.unseen_since = now
        if now - hold.unseen_since > HELD_UNSEEN:
            self.last_grid = None

    def _not_visible(self, why: str) -> None:
        self._cancel_search()
        self._reset_stability()
        self._set(Status.NOT_VISIBLE, why)

    def _on_stable(self, reading: Reading, frame, sig, now) -> None:
        telemetry.emit("stable", frames=self._count)
        self._stable_sig, self._stable_guesses = sig, self._guesses
        self._stable_frame = frame
        self._check_reading = None
        self._read = None
        rack = reading.rack_counter()
        moved = self._moved(reading)
        taken, new = moved or (0, set())
        own = self._own_over(reading) if moved else set()
        for_long = now - self._candidate_since >= HAND_LONG
        if own and not (taken or new or for_long) and self._showing():
            self._stable_sig = None  # in the player's hand, and its place in the rack shows it too
            self._wait_for_submit()
            return
        if taken and self._fewest(reading, new | own) <= taken:
            new = new | own
        # a tile that lies over a played one is still in the player's hand
        over = self._under_hand or any(self.last_confirmed[0].get(*sq) for sq in new)
        fewest = self._fewest(reading, new)
        placed = 0 < fewest <= taken and not over
        # the game can mark the place of the one tile in the hand, which then looks covered
        out = fewest + 1 == taken or fewest < taken - reading.rack_covered
        wait = HAND_LONG if out and self._hand_over(reading) else HAND_AFTER
        if placed or (taken and now - self._candidate_since < wait):
            if not placed:
                self._stable_sig = None  # in the player's hand: look again until it is put down
            self._wait_for_submit()
            return
        if self._unsubmitted(reading):
            self._cancel_search()
            self._drop_plays(WAITING)  # more is new than the player's tiles
            return
        looked = [[cell.letter for cell in row] for row in reading.cells]
        alone = drop_isolated(reading) if self.soft else []
        fixed = self._settle(reading) if self.lexicon is not None else None
        self._guessed = {(r, c) for r, c, _, _ in fixed.changed} if fixed is not None else set()
        reading.read_as = {(r, c): looked[r][c] for r, c in (*alone, *self._guessed)}
        unclear = self._unclear_tiles(reading)
        doubted = self._hidden_tiles(reading, self.memory)
        if reading.confident:
            self._soft_sig = None  # what was unclear for a moment can be so again
        else:
            self._suggest(reading, frame)
            if not self.soft:
                self._hard_check(reading)
                return
            if self._soft_sig != sig:
                self._soft_sig, self._soft_since = sig, now
            # After stable frames a rack-only doubt is safe to omit from the search.
            # Keep the grace period for board obstructions and incomplete reads.
            rack_only = (
                reading.rack_uncertain
                and not reading.uncertain_cells
                and not reading.warnings
                and all(t.letter or t.blank for t in reading.rack)
            )
            if now - self._soft_since < SOFT_AFTER:
                # an animation or a hover can look unclear for a moment; give it time to settle
                if self._showing() and self._consistent(reading) and not taken:
                    self._stable_sig = None
                    return
                if not rack_only:
                    self._drop_plays("Reading")
                    return
            doubted += reading.uncertain_cells
            soft = self._soften(reading, frame)
            if soft is None:
                self._hard_check(reading)
                return
            rack = soft
        self._notes(reading, fixed)
        order = [BLANK if t.blank else (t.letter or "") for t in reading.rack]
        consolidate = getattr(self.recognizer, "consolidate", None)
        if consolidate is not None and reading.confident:
            # learn letter shapes only from tiles that make words: anything else on screen can
            # look like a letter, and a shape learned from it makes the next one easier to believe
            trusted = valid_word_cells(reading, self.lexicon) if self.lexicon is not None else None
            if trusted is None or trusted:
                consolidate(reading, cells=trusted)
        self._rack_tiles = len(reading.rack)
        remember = getattr(self.recognizer, "remember_rack", None)
        if remember is not None and not reading.rack_uncertain:
            remember(reading)
        doubtful = self._guessed | self._beside_hand(reading)
        if not self._disputed:  # else tiles of this view would support the old one
            self.memory.keep(reading, doubtful, unclear)
        confirmed = getattr(self.recognizer, "board_confirmed", None)
        if confirmed is not None:
            confirmed(reading, doubtful)
        self._confirm(reading.placed(), rack, order, now, doubted)
        self._keep_look(reading, sig)

    def _own_over(self, reading: Reading) -> set[tuple[int, int]]:
        """The squares that were empty, and where something lies now that looks like a tile of the
        rack."""
        before = self.last_confirmed[0].cells
        over = {(r, c) for r, c in self._vague if reading.cells[r][c].own_look}
        return {(r, c) for r, c in over if before[r][c] is None}

    def _hand_over(self, reading: Reading) -> bool:
        """Something new lies over up to 2 x 2 squares, like a tile in the player's hand."""
        under = {(r, c) for r, c in self._vague if reading.cells[r][c].under}
        return any(under <= hand for hand in _hands(under, under))

    def _beside_hand(self, reading: Reading) -> set[tuple[int, int]]:
        """New letters that can be a part of the tile in the player's hand. It lies over the same
        2 x 2 squares as the most unclear letters."""
        if len(reading.rack) >= self._own_tiles:
            return set()
        rows = enumerate(reading.cells)
        new = {(r, c) for r, row in rows for c, cell in enumerate(row) if cell.letter}
        new -= self.memory.tiles.keys()
        hands = [(len(hand & self._vague), hand & new) for hand in _hands(new, self._vague)]
        most = max((covers for covers, _ in hands), default=0)
        return set().union(*(shown for covers, shown in hands if covers == most))

    def _unsubmitted(self, reading: Reading) -> bool:
        """The board shows tiles of the player that are not submitted. Unclear ones can also be
        labels, or the squares under a tile in the hand. So they count if they were not there
        before, if a tile left the rack, and if they can be the tiles that it misses. The one in
        the hand alone does not count. A lone shape is a label if others are not alone, if all that
        left the rack was played, and in the first look. Then the player also has to say what a
        tile of an unknown color is."""
        cells, start = reading.cells, self.last_confirmed is None
        missing = self.profile.rack_size - len(reading.rack)
        out = missing if start else self._own_tiles - len(reading.rack)
        squares = reading.tentative_squares()
        joined = {square for square in squares if self._touches_tile(reading, *square, SHAPES)}
        looks = [cells[r][c] for r, c in (squares if out > 0 else joined)]
        if any(cell.only_blank or not cell.uncertain for cell in looks):
            return True
        if out <= 0:
            return False
        if start:
            new = {(r, c) for r, c in squares if cells[r][c].state == TENTATIVE}
            lone_counts = reading.start_open
        else:
            new = {square for square in squares if not self.last_confirmed[0].is_unknown(*square)}
            lone_counts = self._played(reading.placed(), reading.rack_counter()).total() < out
        joined &= new
        some = new if lone_counts else joined
        if 0 < len(joined or some) <= missing:
            return True
        least = 1 if out > 1 else 2  # of two, one can be under the other, which is in the hand
        return any(least <= self._fewest(reading, x) <= missing for x in (joined, some))

    def _settle(self, reading: Reading) -> LexResult:
        """Let the word list decide about unclear tiles. If it finds a disputed tile again, that
        tile is as it was, with its number."""
        fixed = settle(reading, self.lexicon)
        for change in list(fixed.changed) if self._disputed else ():
            r, c = change[:2]
            cell, known = reading.cells[r][c], self.memory.tiles.get((r, c))
            if known is not None and (cell.letter, cell.blank) == known[:2]:
                reading.cells[r][c] = replace(cell, value=known.stamp)
                fixed.changed.remove(change)
        return fixed

    def _unclear_tiles(self, reading: Reading) -> dict[tuple[int, int], set[str]]:
        """The letters that each unclear tile can be. With a tile out of the rack, an unclear square
        can be the player's hand."""
        if len(reading.rack) < self._own_tiles:
            return {}
        cells = {(r, c): reading.cells[r][c] for r, c in (*reading.uncertain_cells, *self._guessed)}
        return {
            square: {cell.letter} if cell.only_blank else {cell.letter, *cell.candidates}
            for square, cell in cells.items()
            if cell.letter
        }

    @staticmethod
    def _hidden_tiles(reading: Reading, memory: BoardMemory) -> list[tuple[int, int]]:
        """Squares that hide a tile nobody has read yet: something lies over a part of it."""
        return [square for square in reading.covered_cells if square not in memory.tiles]

    def _suggest(self, reading: Reading, frame) -> None:
        likeness_at = getattr(self.recognizer, "likeness_at", None)
        if likeness_at is not None:
            likeness = partial(likeness_at, frame, reading)
            known = self.memory.tiles if self._disputed else ()
            suggest(reading, likeness, self.profile, self.lexicon, known)

    def _hard_check(self, reading: Reading) -> None:
        self._check_reading = reading
        self._drop_question()
        self._cancel_search()
        self._set(Status.CHECK, self._check_detail(reading), reading=reading)

    def _soften(self, reading: Reading, frame) -> Counter | None:
        """Carry on with what is clear: unclear squares become walls, an unclear rack tile
        is left out. None when something cannot be worked around."""
        if reading.warnings or any(t.letter is None and not t.blank for t in reading.rack):
            return None
        self._asked = (reading, frame)
        asked = []
        clear = any(x.letter and not x.uncertain for row in reading.cells for x in row)
        first = [] if clear else [*map(tuple, self.profile.start_squares)]  # all plays go over it
        for r, c in reading.uncertain_cells:
            cell = reading.cells[r][c]
            # a tile that is not submitted yet is the player's own
            worth = (r, c) in first or self._touches_tile(reading, r, c)
            if cell.state != TENTATIVE and worth:
                asked.append((r, c, *tile_answers(cell)))
        self._walled = asked
        for r, c in reading.uncertain_cells:
            reading.cells[r][c] = CellRead(state=UNSEEN)
        # a guess at an unclear tile could make a suggestion nobody can play, so searches use
        # only the tiles that are certain; the panel asks about the other
        return reading.rack_counter(clear=True)

    @staticmethod
    def _touches_tile(
        reading: Reading, r: int, c: int, states=(COMMITTED, RECENT), but: Collection = ()
    ) -> bool:
        """A new tile always joins the others, so an unclear square with no tile beside it is
        part of the game's interface, not a tile worth asking about."""
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < len(reading.cells) and 0 <= cc < len(reading.cells[0]):
                near = reading.cells[rr][cc]
                if near.letter and near.state in states and (rr, cc) not in but:
                    return True
        return False

    def _notes(self, reading: Reading, fixed) -> None:
        """What the player should know, without stopping the suggestions."""
        unsure = [
            ("rack", i, *((t.answers[0], t.answers) if t.answers else (t.letter, t.candidates)))
            for i, t in enumerate(reading.rack)
            if t.uncertain
        ]
        self._unclear_rack = _looks(reading)[1]
        unsure += [("cell", (r, c), letter, cands) for r, c, letter, cands in self._walled]
        self._walled = []
        notice = ""
        self._guessing = False
        if unsure:
            kind, where, guess, answers = unsure[0]
            name = f"Rack tile {where + 1}" if kind == "rack" else f"Square {square_name(*where)}"
            more = f" (+{len(unsure) - 1} more)" if len(unsure) > 1 else ""
            says, tap = f"looks like {guess.upper()}" if guess else "is unclear", "its letter"
            if any(ch.isupper() for ch in answers) and any(ch.islower() for ch in answers):
                says, tap = f"shows {guess.upper()} but may be a blank", "which it is"
            notice = f"{name} {says}; plays leave it out until you tap {tap}{more}"
        elif fixed is not None and any(was != now for _, _, was, now in fixed.changed):
            r, c, was, now = next(x for x in fixed.changed if x[2] != x[3])
            notice = f"Read {was or '?'} at {square_name(r, c)} as {now}: only {now} makes a word"
            self._assumed, self._guessing = (notice, self.clock()), True
        elif self._assumed is not None and self.clock() - self._assumed[1] < ASSUMED_SHOWN:
            notice = self._assumed[0]
        self.rack_covered = n = reading.rack_covered
        if n:
            some = "A rack tile is" if n == 1 else f"{n} rack tiles are"
            covered = f"{some} partly covered; plays leave {'it' if n == 1 else 'them'} out."
            notice = f"{covered} {notice}".rstrip()
        self.notice, self.unsure = notice, tuple(unsure)
        if not unsure:
            self._asked = None

    def _end_notice(self, now: float) -> None:
        """A letter that the word list settled and that reads well by now: take the note away."""
        if self._assumed is None or now - self._assumed[1] < ASSUMED_SHOWN:
            return
        text, self._assumed = self._assumed[0], None
        if self.notice.endswith(text) and not self._guessing:
            shown, self.notice = self.notice, self.notice.removesuffix(text).rstrip()
            if self._snapshot.notice == shown:
                self._publish(replace(self._snapshot, notice=self.notice))

    def confirm_tile(self, kind: str, where, answer: str) -> bool:
        """The player named an unclear tile (a small letter is a blank), or said that it is no
        tile: learn it, read again."""
        if self._asked is None:
            return False
        reading, frame = self._asked
        if kind == "rack":
            self.recognizer.learn_from_corrections(frame, reading, {}, {where: answer})
            if answer == NO_TILE:  # the rack is shorter, but no tile is in the player's hand
                self._confirmed_rack_size -= 1
                self._own_tiles -= 1
        else:
            tile = None if answer == NO_TILE else (answer.upper(), answer.islower())
            self.recognizer.learn_from_corrections(frame, reading, {where: tile})
            self.memory.remember(*where, tile, reading.grid.pitch_x)
            self._keep_tiles()
        self._answers_changed()
        still = self.hold is None and self._candidate_sig == self._stable_sig is not None
        self.rescan()
        self._answered = still
        return True

    def _drop_question(self) -> None:
        """A question belongs to the position on show. If it still applies to the next one, it
        is asked again then."""
        self.notice, self.unsure, self._asked = "", (), None

    def _drop_plays(self, detail: str) -> None:
        self._drop_question()
        self._set(Status.READING, detail)

    def _recall(self, reading: Reading) -> None:
        """Played tiles never change, so a known tile settles an unclear read of its square, and a
        clear one that takes it for a similar letter at another zoom. A tile in the player's hand
        can also cover it. With too little else in view that looks as before, an unclear shape
        that cannot be its letter, and that similar letter, can be another game's: then the word
        list or the player decides."""
        for (r, c), known in list(self.memory.tiles.items()):
            cell = reading.cells[r][c]
            if (r, c) in self._covered:
                pass
            elif not cell.letter or cell.state == TENTATIVE:
                continue
            elif self._was_fading(reading, cell, known):
                del self.memory.tiles[(r, c)]
                continue
            elif cell.uncertain and not cell.is_other(known.letter):
                can_be = known.score == NAMED or known.letter in (cell.letter, *cell.candidates)
                if not (can_be or self._familiar):
                    continue
            elif (cell.letter, cell.blank) == known[:2] or not self._misread(reading, cell, known):
                continue
            elif self._disputed:
                same_letter = cell.letter == known.letter
                reading.cells[r][c] = replace(
                    cell,
                    uncertain=True,
                    reason="possible blank" if same_letter else "letter is unclear",
                    blank_unsure=cell.blank_unsure or cell.blank != known.blank,
                    only_blank=same_letter,
                    letter_score=cell.letter_score if same_letter else 0.5,
                    candidates=tuple(dict.fromkeys((cell.letter, known.letter))),
                )
                continue
            reading.cells[r][c] = replace(
                cell,
                letter=known.letter,
                blank=known.blank,
                state=cell.state if cell.state in (COMMITTED, RECENT) else COMMITTED,
                uncertain=False,
                blank_unsure=False,
                only_blank=False,
                reason="",
                letter_score=known.score,
                value=known.stamp,
                own_value=False,
            )

    @staticmethod
    def _similar(reading: Reading, cell: CellRead, known: KnownTile) -> bool:
        """At another zoom one tile can read as two similar letters. At the same zoom it reads as
        it did before, so there another letter is another tile."""
        zoomed = abs(reading.grid.pitch_x - known.size) > SAME_SIZE * known.size
        return zoomed and known.letter in (cell.letter, *cell.candidates)

    @staticmethod
    def _was_fading(reading: Reading, cell: CellRead, known: KnownTile) -> bool:
        """The number of a blank that fades in looks normal at first. The same size shows a tile in
        the same way, so what the number shows now counts."""
        sure = known.blank or known.score == NAMED
        same_size = abs(reading.grid.pitch_x - known.size) <= SAME_SIZE * known.size
        return cell.odd_value and cell.letter == known.letter and same_size and not sure

    def _misread(self, reading: Reading, cell: CellRead, known: KnownTile) -> bool:
        """The known tile was read better than this clear read of it, or the player named it."""
        if not self._similar(reading, cell, known):
            return False
        if cell.letter == known.letter:  # as a blank once, and once as a normal tile
            return known.score == NAMED or reading.grid.pitch_x < known.size
        return known.score > cell.letter_score

    def _another_game(self, reading: Reading) -> bool:
        """A played tile never leaves its square or changes, and its number stays, unless the
        board is another game's or a play was taken back. This looks at the view before known
        tiles settle it. A shape that is unclear, or that another zoom can explain, is no proof:
        then more tiles must look as they did than look different."""
        self._familiar = self._disputed = self._under_hand = False
        self._covered, changed = set(), set()
        odd = same = misread = gone = 0
        for (r, c), known in self.memory.tiles.items():
            cell = reading.cells[r][c]
            if cell.state == TENTATIVE:
                changed.add((r, c))
            elif cell.state == UNSEEN or (cell.uncertain and cell.letter is None):
                continue
            elif cell.no_tile:
                reading.cells[r][c] = CellRead(state=UNSEEN)  # something lies over the tile
            elif cell.letter is None:
                return True
            elif cell.uncertain and not cell.is_other(known.letter):
                same += cell.letter == known.letter
                odd += known.letter not in (cell.letter, *cell.candidates)
            elif (cell.letter, cell.blank) == known[:2]:
                if known.stamp and reading.renumbered(cell, known.stamp):
                    changed.add((r, c))
                else:
                    same += 1
            elif not self._similar(reading, cell, known):
                changed.add((r, c))
            elif self._misread(reading, cell, known):
                misread += 1
            else:
                odd += 1
        for (r, c), letters in self.memory.unclear.items():
            cell = reading.cells[r][c]
            if cell.state != UNSEEN and (cell.only_blank or not cell.uncertain):
                same += cell.letter in letters
                odd += cell.letter is not None and cell.letter not in letters
                gone += cell.letter is None
        if odd or changed:  # else something else than a tile was there
            odd += gone
        # a tile in the player's hand can lie over a played one
        covered = same > 1 and any(
            len(changed - hand) + bool(changed & hand) <= self._in_hand(reading, changed - hand)
            for hand in (set(), *_hands(changed, self._vague))
        )
        moved = changed and not covered and (self._moved(reading) or (0,))[0]
        if changed and not covered and not moved:
            return True
        if odd >= max(1, same) and len(reading.rack) >= self._own_tiles:
            return True
        self._familiar = same > odd + misread
        self._disputed = misread > 0 and not self._familiar
        self._under_hand = bool(changed) and not covered
        self._covered = changed if covered else set()
        return False

    @property
    def _vague(self) -> set[tuple[int, int]]:
        """The squares whose letter is unclear now, and was not so while all tiles were in the
        rack."""
        return self._unclear - self._unclear_then

    def _in_hand(self, reading: Reading, over: Collection[tuple[int, int]]) -> int:
        """How many tiles left the rack and are not on the board. None if the rack, or what lies
        over these squares, is not all from the tiles that the player had."""
        shown = [_shows(reading.cells[r][c]) for r, c in over]
        new = _new_tiles(self._own, self._own_tiles, self._unsure_rack, *_looks(reading), shown)
        return 0 if new else max(0, self._own_tiles - len(reading.rack))

    def _another_board(self, reading: Reading) -> bool:
        """The known tiles are not the ones on the board: it shows another game, or the view
        before was placed wrongly. Otherwise they settle what is unclear in the reading."""
        other = self._another_game(reading)
        self._off = self._misplaced(reading, other)
        if other or self._off is not None:
            return True
        self._recall(reading)
        return False

    def _misplaced(self, reading: Reading, other: bool) -> tuple[int, int] | None:
        """The pattern of a board can repeat, so a view of a part of it can be placed some periods
        off. Its tiles then turn up that far from the known ones. Returns how far, or (0, 0) if
        that is so for a part of them only, which are out of view now."""
        known, cells, period = self.memory.tiles, reading.cells, self.profile.period
        if period is None or not getattr(self.recognizer, "tracks_view", False):
            return None
        away = [(r, c) for r, c in known if cells[r][c].state == UNSEEN]
        if not away and not other:
            return None
        seen: dict[str, list[tuple[int, int]]] = {}
        for r, row in enumerate(cells):
            for c, cell in enumerate(row):
                if cell.letter and not cell.uncertain:
                    seen.setdefault(cell.letter, []).append((r, c))
        moves = {
            (r - r0, c - c0)
            for (r0, c0), tile in known.items()
            for r, c in seen.get(tile.letter, ())
            if not (r - r0) % period[0] and not (c - c0) % period[1]
        }
        some_stay = (0, 0) in moves
        for down, across in moves - {(0, 0)}:
            tiles = {square: known[square] for square in (away if some_stay else known)}
            tiles = move_squares(tiles, down, across, len(cells), len(cells[0]))
            shown = [
                cells[r][c].letter == tile.letter
                for (r, c), tile in tiles.items()
                if cells[r][c].state != UNSEEN and not cells[r][c].uncertain
            ]
            if 2 * sum(shown) > len(shown) and sum(shown) >= min(2, len(known)):
                return (0, 0) if some_stay else (down, across)
        return None

    def _start_over(self, frame) -> Reading:
        """Forget what belonged to the squares of the old board, and read the picture without it.
        If only the place was wrong, the tiles are known and move to their squares."""
        self.last_confirmed = self._assumed = None
        if self._off is not None:
            self.recognizer.shift(*self._off)
        if self._off is not None and any(self._off):
            self.memory.shift(*self._off, self.profile.height, self.profile.width)
        else:
            self.memory.forget()
            self._own_tiles = 0
            new_game = getattr(self.recognizer, "new_game", None)
            if new_game is not None:
                new_game()
        self._keep_tiles(new=False)
        reading = self.last_reading = self._read_frame(frame)
        self.last_grid = reading.grid  # the board can be at another place than for the old tiles
        self._another_board(reading)
        return reading

    def _showing(self) -> bool:
        snap = self._snapshot
        return snap.status == Status.READY and snap.result is not None and snap.board is not None

    def _wait_for_submit(self) -> None:
        """Tiles are being placed: keep the suggestion in view until they are submitted. A search
        for that same position with better known numbers goes on."""
        if self._refining is None or not self._showing():
            self._refining = None
            self._keep_only_later_plays()
        if self._showing():
            snap = self._snapshot
            self._set(
                Status.READY,
                WAITING,
                result=snap.result,
                published_at=snap.published_at,
                solve_ms=snap.solve_ms,
                **self._keep(snap),
            )
        else:
            self._drop_plays(WAITING)

    def _fresh_letters(self, reading: Reading, shown: Collection[set] = ()) -> int:
        """How many clear tiles, in the rack or shown on the board, the last confirmed rack did
        not hold."""
        rack, size = self.last_confirmed[1], self._confirmed_rack_size
        return _new_tiles(rack, size, self._unsure_rack, *_looks(reading), [*shown])

    def _news(self, reading: Reading, hand: bool, held: bool = False) -> BoardNews | None:
        """What is new on the board since the last confirmed position. None when a played tile
        vanished or has another number. A square that looks as it did then is not new, and with
        every tile in the rack a lone unclear shape is no tile. No lone shape ends a held play:
        the tiles of a move always join the others."""
        before = self.last_confirmed[0]
        if (before.height, before.width) != (len(reading.cells), len(reading.cells[0])):
            return None
        news = BoardNews()
        stamps = before.stamps
        alone = isolated(reading, 1, SHAPES) if self.soft and (held or not hand) else ()
        for r, row in enumerate(reading.cells):
            for c, cell in enumerate(row):
                if cell.letter and cell.state == RECENT:
                    news.highlighted.add((r, c))
                if cell.state == UNSEEN or before.is_unknown(r, c):
                    continue
                was = before.cells[r][c]
                if (r, c) in alone and (cell.uncertain or held):
                    continue
                if self._as_confirmed(reading, r, c):
                    continue
                if cell.uncertain:
                    # an unclear read of a known tile is fine; a new tile-like glyph is not
                    if was is None and cell.letter is not None:
                        news.unclear.add((r, c))
                        if not cell.unclear_letter and self._touches_tile(reading, r, c, SHAPES):
                            news.shown[(r, c)] = _shows(cell)
                    elif was is not None and cell.is_other(was[0]) and not hand:
                        news.changed.add((r, c))
                    continue
                now = (cell.letter, cell.blank) if cell.letter else None
                if now == was:
                    if (r, c) in stamps and reading.renumbered(cell, stamps[(r, c)]):
                        return None
                    news.same += was is not None
                    continue
                if now is None:
                    return None
                if was is not None and not hand:
                    news.changed.add((r, c))
                    continue
                news.shown[(r, c)] = _shows(cell)
                # a played tile never changes: the hand is over it
                (news.clear if was is None else news.unclear).add((r, c))
        return news

    def _keep_look(self, reading: Reading, sig) -> None:
        """Remember the look that the confirmed position is from. Squares that are out of view now
        looked as they did before."""
        cells = reading.cells
        away = {(r, c): ch for (r, c), ch in self._read_as.items() if cells[r][c].state == UNSEEN}
        self._read_as, self._confirmed_sig = away | reading.read_as, sig
        in_hand = self._vague if len(reading.rack) < self._own_tiles else set()
        self._unclear_then = self._unclear - in_hand

    def as_confirmed(self, reading: Reading, own: Collection) -> dict[tuple[int, int], Cell]:
        """What the position has on the squares that it did not take as the reader shows them, if
        they still show the same. The tiles on `own` are those of the held play."""
        if self.last_confirmed is None:
            return {}
        board = self.last_confirmed[0]
        same = [sq for sq in self._read_as if self._as_confirmed(reading, *sq, own)]
        return {square: board.get(*square) for square in same}

    def _as_confirmed(self, reading: Reading, r: int, c: int, own: Collection = ()) -> bool:
        """The position has something else on this square, but the look that it is from showed
        this too. A certain letter that was alone there is a tile when another one is beside it."""
        if (r, c) not in self._read_as:
            return False
        cell = reading.cells[r][c]
        if cell.unclear_letter:
            return True
        joined = not self.last_confirmed[0].get(r, c)
        joined = joined and self._touches_tile(reading, r, c, but=own)
        return cell.letter == self._read_as[(r, c)] and not joined

    def _moved(self, reading: Reading, held=False) -> tuple[int, set[tuple[int, int]]] | None:
        """What the player did since the last confirmed position and did not submit yet: how many
        tiles left the rack, and the squares that are new on the board.

        None when the view contradicts that position. Squares that were unknown, unclear squares
        and tiles from the rack do not count as contradictions; a tile that appeared otherwise,
        or one that changed or vanished without a hand over it, does.
        """
        if self.last_confirmed is None:
            return None
        taken = max(0, self._confirmed_rack_size - len(reading.rack))
        news = self._news(reading, hand=bool(taken), held=held)
        if news is None or news.changed:
            return None

        # while tiles are out of the rack, unclear new squares are those tiles: placed, or in
        # the player's hand overlapping up to four squares. With the rack unchanged a new tile
        # is someone else's move.
        def fits(hand: set) -> bool:
            shown = [look for square, look in news.shown.items() if square not in hand]
            return not self._fresh_letters(reading, shown)

        hands = (set(), *_hands(news.shown, self._vague))
        if len(news.clear) > taken or len(news.unclear) > 4 * taken or not any(map(fits, hands)):
            return None
        # with an empty bag the rack stays short after a submit; the new tiles are the last move
        # then, so they have its highlight and no other tile does. A lone shape is a label, but
        # without a held play it can be the tile in the player's hand
        new = news.clear | news.unclear
        joined = {square for square in new if self._touches_tile(reading, *square, SHAPES)}
        if joined and joined == news.highlighted:
            return None
        return taken, joined or new

    def _consistent(self, reading: Reading) -> bool:
        """Nothing in view contradicts the shown position. A new tile with a highlight does: it
        was just played."""
        moved = self._moved(reading)
        return moved is not None and all(reading.cells[r][c].state != RECENT for r, c in moved[1])

    def _check_detail(self, reading: Reading) -> str:
        if SCALE_CHANGED in reading.warnings:
            return "Board size changed; recalibrate"
        parts = []
        n = len(reading.uncertain_cells)
        if n:
            parts.append(f"{n} square{'s' if n != 1 else ''} to check")
        if reading.rack_uncertain:
            parts.append("rack to check")
        parts += [w for w in reading.warnings]
        return "; ".join(parts) or "Check tiles"

    def _confirm(
        self,
        board: Board,
        rack: Counter,
        order: list[str],
        now: float,
        doubted=(),
    ) -> None:
        self._confirmed_rack_size = max(sum(rack.values()), self._rack_tiles)
        self._keep_own(board, rack)
        board, coverage = self.memory.update(board, rack, doubted)
        self.last_confirmed = (board, Counter(rack), order)
        self._confirmed_at = now
        self._refining = None
        pid = position_id(board, rack, self.profile, self.lexicon_version)
        base = dict(pid=pid, board=board, rack=Counter(rack), confirmed_at=now, coverage=coverage)
        if pid in self.cache:
            self.cache.move_to_end(pid)
            self._set(
                Status.READY, "", result=self.cache[pid], published_at=now, solve_ms=0.0, **base
            )
            telemetry.emit("publish", cached=True, solve_ms=0.0, moves=len(self.cache[pid].moves))
            if self.cache[pid].more:
                self._search(pid, board, rack)
            return
        if not rack:
            empty = SearchResult([], True, 0, 0.0)
            hidden = self.last_reading is not None and self.last_reading.rack_covered
            why = "Rack is covered" if hidden else "Rack is empty"
            self._set(Status.READY, why, result=empty, published_at=now, **base)
            return
        self._search(pid, board, rack)
        if self._showing() and self._refines(board, rack):
            snap = self._snapshot
            self._refining = (pid, base)
            self._set(
                Status.READY,
                "Updating",
                result=snap.result,
                published_at=snap.published_at,
                solve_ms=snap.solve_ms,
                **self._keep(snap),
            )
            return
        self._set(Status.SOLVING, "Solving", **base)

    def _played(self, board: Board, rack: Counter) -> Counter:
        """The player's tiles that are not in the rack and can be among the new ones of the
        board."""
        before = self.last_confirmed[0]
        new = (tile for tile in board.tiles() if before.get(tile.row, tile.col) is None)
        return (self._own - rack) & Counter(BLANK if x.blank else x.letter for x in new)

    def _keep_own(self, board: Board, rack: Counter) -> None:
        """A tile that left the rack and is not on the board is still the player's."""
        size, out = self._confirmed_rack_size, self._own - rack
        unsure = self._unclear_rack if self.unsure else []
        new = _new_tiles(self._own, self._own_tiles, self._unsure_rack, rack, unsure, [])
        if new or self.last_confirmed is None:
            self._own_tiles = size
        else:
            played = self._played(board, rack)
            self._own_tiles = max(size, self._own_tiles - played.total())
            out -= played
        self._own = rack + out if self._own_tiles > size else Counter(rack)
        self._unsure_rack = unsure

    def _search(self, pid: str, board: Board, rack: Counter) -> None:
        if pid == self._searching:
            return
        self._searching = pid
        self.searches_started += 1
        self.solver.submit(
            pid, board.to_rows(), rack_to_str(rack), board.stamp_list(), board.bounds
        )

    def _cancel_search(self) -> None:
        self._searching = None
        self.solver.cancel()

    def _keep_only_later_plays(self) -> None:
        """Stop the search, unless it finds the later plays of the position on show."""
        snap = self._snapshot
        if self._showing() and snap.result.more:
            self._search(snap.pid, snap.board, snap.rack)
        else:
            self._cancel_search()

    def _look_ahead(self, reading: Reading, memory: BoardMemory) -> None:
        """Start the search one frame before the position is confirmed. Its result is shown only
        if the last frame agrees; otherwise it is dropped like any other old result. It works on
        a copy of what is remembered."""
        rack = reading.rack_counter()
        taken, _ = self._moved(reading) or (0, ())
        if not rack or reading.tentative_squares() or taken:
            return
        reading = copy.copy(reading)
        reading.cells = [list(row) for row in reading.cells]
        if self.soft:
            drop_isolated(reading)
        if self.lexicon is not None:
            self._settle(reading)
        if not reading.confident:
            return
        board, _ = memory.update(reading.placed(), rack, self._hidden_tiles(reading, memory))
        pid = position_id(board, rack, self.profile, self.lexicon_version)
        if pid not in self.cache:
            self._search(pid, board, rack)

    def _refines(self, board: Board, rack: Counter) -> bool:
        """The new board only reveals squares the shown one did not know; same rack."""
        shown = self._snapshot.board
        if self._snapshot.rack != rack or (shown.width, shown.height) != (
            board.width,
            board.height,
        ):
            return False
        return all(
            shown.is_unknown(r, c) or board.cells[r][c] == shown.cells[r][c]
            for r in range(board.height)
            for c in range(board.width)
        )

    def _drain(self, now: float) -> None:
        outcomes = self.solver.poll()
        fatal = getattr(self.solver, "fatal", None)
        if fatal and (self._snapshot.status == Status.SOLVING or self._refining is not None):
            self._refining = None
            self._set(Status.CHECK, f"Solver stopped: {fatal}", **self._keep(self._snapshot))
        elif fatal and self._showing() and self._snapshot.result.more:
            self._no_later_plays(fatal)
        for outcome in outcomes:
            res = outcome.result
            ahead = outcome.pid == self._searching
            if ahead and not (res is not None and res.more):
                self._searching = None
            known = self.cache.get(outcome.pid)
            if res is not None and res.complete and (known is None or known.more):
                self.cache[outcome.pid] = res
                self.cache.move_to_end(outcome.pid)
                while len(self.cache) > CACHE_SIZE:
                    self.cache.popitem(last=False)
            snap = self._snapshot
            refining = self._refining
            if refining is not None and outcome.pid == refining[0]:
                self._refining = None
                if snap.status == Status.READY and snap.detail in ("Updating", WAITING):
                    if res is None:
                        self._set(Status.CHECK, f"Search failed: {outcome.error}", **refining[1])
                        continue
                    self._set(
                        Status.READY,
                        WAITING if snap.detail == WAITING else "",
                        result=res,
                        published_at=now,
                        solve_ms=res.elapsed * 1000,
                        **refining[1],
                    )
                    continue
            if self._showing() and outcome.pid == snap.pid and snap.result.more:
                if res is None:
                    self._no_later_plays(outcome.error)
                elif not res.more:
                    self._publish(replace(snap, result=res))
                continue
            if snap.status != Status.SOLVING or outcome.pid != snap.pid:
                self.stale_discarded += not ahead
                continue
            if res is None:
                self._set(Status.CHECK, f"Search failed: {outcome.error}", **self._keep(snap))
                continue
            self._set(
                Status.READY,
                "",
                result=res,
                published_at=now,
                solve_ms=res.elapsed * 1000,
                **self._keep(snap),
            )
            telemetry.emit(
                "publish", cached=False, solve_ms=round(res.elapsed * 1000, 2), moves=len(res.moves)
            )

    def _no_later_plays(self, why: str) -> None:
        """The first plays stay, and the views say that the list is not complete."""
        self.event(f"no later plays: {why}")
        snap = self._snapshot
        self._publish(replace(snap, result=replace(snap.result, complete=False, more=False)))

    @staticmethod
    def _keep(snap: Snapshot) -> dict:
        return dict(
            pid=snap.pid,
            board=snap.board,
            rack=snap.rack,
            confirmed_at=snap.confirmed_at,
            coverage=snap.coverage,
        )

    def apply_corrections(
        self,
        board_fixes: dict[tuple[int, int], CellFix | tuple[str, bool] | None],
        rack: str | None = None,
        rack_fixes: dict[int, str] | None = None,
        asked: Reading | None = None,
    ) -> bool:
        """Apply the correction grid, which was filled in for the reading `asked`. In the typed
        rack, "-" is a place without a tile. Returns True when the position could be confirmed. It
        cannot if the loop sees another one by now."""
        reading = self._check_reading
        if reading is None or self._snapshot.status != Status.CHECK:
            return False
        if asked is not None and _look(asked) != _look(reading):
            return False
        frame = self._stable_frame
        letters = [BLANK if t.blank else t.letter for t in reading.rack]
        typed = None
        if rack is not None:
            typed = [NO_TILE if ch == "-" else ch.upper() for ch in rack if not ch.isspace()]
            if len(typed) == len(letters):
                rack_fixes = {
                    i: ch
                    for i, (t, ch) in enumerate(zip(reading.rack, typed, strict=True))
                    if t.uncertain or ch != letters[i]
                }
        self.recognizer.learn_from_corrections(frame, reading, board_fixes, rack_fixes)
        consolidate = getattr(self.recognizer, "consolidate", None)
        if consolidate is not None:
            consolidate(reading, confirmed=True)
        try:
            return self._corrected(reading, frame, board_fixes, rack_fixes, letters, typed)
        finally:
            if board_fixes:
                self._keep_tiles()
            self._answers_changed()

    def _corrected(self, reading: Reading, frame, board_fixes, rack_fixes, letters, typed) -> bool:
        """Confirm the position that the correction grid gives. typed: the rack, if it was."""
        fixes = {k: as_fix(v) for k, v in board_fixes.items()}
        cells, submitted = [], True
        for r, row in enumerate(reading.cells):
            out = []
            for c, cell in enumerate(row):
                fix = fixes.get((r, c))
                if fix is None and cell.state == UNSEEN:
                    out.append(WALL_CELL)
                elif fix is not None:
                    out.append((fix.letter, fix.blank) if fix.letter and fix.played else None)
                    submitted &= fix.played or not fix.letter
                elif cell.uncertain:
                    return False
                else:
                    played = cell.letter and cell.state not in ("tentative", "unknown")
                    out.append((cell.letter, cell.blank) if played else None)
                    submitted &= played or not cell.letter
            cells.append(out)
        if not submitted:
            self._check_reading = self._read = None
            self._drop_plays(WAITING)
            return True
        placed = reading.placed()
        board = Board(len(cells[0]), len(cells), cells, placed.stamps, placed.bounds)
        if typed is not None:
            letters = typed
        else:
            for i, ch in (rack_fixes or {}).items():
                if i < len(letters):
                    letters[i] = ch
            if any(t.uncertain for i, t in enumerate(reading.rack) if i not in (rack_fixes or {})):
                return False
        no_tiles = letters.count(NO_TILE)
        letters = [ch for ch in letters if ch != NO_TILE]
        if not all(letters):
            return False
        rack_counter = Counter(letters)
        self._rack_tiles = len(reading.rack) - no_tiles
        self._own_tiles = max(0, self._own_tiles - no_tiles)
        self._check_reading = self._read = None
        again = self.recognizer.read(frame)
        if again.confident and again.placed() == board and again.rack_counter() == rack_counter:
            self._stable_sig = again.signature()
            self._candidate_sig = self._stable_sig
        self.memory.keep(reading, self._guessed, {})
        self._confirm(board, rack_counter, letters, self.clock())
        self._keep_look(reading, self._candidate_sig)
        self._soft_sig = None
        for (r, c), fix in fixes.items():
            self.memory.tiles.pop((r, c), None)
            if fix.letter and fix.played:
                self.memory.remember(r, c, (fix.letter, fix.blank), reading.grid.pitch_x)
        return True

    def recalibrated(self) -> None:
        """Call after the recognizer's calibration was replaced or updated."""
        self._change = None
        self.rescan()


def snapshot_age(snap: Snapshot, now: float) -> float | None:
    return None if snap.published_at is None else now - snap.published_at


__all__ = [
    "NO_TILE",
    "WAITING",
    "LiveController",
    "Snapshot",
    "Status",
    "snapshot_age",
    "tile_answers",
]
