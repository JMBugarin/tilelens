"""Carries a play out, one tile at a time, and looks at the game after each one."""

from __future__ import annotations

import contextlib
import itertools
import math
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator
from dataclasses import replace

from tilelens.placing.hand import Hand
from tilelens.placing.plan import UNCLEAR, CannotPlace, Point, Square, Step, View, plan
from tilelens.rules.board import Board
from tilelens.rules.profile import BLANK, Placing
from tilelens.solver.movegen import Move
from tilelens.state.names import square_name

FRAME = 0.012  # between two events of one movement
GLIDE = 0.12
LONGEST_STEP = 0.25  # of a movement
REST = 0.05  # the game needs a moment to notice a press or a release
# in the game a tile trails behind the pointer, and it drops on the square under its own middle
HOLD = 0.15
HOLD_AT_MOST = 0.8
FOLLOWS = 0.5  # until the tile is where the pointer waits
ASKS = 0.3  # until the game asks for the letter of a blank
LOOK = 0.03
STAYS = 0.5  # what a look shows for this long is no effect of the game
LANDS = 2.0  # how long a tile may take to show on its square
SHAKE = 8.0  # points in about half a second: a finger that leaves the mouse moves it less
TRIES = 2


class Placer:
    """Moves the tiles of one play with the hand. Drive it with step(), and give it each new look
    at the game with look(). It ends by itself: finished() then gets the reason, or nothing if
    every tile lies on its square."""

    def __init__(
        self,
        hand: Hand,
        way: Placing,
        finished: Callable[[str], None],
        clock: Callable[[], float] = time.monotonic,
        covered: Callable[[Point], bool] = lambda at: False,
    ):
        self.hand = hand
        self.way = way
        self.finished = finished
        self.clock = clock
        self.covered = covered  # TileLens hides this point, though a click would go through
        self.running = False
        self.left = 0  # tiles that still have to move
        self._view: View | None = None
        self._before: View | None = None
        self._looks = 0
        self._fixed: View | None = None
        self._window: int | None = None
        self._down = self._watching = False

    def watch(self) -> None:
        """The player clicked the play. What the player does from here on stops the hand, and
        the pointer goes back to this place at the end."""
        self._home = self.hand.position()
        self._trail = deque([self._home], maxlen=3)
        self._shaken = 0.0
        self.hand.watch()
        self._watching = True

    def start(self, play: Move, board: Board, rack: Counter, unread: int = 0) -> None:
        if not self._watching:
            self.watch()
        self.running = True
        self.left = len(play.tiles)
        self.play, self.board, self.rack, self.unread = play, board, rack, unread
        self._own = {(t.row, t.col) for t in play.tiles}
        self._lies: set[Square] = set()  # these have their tile, also if something hides it
        self._view = self._before = self._seen = self._fixed = self._window = self._why = None
        self._down = self._went = False
        self._work = self._place_all()

    def look(self, view: View | None) -> None:
        """The newest look at the game, or None if the board is not in view."""
        self._before, self._view = self._view, view
        self._looks += 1

    def step(self) -> float:
        """Do the next bit. Returns the seconds until the following one."""
        try:
            if self._why is None:
                self._mind_the_player()
                if self._moved(self._view) and self._moved(self._before):
                    raise CannotPlace("The board moved")
            return next(self._work)
        except StopIteration:
            self.stop(self._why or "", now=True)
        except CannotPlace as exc:
            self.stop(str(exc))
        except BaseException:
            self.stop("Placing failed", now=True)
            raise
        return 0.0

    def stop(self, why: str, now: bool = False) -> None:
        """A tile in the hand goes back to the rack first. `now` leaves no time for that."""
        if not self.running:
            self._unwatch()  # of a click that the hand did not start to act on
            return
        if self._down and not now:
            if self._why is None:
                self._why, self._work = why, self._bring_back()
            return
        try:
            if self._down:
                self._lift()
        finally:
            self._end(self._why or why)

    def _lift(self) -> None:
        """The button comes up now, whatever fails: over the rack if a tile is in the hand."""
        at = self._from
        try:
            with contextlib.suppress(Exception):
                at = self._back(tell=True)
            self.hand.move(at)
        finally:
            self._down = False
            self.hand.release(at)

    def _end(self, why: str) -> None:
        self.running = False
        try:
            try:
                self._unwatch()
            finally:
                if self._went:
                    self.hand.move(self._home)
        finally:
            self.finished(why)

    def _unwatch(self) -> None:
        if self._watching:
            self._watching = False
            self.hand.unwatch()

    def _bring_back(self) -> Iterator[float]:
        self._trail.append(self.hand.position())
        end, follows = self.clock() + LANDS, 0.0
        while follows < FOLLOWS and self.clock() < end:
            yield from self._glide(at := self._back())
            start, follows = self.clock(), 0.0
            while follows < FOLLOWS and math.dist(at, self._back()) < 0.2 * self._seen.pitch:
                self._put(self.hand.move, at)
                yield LOOK
                follows = self.clock() - start
            if self._unsure and (follows >= FOLLOWS or self.clock() >= end):
                self._back(tell=True)
                end, follows = self.clock() + LANDS, 0.0
        self._release(at)

    def _back(self, tell: bool = False) -> Point:
        """Where the tile in the hand has its place in the rack now. The rack can move with the
        board or stay: the other rack tiles tell which it was, or else the window. If only the
        squares can tell, the tile first goes where it hides none of them, and then `tell`."""
        self._unsure = False
        then, now, (x, y) = self._seen, self._view or self._before, self._from
        was, frame = self._frame, self.hand.frame_of(self._window)
        stays = x, y
        if sure := None not in (was, frame) and was[2:] == frame[2:]:
            stays = x + frame[0] - was[0], y + frame[1] - was[1]
        if now is None or not _apart(now, then):
            return stays
        beside, squares = stays, [*now.squares.values()]
        if common := now.squares.keys() & then.squares.keys():
            square = min(common, key=lambda sq: math.dist(then.squares[sq], self._from))
            (a, b), (c, d), f = now.squares[square], then.squares[square], now.pitch / then.pitch
            old = [*then.squares.values(), self._from]
            *moved, beside = [(a + (x - c) * f, b + (y - d) * f) for x, y in old]
            squares += moved  # the tile in the hand can hide the square under it
        places = []
        for new, old in itertools.product(now.rack, then.rack):
            if new.letter == old.letter:
                f = new.width / old.width
                f = f if abs(f - 1) > 0.05 else 1.0
                places.append((new.at[0] + (x - old.at[0]) * f, new.at[1] + (y - old.at[1]) * f))
        if places:

            def votes(at: Point) -> tuple[int, float]:
                same = sum(math.dist(at, other) < 0.3 * now.pitch for other in places)
                return same, -min(
                    math.dist(at, to) for to in ((stays,) if sure else (stays, beside))
                )

            return max(places, key=votes)

        def on_board(at: Point) -> bool:
            return any(_near(at, square, now.pitch / 2) for square in squares)

        def over_board(at: Point) -> bool:
            """Something can hide the square here, for example a rack that floats over it."""
            row, col = min(now.squares, key=lambda sq: math.dist(now.squares[sq], at))
            x, y = now.squares[row, col]
            row, col = row + (at[1] - y) / now.pitch, col + (at[0] - x) / now.pitch
            return -0.8 < row < self.board.height - 0.2 and -0.8 < col < self.board.width - 0.2

        if on_board(beside) or not now.squares:
            return stays
        if sure and on_board(stays):
            if tell and self._stayed is None:  # then the rack hides the squares there
                reach = max(tile.width for tile in then.rack) / 2
                self._stayed = not any(_near(stays, at, reach) for at in now.squares.values())
            if self._stayed is None:
                self._unsure = True
                xs, ys = zip(*now.squares.values(), strict=True)
                self._aside = self._aside or (sum(xs) / len(xs), sum(ys) / len(ys))
                return self._aside
            if self._stayed:
                return stays
        elif sure and (over_board(beside) or not over_board(stays)):
            return stays
        # a tile that is let go beside the board goes back to the rack, wherever that is
        return beside if not sure or self.hand.window_at(beside) == self._window else stays

    # what can end it

    def _mind_the_player(self) -> None:
        if touched := self.hand.touched():
            raise CannotPlace(touched)
        # the pointer can still be on its way to where it was sent last
        now = self.hand.position()
        off = min(math.dist(now, at) for at in self._trail)
        self._shaken = 0.97 * self._shaken + off
        if off:
            self._trail.append(now)
        if self._shaken > SHAKE:
            raise CannotPlace("You moved the mouse")

    def _moved(self, view: View | None) -> bool:
        return view is not None and self._fixed is not None and _apart(view, self._fixed)

    def _check_window(self, at: Point, what: str) -> None:
        window = self.hand.window_at(at)
        if window is None or self.covered(at):
            raise CannotPlace(f"TileLens covers {what}. Move it away")
        if self._window is None:
            self._window = window
        if window != self._window:
            raise CannotPlace(f"Another window covers {what}")

    def _check_front(self) -> None:
        if not self.hand.in_front(self._window):
            raise CannotPlace("The game is not in front. Click it once")

    # the work

    def _place_all(self) -> Iterator[float]:
        view, steps = yield from self._steps()
        self._fixed = view
        for step in steps:
            self._check_window(step.start, f"the {step.letter} in your rack")
            self._check_window(step.end, f"square {square_name(*step.square)}")
        whole = view.rack if len(steps) == len(self.play.tiles) else ()
        self.left = len(steps)
        tries: Counter = Counter()
        while steps:
            # from the bottom up: the game's button grows over the lowest rows
            step, *others = sorted(steps, key=lambda s: (s.blank, -s.end[1]))
            self._check_front()
            self._seen = view
            yield from self._carry(step)
            tries[step.square] += 1
            dropped = self._looks
            if others:  # go there while the game shows where this tile landed
                yield from self._glide(others[0].start)
            again = tries[step.square] < TRIES
            view = yield from self._landed(step, len(view.rack), again, dropped)
            if view is not None:
                self._lies.add(step.square)
                self.left = len(steps) - 1
                if step.blank:
                    view = yield from self._name_blank(step, whole, view)
            view, steps = yield from self._steps(view)
        for tile in self.play.tiles:
            if tile.blank and view.tiles.get((tile.row, tile.col)) == BLANK:
                raise CannotPlace(_choose(tile.letter))

    def _steps(self, view: View | None = None) -> Iterator[float]:
        """The newest look and what is left to do. Effects of the game can hide or change a
        square for a moment, so a reason to stop must stay."""
        until = self.clock() + STAYS
        while True:
            if view is None:
                view = yield from self._settled()
            try:
                return view, plan(self.play, self.board, self.rack, self._known(view), self.unread)
            except CannotPlace:
                if self.clock() >= until:
                    raise
            view = None

    def _known(self, view: View) -> View:
        """The look, with the squares of the play that are hidden now."""
        if self._fixed is None:
            return view
        hidden = {sq: at for sq, at in self._fixed.squares.items() if sq in self._own}
        hidden = {sq: at for sq, at in hidden.items() if sq not in view.squares}
        lying = dict.fromkeys(self._lies & hidden.keys(), UNCLEAR)
        return replace(view, squares=view.squares | hidden, tiles=view.tiles | lying)

    def _settled(self, since: int | None = None) -> Iterator[float]:
        """Wait for a look from now on that shows the same as the one before it. `since` is an
        earlier number of looks to count from."""
        after = (self._looks if since is None else since) + 1
        until = self.clock() + LANDS
        while self.clock() < until:
            yield LOOK
            if self._looks > after and self._alike(self._view, self._before):
                return self._view
        raise CannotPlace(
            "The board is not in view" if self._view is None else "The board does not keep still"
        )

    def _alike(self, a: View | None, b: View | None) -> bool:
        """The rack, the squares of the play and the place of the board are the same."""
        if a is None or b is None or len(a.rack) != len(b.rack) or _apart(a, b):
            return False
        rack = all(
            s.letter == t.letter and math.dist(s.at, t.at) < 0.15 * a.pitch
            for s, t in zip(a.rack, b.rack, strict=True)
        )
        shown = [(a.tiles.get(square), b.tiles.get(square)) for square in self._own]
        return rack and all(s == t or (UNCLEAR in (s, t) and None not in (s, t)) for s, t in shown)

    def _landed(self, step: Step, held: int, again: bool, dropped: int) -> Iterator[float]:
        """Wait until the tile is out of the rack and on its square. None if the game put it back
        in the rack and it may be tried again."""
        start = self.clock()
        while self.clock() < start + LANDS:
            view = yield from self._settled(dropped)
            shown = view.tiles.get(step.square)
            if len(view.rack) < held:
                hidden = step.square not in view.squares and self.clock() > start + STAYS
                if shown is not None or hidden:
                    return view
            elif shown is None and self.clock() > start + STAYS:
                if again:
                    return None
                break
        what = "blank" if step.blank else step.letter
        raise CannotPlace(f"The {what} did not land on {square_name(*step.square)}")

    def _carry(self, step: Step) -> Iterator[float]:
        name = f"square {square_name(*step.square)}"
        yield from self._glide(step.start)
        self._check_window(step.start, "your rack")
        if self.way.tiles == "click":
            yield from self._click(step.start)
        else:
            yield from self._press(step.start)
        yield from self._glide(step.end)
        self._check_window(step.end, name)
        if self.way.tiles == "click":
            view = yield from self._settled()
            if step.square not in view.squares:
                raise CannotPlace(f"The game covers {name}")
            yield from self._click(step.end)
        else:
            yield from self._wait_for_tile(step.square)
            self._release(step.end)

    def _wait_for_tile(self, square: Square) -> Iterator[float]:
        start, looks = self.clock(), self._looks
        while self.clock() < start + HOLD_AT_MOST:
            yield LOOK
            shown = self._looks > looks and self._view is not None and square in self._view.tiles
            if shown and self.clock() >= start + HOLD:
                return

    def _name_blank(self, step: Step, whole, view: View) -> Iterator[float]:
        if step.square not in view.tiles:
            raise CannotPlace(_choose(step.letter))
        yield ASKS
        before = self._view or view
        was = before.tiles.get(step.square), before.guesses.get(step.square)
        if self.way.blank == "type":
            self._check_front()
            self.hand.type(step.letter)
        elif self.way.blank == "click" and whole and step.letter in self.way.picker:
            right, down = self.way.picker[step.letter]
            xs, size = [t.at[0] for t in whole], whole[0].width
            at = ((min(xs) + max(xs)) / 2 + right * size, whole[0].at[1] + down * size)
            yield from self._glide(at)
            self._check_window(at, f"the letter {step.letter}")
            yield from self._click(at)
        else:
            raise CannotPlace(_choose(step.letter))
        start = self.clock()
        while self.clock() < start + LANDS:
            view = yield from self._settled()
            shown = view.tiles.get(step.square, BLANK)
            guess = view.guesses.get(step.square)
            if shown == UNCLEAR and was == (shown, guess):
                continue  # a sign that the game draws on a blank without a letter
            letter = shown.upper() or guess
            # a letter that is hard to read is there at least
            if letter == step.letter or (letter is None and self.clock() > start + STAYS):
                return view
        raise CannotPlace(_choose(step.letter))

    # movements

    def _glide(self, to: Point) -> Iterator[float]:
        (x, y), start, t = self._trail[-1], self.clock(), 0.0
        while t < 1 and to != (x, y):
            yield FRAME
            # a slow look at the game must not stretch the way, nor turn it into one jump
            t = min(1.0, t + LONGEST_STEP, (self.clock() - start) / GLIDE)
            part = t * t * (3 - 2 * t)
            self._put(self.hand.move, (x + (to[0] - x) * part, y + (to[1] - y) * part))

    def _press(self, at: Point) -> Iterator[float]:
        yield REST
        self._down, self._from = True, at
        self._stayed: bool | None = None
        self._aside: Point | None = None
        self._frame = self.hand.frame_of(self._window)
        self._put(self.hand.press, at)

    def _release(self, at: Point) -> None:
        self._put(self.hand.release, at)
        self._down = False

    def _click(self, at: Point) -> Iterator[float]:
        yield from self._press(at)
        yield REST
        self._release(at)
        yield REST

    def _put(self, act: Callable[[Point], None], at: Point) -> None:
        self._trail.append(at)
        self._went = True
        act(at)


def _near(a: Point, b: Point, reach: float) -> bool:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= reach


def _apart(a: View, b: View) -> bool:
    """The board has another size or lies at another place."""
    square = min(a.squares.keys() & b.squares.keys(), default=None)
    return (
        square is None
        or abs(a.pitch - b.pitch) > 0.03 * b.pitch
        or math.dist(a.squares[square], b.squares[square]) > 0.2 * b.pitch
    )


def _choose(letter: str) -> str:
    return f"Choose {letter} for the blank in the game"


__all__ = ["Placer"]
