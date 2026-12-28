"""Carries a play out, one tile at a time, and looks at the game after each one."""

from __future__ import annotations

import math
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator

from tilelens.placing.hand import Hand
from tilelens.placing.plan import UNCLEAR, CannotPlace, Point, Step, View, plan
from tilelens.rules.board import Board
from tilelens.rules.profile import Placing
from tilelens.solver.movegen import Move
from tilelens.state.names import square_name

FRAME = 0.012  # between two events of one movement
GLIDE = 0.15
REST = 0.05  # the game needs a moment to notice a press or a release
ASKS = 0.3  # until the game asks for the letter of a blank
LOOK = 0.03
LANDS = 2.0  # how long a tile may take to show on its square
SHAKE = 8.0  # points in about half a second: a finger that leaves the mouse moves it less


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
        self._down = False

    def start(self, play: Move, board: Board, rack: Counter, unread: int = 0) -> None:
        self.running = True
        self.left = len(play.tiles)
        self.play, self.board, self.rack, self.unread = play, board, rack, unread
        self._view = self._before = self._fixed = self._window = None
        self._down = False
        self._home = self.hand.position()
        self._trail = deque([self._home], maxlen=3)
        self._shaken = 0.0
        self.hand.watch()
        self._work = self._place_all()

    def look(self, view: View | None) -> None:
        """The newest look at the game, or None if the board is not in view."""
        self._before, self._view = self._view, view
        self._looks += 1

    def step(self) -> float:
        """Do the next bit. Returns the seconds until the following one."""
        try:
            self._mind_the_player()
            if self._moved(self._view):
                raise CannotPlace("The board moved")
            return next(self._work)
        except StopIteration:
            self.stop("")
        except CannotPlace as exc:
            self.stop(str(exc))
        except BaseException:
            self.stop("Placing failed")
            raise
        return 0.0

    def stop(self, why: str) -> None:
        if not self.running:
            return
        self.running = False
        self.hand.unwatch()
        if self._down:
            self._down = False
            self.hand.release(self.hand.position())
        self.hand.move(self._home)
        self.finished(why)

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
        fixed = self._fixed
        if view is None or fixed is None:
            return False
        if abs(view.pitch - fixed.pitch) > 0.03 * fixed.pitch:
            return True
        both = view.squares.keys() & fixed.squares.keys()
        square = min(both, default=None)
        return square is None or (
            math.dist(view.squares[square], fixed.squares[square]) > 0.2 * fixed.pitch
        )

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
        view = yield from self._settled("The board is not in view")
        self._fixed = view
        steps = self._plan(view)
        for step in steps:
            self._check_window(step.start, f"the {step.letter} in your rack")
            self._check_window(step.end, f"square {square_name(*step.square)}")
        whole = view.rack if len(steps) == len(self.play.tiles) else ()
        while steps:
            step = steps[0]
            self._check_front()
            yield from self._carry(step)
            self.left = len(steps) - 1
            if step.blank:
                yield from self._name_blank(step, whole)
            view = yield from self._landed(step, len(view.rack))
            steps = self._plan(view)

    def _plan(self, view: View) -> list[Step]:
        return plan(self.play, self.board, self.rack, view, self.unread)

    def _settled(self, missing: str) -> Iterator[float]:
        """Wait for a look from now on that shows the same as the one before it."""
        after, until = self._looks + 1, self.clock() + LANDS
        while self.clock() < until:
            yield LOOK
            if self._looks > after and self._view is not None and self._view == self._before:
                return self._view
        raise CannotPlace(missing)

    def _landed(self, step: Step, held: int) -> Iterator[float]:
        """Wait until the tile is out of the rack and on its square."""
        until, view = self.clock() + LANDS, None
        while self.clock() < until:
            view = yield from self._settled("The board went out of view")
            shown = view.tiles.get(step.square)
            if len(view.rack) < held and shown is not None:
                letter = shown.upper() or view.guesses.get(step.square)
                if not step.blank or letter == step.letter:
                    return view
                if shown != UNCLEAR:
                    break
        if step.blank and view is not None and len(view.rack) < held:
            raise CannotPlace(f"Choose {step.letter} for the blank in the game")
        self.left += 1
        name = square_name(*step.square)
        raise CannotPlace(f"The {'blank' if step.blank else step.letter} did not land on {name}")

    def _carry(self, step: Step) -> Iterator[float]:
        name = f"square {square_name(*step.square)}"
        yield from self._glide(step.start)
        self._check_window(step.start, "your rack")
        yield from self._press(step.start)
        if self.way.tiles == "click":
            yield from self._release(step.start)
        yield from self._glide(step.end)
        self._check_window(step.end, name)
        if self.way.tiles == "click":
            yield from self._press(step.end)
        yield from self._release(step.end)

    def _name_blank(self, step: Step, whole) -> Iterator[float]:
        yield ASKS
        if self.way.blank == "type":
            self._check_front()
            self.hand.type(step.letter)
        elif self.way.blank == "click" and whole and step.letter in self.way.picker:
            right, down = self.way.picker[step.letter]
            xs, size = [t.at[0] for t in whole], whole[0].width
            at = ((min(xs) + max(xs)) / 2 + right * size, whole[0].at[1] + down * size)
            yield from self._glide(at)
            self._check_window(at, f"the letter {step.letter}")
            yield from self._press(at)
            yield from self._release(at)
        else:
            raise CannotPlace(f"Choose {step.letter} for the blank in the game")

    # movements

    def _glide(self, to: Point) -> Iterator[float]:
        x, y = self._trail[-1]
        for i in range(1, round(GLIDE / FRAME) + 1):
            t = i / round(GLIDE / FRAME)
            t = t * t * (3 - 2 * t)
            self._put(self.hand.move, (x + (to[0] - x) * t, y + (to[1] - y) * t))
            yield FRAME
        yield REST

    def _press(self, at: Point) -> Iterator[float]:
        self._down = True
        self._put(self.hand.press, at)
        yield REST

    def _release(self, at: Point) -> Iterator[float]:
        self._put(self.hand.release, at)
        self._down = False
        yield REST

    def _put(self, act: Callable[[Point], None], at: Point) -> None:
        self._trail.append(at)
        act(at)


__all__ = ["Placer"]
