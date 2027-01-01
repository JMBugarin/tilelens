"""Carries a play out, one tile at a time, and looks at the game after each one."""

from __future__ import annotations

import contextlib
import itertools
import math
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator
from dataclasses import replace

from tilelens.placing.hand import SHAKE, Hand
from tilelens.placing.plan import (
    MORE_LIE,
    UNCLEAR,
    CannotPlace,
    Point,
    Square,
    Step,
    View,
    plan,
    shows_other,
)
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
LATE = 2  # checks: so long the system can take to show the pointer where the hand sent it
AIM = 0.25  # of a square or a rack tile: so far from its middle the pointer is still on it
FAR = 2.0  # squares: a tile in the hand that is farther from a square does not hide it
TRIES = 2
STILL_SELECTED = (
    "The {} of your rack is still selected in the game. Click that tile once to put it back"
)
MAYBE_SELECTED = (
    "TileLens cannot see if the {} of your rack is still selected in the game. "
    "If it is, click that tile once. Then click the play again"
)
NOT_SEEN = "TileLens cannot see square {}. Check that the {} lies there"
UNREAD = "TileLens cannot read the blank on {}. Check that its letter is {}"
SELECTED = "A tile of your rack is selected in the game. Click that tile once to put it back"


def named(step: Step) -> str:
    return "blank" if step.blank else step.letter


class Placer:
    """Moves the tiles of one play with the hand. Drive it with step(), and give it each new look
    at the game with look(). It ends by itself: finished() then gets the reason, or nothing if
    every tile lies on its square.

    The game acts on a press, a release on a square, a click and a key. The hand sends one of
    these only at once after _gate() and after a look that is newer than its last movement."""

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
        self.picked: Step | None = None  # the game holds this tile selected after a click on it
        self._view: View | None = None
        self._before: View | None = None
        self._looks = 0
        self._fixed: View | None = None
        self._window: int | None = None
        self._down = self._holds = self._watching = False
        self.pending_release: Point | None = None

    def watch(self) -> None:
        """The player clicked the play. What the player does from here on stops the hand, and
        the pointer goes back to this place at the end."""
        self._home = self._sent = self._shown = self.hand.position()
        self._trail = deque([self._home], maxlen=LATE + 1)
        self._shaken = 0.0
        self._watching = True
        self.hand.watch()

    def start(
        self, play: Move, board: Board, rack: Counter, unread: int = 0, covered: int = 0
    ) -> None:
        if self.pending_release is not None:
            raise CannotPlace("The mouse button may still be down")
        if not self._watching:
            self.watch()
        self.running = True
        self.left = len(play.tiles)
        self.play, self.board, self.rack = play, board, rack
        self.unread, self.hidden = unread, covered
        self._own = {(t.row, t.col) for t in play.tiles}
        self._lies: set[Square] = set()  # a look showed the tile there after its drop
        self._right: set[Square] = set()  # a look showed the right tile there
        self._named: set[Square] = set()  # the blank there took the letter from the hand
        self._view = self._before = self._seen = self._fixed = self._window = self._why = None
        self._showed: View | None = None  # the newest look that showed the board
        self.picked = None
        self._down = self._holds = self._went = False
        self._work = self._place_all()

    def look(self, view: View | None) -> None:
        """The newest look at the game, or None if the board is not in view."""
        self._before, self._view = self._view, view
        if view is not None and view.squares:
            self._showed = view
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
        if self.pending_release is not None:
            self.retry_release()
            return
        if not self.running:
            self._unwatch()  # of a click that the hand did not start to act on
            return
        if self._down and self._holds and not now:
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
            if self._holds:
                with contextlib.suppress(Exception):
                    at = self._back(tell=True)
                self.hand.move(at)
        finally:
            self.pending_release = at
            try:
                self._release(at)
            except Exception:
                self._release(at)
                raise

    def retry_release(self) -> None:
        if self.pending_release is None:
            return
        try:
            self._release(self.pending_release)
        except Exception:
            return
        self.hand.move(self._home)

    def _end(self, why: str) -> None:
        self.running = False
        if why and self.picked is not None:
            why = f"{why}. {STILL_SELECTED.format(named(self.picked))}"
        try:
            try:
                self._unwatch()
            finally:
                if self._went and not self._down:
                    self.hand.move(self._home)
        finally:
            self.finished(why)

    def _unwatch(self) -> None:
        if self._watching:
            self._watching = False
            self.hand.unwatch()

    def _bring_back(self) -> Iterator[float]:
        self._sent = self.hand.position()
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
        then, now, (x, y) = self._seen, self._showed, self._from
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

        def on_board(at: Point) -> bool:
            return any(_near(at, square, now.pitch / 2) for square in squares)

        def over_board(at: Point) -> bool:
            """Something can hide the square here, for example a rack that floats over it."""
            row, col = min(now.squares, key=lambda sq: math.dist(now.squares[sq], at))
            x, y = now.squares[row, col]
            row, col = row + (at[1] - y) / now.pitch, col + (at[0] - x) / now.pitch
            return -0.8 < row < self.board.height - 0.2 and -0.8 < col < self.board.width - 0.2

        places = []
        for new, old in itertools.product(now.rack, then.rack):
            if new.letter == old.letter:
                f = new.width / old.width
                f = f if abs(f - 1) > 0.05 else 1.0
                places.append((new.at[0] + (x - old.at[0]) * f, new.at[1] + (y - old.at[1]) * f))
        if now.rack:

            def votes(at: Point) -> tuple[int, float]:
                same = sum(math.dist(at, other) < 0.3 * now.pitch for other in places)
                return same, -min(
                    math.dist(at, to) for to in ((stays,) if sure else (stays, beside))
                )

            best = max(places, key=votes, default=stays)
            xs = [tile.at[0] for tile in now.rack]
            row = any(abs(best[1] - tile.at[1]) < tile.width / 2 for tile in now.rack)
            if (row and min(xs) <= best[0] <= max(xs)) or not over_board(best):
                return best
            # tiles that changed their places can tell a wrong one: a tile in the rack is in view
            return min((tile.at for tile in now.rack), key=lambda at: math.dist(at, best))

        if on_board(beside):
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

    def _mind_the_player(self, rests: bool = False) -> None:
        """`rests`: the pointer had the time to come to where the hand sent it last."""
        if touched := self.hand.touched():
            raise CannotPlace(touched)
        now = self.hand.position()
        self._trail.append(self._sent)
        # on its way the pointer can still show at a place where the hand had it before
        places = [self._sent] if rests else self._trail
        away = min(math.dist(now, at) for at in places)
        # a pointer that stays where the player left it did not move again
        self._shaken = 0.97 * self._shaken + min(away, math.dist(now, self._shown))
        self._shown = now
        if max(away, self._shaken) > SHAKE:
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

    def _gate(self, at: Point, what: str) -> None:
        """The last checks before an event that the game acts on. No yield may follow."""
        self._mind_the_player(rests=True)
        self._check_front()
        self._check_window(at, what)

    def _fresh(self) -> Iterator[float]:
        """The next look. It is newer than each movement of the hand up to here."""
        seen, until = self._looks, self.clock() + LANDS
        while self._looks == seen:
            if self.clock() >= until:
                raise CannotPlace("The board is not in view")
            yield LOOK
        return self._view

    def _sure(self, check: Callable[[View], object]) -> Iterator[float]:
        """The next look that passes this check, with what the check gives for it. The check
        raises the reason to stop. Effects of the game can hide or change a square for a moment,
        so that reason must stay. No yield follows the check: the caller can act on the look."""
        since = None
        while True:
            view = yield from self._fresh()
            try:
                if view is None or not view.squares:
                    raise CannotPlace("The board is not in view")
                return view, check(view)
            except CannotPlace:
                since = self.clock() if since is None else since
                if self.clock() >= since + STAYS:
                    raise

    def _plan(self, view: View) -> list[Step]:
        if view.picked is not None and self.picked is None:
            raise CannotPlace(SELECTED)
        known = self._known(view)
        return plan(self.play, self.board, self.rack, known, self.unread, self.hidden, self._right)

    # the work

    def _place_all(self) -> Iterator[float]:
        view, steps = yield from self._steps()
        self._fixed = view
        for step in steps:
            self._check_window(step.start, f"the {step.letter} in your rack")
            self._check_window(step.end, f"square {square_name(*step.square)}")
        self.left = len(steps)
        self._right = self._own - {step.square for step in steps}
        tries: Counter = Counter()
        while steps:
            # from the bottom up: the game's button grows over the lowest rows
            step, *others = sorted(steps, key=lambda s: (s.blank, -s.end[1]))
            if tries[step.square] >= TRIES:
                name = square_name(*step.square)
                raise CannotPlace(f"The {named(step)} did not stay on {name}")
            self._check_front()
            view = None
            if (yield from self._take(step)):
                held = len(self._seen.rack) + self._seen.covered
                yield from self._drop(step)
                tries[step.square] += 1
                dropped = self._looks
                if others:  # go there while the game shows where this tile landed
                    yield from self._glide(others[0].start)
                again = tries[step.square] < TRIES
                view = yield from self._landed(step, held, again, dropped)
                if view is not None:
                    self._lies.add(step.square)
                    self._right.add(step.square)
                    self.left = len(steps) - 1
                    if step.blank:
                        view = yield from self._name_blank(step)
            view, steps = yield from self._steps(view)
        for tile in self.play.tiles:
            square = tile.row, tile.col
            shown = view.tiles.get(square, UNCLEAR)
            if tile.blank and shown == BLANK:
                raise CannotPlace(_choose(tile.letter))
            if tile.blank and shown == UNCLEAR and square not in self._named:
                raise CannotPlace(UNREAD.format(square_name(*square), tile.letter))

    def _steps(self, view: View | None = None) -> Iterator[float]:
        """The newest look and what is left to do. Effects of the game can hide or change a
        square for a moment, so a reason to stop must stay."""
        since = None
        while True:
            if view is None:
                view = yield from self._settled()
            try:
                return view, self._plan(view)
            except CannotPlace:
                since = self.clock() if since is None else since
                if self.clock() >= since + STAYS:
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
        unseen = None in (self._view, self._before)
        raise CannotPlace("The board is not in view" if unseen else "The board does not keep still")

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
        """Wait until a look shows the tile out of the rack and on its square. None if the game
        put it back in the rack and it may be tried again."""
        start, name = self.clock(), square_name(*step.square)
        what = named(step)
        while self.clock() < start + LANDS:
            view = yield from self._settled(dropped)
            shown = view.tiles.get(step.square)
            out = len(view.rack) + view.covered < held
            if shown is not None:
                fits = out and shown.upper() in (UNCLEAR, BLANK, step.letter)
                with contextlib.suppress(CannotPlace):  # another tile can be back in the rack
                    # another letter is this tile, misread, only if the plan says so
                    fits = fits or all(s.square != step.square for s in self._plan(view))
                if fits:
                    return view
            if shown is None and not out and self.clock() > start + STAYS:
                if again:
                    return None
                break
        if out and step.square not in view.squares:
            # a tile that the look shows on another square is the better reason
            there = {step.square: step.end}, {step.square: UNCLEAR}
            self._plan(replace(view, squares=view.squares | there[0], tiles=view.tiles | there[1]))
            raise CannotPlace(NOT_SEEN.format(name, what))
        self._plan(view)
        raise CannotPlace(f"The {what} did not land on {name}")

    def _take(self, step: Step) -> Iterator[float]:
        """Press the rack tile of this step, or click it. The rack can change on the way there:
        the look after the last movement tells where the tile is. False if that look shows the
        tile on its square, and the hand took nothing."""
        kind, at, until = BLANK if step.blank else step.letter, step.start, self.clock() + LANDS
        while True:
            yield from self._glide(at)
            yield REST
            view, steps = yield from self._sure(self._plan)
            todo = next((s for s in steps if s.square == step.square), None)
            if todo is None:
                return False
            if any(t.letter == kind and _near(at, t.at, AIM * t.width) for t in view.rack):
                break
            if self.clock() >= until:
                raise CannotPlace("The rack does not keep still")
            at = todo.start
        self._gate(at, "your rack")
        self._seen = view
        if self.way.tiles == "click":
            yield from self._click(at, step)
        else:
            self._press(at)
        return True

    def _drop(self, step: Step) -> Iterator[float]:
        """Let the tile go on its square, or click the square. The board can move under the
        pointer: the look after the last movement tells where the square is."""
        name, at, until = f"square {square_name(*step.square)}", step.end, self.clock() + LANDS
        drags = self.way.tiles != "click"

        def shows(view: View) -> None:
            if not drags:
                if step.square not in view.squares:
                    raise CannotPlace(f"The game covers {name}")
                self._free(view, step)
            # a clicked tile stays in the rack: the tile at its place is no other one
            rest = tuple(t for t in view.rack if not _near(self._from, t.at, t.width / 2))
            # or it lies under a cover, if the rack still has as many tiles as at the pickup
            had = len(self._seen.rack) + self._seen.covered
            under = rest == view.rack and len(rest) + view.covered == had
            without = {"rack": rest, "covered": view.covered - under}
            if drags:
                # by game, the rack shows a tile in the hand at its place until it lies, or not. The
                # hand hides what lies beside the square, or that tile is back in the rack
                back, near = (self._with_tile_down(view, step, then) for then in (False, True))
                for one in (back, replace(back, **without), near):
                    with contextlib.suppress(CannotPlace):
                        return self._plan(one)
            else:
                near = replace(view, tiles=view.tiles | {step.square: _laid(step)})
            self._plan(replace(near, **without))

        while True:
            for pause in self._glide(at):
                yield pause
                # the tile in the hand hides the square soon: what lies there shows only before
                far = drags and math.dist(self._sent, at) > FAR * self._seen.pitch
                if far and self._view is not None and step.square in self._view.tiles:
                    yield from self._sure(lambda view: self._free(view, step))
            came = self.clock()
            if drags:
                yield HOLD
            while True:
                view, _ = yield from self._sure(shows)
                to, reach = _middle(view, step.square), AIM * view.pitch
                if _near(at, to, reach):
                    # in the game a tile trails behind the pointer: a look shows when it is there
                    there = step.square in view.tiles or self.clock() >= came + HOLD_AT_MOST
                    if there or not drags:
                        self._gate(at, name)
                        if drags:
                            self._release(at)
                        else:
                            yield from self._click(at)
                        return
                elif self.clock() >= until:
                    raise CannotPlace("The board does not keep still")
                elif (before := self._before) is not None and before.squares:
                    # one look alone can be wrong: the square moved if the look before agrees
                    if _near(_middle(before, step.square), to, reach):
                        break
            at = to

    def _free(self, view: View, step: Step) -> None:
        """This look shows no tile on the square of this step."""
        name, shown = square_name(*step.square), view.tiles.get(step.square)
        if shown in (UNCLEAR, BLANK):
            raise CannotPlace(f"Square {name} is hard to read")
        if shown is not None:
            other = shows_other(step.square, shown, step.letter)
            raise CannotPlace(MORE_LIE if shown.upper() == step.letter else other)

    def _with_tile_down(self, view: View, step: Step, then: bool) -> View:
        """This look in a drag, as if the tile in the hand lay on its square. That tile hides or
        blurs the squares under it and beside it. `then`: they count as what the look at the pickup
        showed. A letter on its square is that tile, but not for a blank: it has no letter yet."""
        (row, col), tiles = step.square, dict(view.tiles)
        for square in itertools.product(range(row - 1, row + 2), range(col - 1, col + 2)):
            if tiles.get(square, UNCLEAR) in (UNCLEAR, BLANK):
                tiles.pop(square, None)
                if then and square in self._seen.tiles:
                    tiles[square] = self._seen.tiles[square]
        shown = tiles.get(step.square)
        if shown is None or shown.upper() == step.letter:
            if shown is not None and step.blank:
                raise CannotPlace(MORE_LIE)
            tiles[step.square] = _laid(step)
        else:
            raise CannotPlace(shows_other(step.square, shown, step.letter))
        return replace(view, tiles=tiles)

    def _name_blank(self, step: Step) -> Iterator[float]:
        """Give the blank its letter. None if it needs none any more: the player was faster, or the
        game put the blank back in the rack."""
        yield ASKS
        before, asks = yield from self._sure(lambda view: self._asks(view, step))
        if not asks:
            return None
        if self.way.blank == "type":
            self._gate(self.hand.position(), "the blank")
            self.hand.type(step.letter)
        elif self.way.blank == "click" and step.letter in self.way.picker:
            if (before := (yield from self._click_letter(step))) is None:
                return None
        else:
            raise CannotPlace(_choose(step.letter))
        was = before.tiles.get(step.square), before.guesses.get(step.square)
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
                self._named.add(step.square)
                return view
            with contextlib.suppress(CannotPlace):
                if not self._asks(view, step):
                    return None
        raise CannotPlace(_choose(step.letter))

    def _asks(self, view: View, step: Step) -> bool:
        """This look shows the blank on its square, and no letter on it."""
        if any(left.square == step.square for left in self._plan(view)):
            return False
        if (shown := view.tiles.get(step.square)) is None:
            raise CannotPlace(_choose(step.letter))
        return shown in (UNCLEAR, BLANK)

    def _click_letter(self, step: Step) -> Iterator[float]:
        """Click the letter of this blank in the list of the game. The look after the last
        movement shows that letter under the pointer. If no look shows it, the player chooses.
        None if the blank needs no letter any more."""
        at, until = None, self.clock() + LANDS
        while True:
            view, listed = yield from self._sure(lambda view: self._listed(view, step))
            if listed is None:
                return None
            to, reach = listed
            if at is not None and _near(at, to, reach):
                break
            if self.clock() >= until:
                raise CannotPlace(_choose(step.letter))
            at = to
            yield from self._glide(at)
            yield REST
        self._gate(at, f"the letter {step.letter}")
        yield from self._click(at)
        return view

    def _listed(self, view: View, step: Step) -> tuple[Point, float] | None:
        """Where this look shows the letter of the blank in the list of the game, and how far
        from there the pointer is still on it. A game window at the place that the profile gives
        is no list: the look must show the letter there. None if the blank needs no letter."""
        if not self._asks(view, step):
            return None
        shown = view.letters.get(step.letter)
        if view.whole_rack is None or shown is None:
            raise CannotPlace(_choose(step.letter))
        (x, y), size = view.whole_rack
        right, down = self.way.picker[step.letter]
        if not _near(shown, (x + right * size, y + down * size), AIM * size):
            raise CannotPlace(_choose(step.letter))
        return shown, AIM * size

    # movements

    def _glide(self, to: Point) -> Iterator[float]:
        (x, y), start, t = self._sent, self.clock(), 0.0
        while t < 1 and to != (x, y):
            yield FRAME
            # a slow look at the game must not stretch the way, nor turn it into one jump
            t = min(1.0, t + LONGEST_STEP, (self.clock() - start) / GLIDE)
            part = t * t * (3 - 2 * t)
            at = (x + (to[0] - x) * part, y + (to[1] - y) * part)
            self._put(self.hand.move, at if t < 1 else to)

    def _press(self, at: Point, holds: bool = True) -> None:
        """`holds`: the press takes a tile into the hand, and a stop brings it back."""
        self._stayed: bool | None = None
        self._aside: Point | None = None
        self._frame = self.hand.frame_of(self._window)
        self._down, self._holds, self._from = True, holds, at
        self._put(self.hand.press, at)

    def _release(self, at: Point) -> None:
        self._put(self.hand.release, at)
        self._down = False
        self.pending_release = None

    def _click(self, at: Point, picks: Step | None = None) -> Iterator[float]:
        """`picks`: the game holds this tile selected from this click to the next one."""
        self._press(at, holds=False)
        self.picked = picks
        yield REST
        self._release(at)
        yield REST

    def _put(self, act: Callable[[Point], None], at: Point) -> None:
        self._sent = at
        if not self._went:
            self.hand.moving()
        self._went = True
        act(at)


def _near(a: Point, b: Point, reach: float) -> bool:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= reach


def _middle(view: View, square: Square) -> Point:
    """Of this square in this look. The squares in view tell it for one that something hides."""
    if square in view.squares:
        return view.squares[square]
    near = min(view.squares, key=lambda sq: abs(sq[0] - square[0]) + abs(sq[1] - square[1]))
    x, y = view.squares[near]
    return x + (square[1] - near[1]) * view.pitch, y + (square[0] - near[0]) * view.pitch


def _apart(a: View, b: View) -> bool:
    """The board has another size or lies at another place."""
    square = min(a.squares.keys() & b.squares.keys(), default=None)
    return (
        square is None
        or abs(a.pitch - b.pitch) > 0.03 * b.pitch
        or math.dist(a.squares[square], b.squares[square]) > 0.2 * b.pitch
    )


def _laid(step: Step) -> str:
    return step.letter.lower() if step.blank else step.letter


def _choose(letter: str) -> str:
    return f"Choose {letter} for the blank in the game"


__all__ = ["Placer"]
