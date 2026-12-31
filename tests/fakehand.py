"""A hand for tests: it plays on a fake game and sends no event to the system."""

import math

from tilelens.placing.hand import SHAKE, Hand


class FakeHand(Hand):
    available = True

    def __init__(self, game, at=(5.0, 5.0)):
        """`game` has press, carry and release (each x, y) and name_blank (a letter)."""
        self.game = game
        self._origin = None
        self.at = at
        self.down = False
        self.trusted = True
        self.front = True
        self.watching = False
        self.player = ""
        self.covers = lambda at: 1
        self.frame = None  # of the window
        self.log: list[tuple] = []
        self.asked = self.opened = 0
        self.through = False
        self.hovers = False  # the game also hears of a pointer without a button

    @property
    def player(self):
        """What the player pressed. As with the real hand, a press counts only while it watches."""
        return self._player

    @player.setter
    def player(self, pressed):
        if self.watching or not pressed:
            self._player = pressed

    def allowed(self):
        return self.trusted

    def ask(self):
        self.asked += 1

    def open_settings(self):
        self.opened += 1

    def let_through(self, win_id, on):
        self.through = on

    @property
    def at(self):
        return self._at

    @at.setter
    def at(self, at):
        if self._origin is not None and math.dist(at, self._origin) > SHAKE:
            self.player = "You moved the mouse"
        self._at = at

    def moving(self):
        self._origin = None

    def position(self):
        return self.at

    def move(self, at):
        self.at = at
        if self.down or self.hovers:
            self.game.carry(*at)

    def press(self, at):
        assert at == self.at and not self.down
        self.down = True
        self.log.append(("press", at))
        self.game.press(*at)

    def release(self, at):
        assert self.down
        self.at, self.down = at, False
        self.log.append(("release", at))
        self.game.release(*at)

    def type(self, letter):
        assert not self.down
        self.log.append(("type", letter))
        self.game.name_blank(letter)

    def window_at(self, at):
        return self.covers(at)

    def frame_of(self, window):
        return self.frame

    def in_front(self, window):
        return self.front

    def watch(self):
        if not self.watching:
            self._origin = self.at
            self.watching, self.player = True, ""

    def unwatch(self):
        self._origin = None
        self.watching = False

    def touched(self):
        return self.player
