"""The mouse and the keyboard, behind one small interface. Tests use a fake one."""

from __future__ import annotations

import sys

from tilelens.placing.plan import Point

SHAKE = 8.0
PRESSED = "You pressed a mouse button"


class Hand:
    """This one can do nothing: placing is not available on this system."""

    available = False

    def allowed(self) -> bool:
        """The system lets TileLens send mouse events."""
        return False

    def ask(self) -> None:
        """Make the system show its own permission prompt."""

    def open_settings(self) -> None:
        """Open the page of the system settings where the permission is."""

    def include(self, win_id: int) -> None:
        """This native window of TileLens is a game: the one of the demo."""

    def let_through(self, win_id: int, on: bool) -> None:
        """Clicks go through this native window of TileLens: its shadow lies over the game."""

    def position(self) -> Point:
        raise NotImplementedError

    def move(self, at: Point) -> None:
        """Move the pointer, with the button as it is."""
        raise NotImplementedError

    def press(self, at: Point) -> None:
        raise NotImplementedError

    def release(self, at: Point) -> None:
        raise NotImplementedError

    def type(self, letter: str) -> None:
        raise NotImplementedError

    def window_at(self, at: Point) -> int | None:
        """The window that a click there goes to. None if it is one of TileLens's own."""
        raise NotImplementedError

    def frame_of(self, window: int) -> tuple[float, float, float, float] | None:
        """Left, top, width and height of this window. None if the system does not tell."""
        return None

    def in_front(self, window: int) -> bool:
        """The app of this window has the keyboard."""
        raise NotImplementedError

    def watch(self) -> None:
        """Start to notice what the player does. A second call before unwatch() changes nothing."""

    def moving(self) -> None:
        """The hand is about to send its own movements."""

    def unwatch(self) -> None:
        """Stop noticing it."""

    def touched(self) -> str:
        """What the player pressed since watch(), or nothing."""
        return ""


def get_hand(platform: str | None = None) -> Hand:
    if (platform or sys.platform) == "darwin":
        from tilelens.placing.macos import MacHand

        return MacHand()
    return Hand()
