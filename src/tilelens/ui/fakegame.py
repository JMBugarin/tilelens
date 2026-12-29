from __future__ import annotations

import itertools
import random
import time

import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from tilelens.platforms.base import Region
from tilelens.synth.game import FakeGame
from tilelens.synth.lively import LivelyGame
from tilelens.ui.calibrate_dialog import to_qimage


class FakeGameWindow(QWidget):
    """A window that plays a synthetic crossword-style tile game by itself.

    Used for the demo, the end-to-end tests and the screenshots in the docs. A player can lay
    tiles too: the script waits, and submits them HAND_STEPS after the last one.
    """

    HAND_STEPS = 40

    stepped = Signal(str)

    def __init__(
        self,
        seed: int = 3,
        theme: str = "meadow",
        cell: int = 36,
        step_ms: int = 100,
        script: bool = True,
        lively: bool = False,
    ):
        super().__init__()
        self.setWindowTitle("Fake tile game")
        self.lively = lively  # drawn at each look, because it moves by itself
        self.game = (LivelyGame if lively else FakeGame)(seed=seed, theme=theme, cell=cell)
        self.rng = random.Random(seed)
        self.view = QLabel()
        self.view.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.view)
        self.frame_cache: np.ndarray | None = None
        self.events: list[tuple[float, str]] = []
        self._action = None
        self._ticks = 0
        self._idle = 0
        self.last_change_at = time.monotonic()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.step)
        self.redraw()
        if script:
            self.timer.start(step_ms)

    def redraw(self) -> None:
        self.frame_cache = self.game.frame()
        self.previous_position = getattr(self, "frame_position", None)
        self.frame_position = self.game.position()
        pix = QPixmap.fromImage(to_qimage(self.frame_cache))
        self.view.setPixmap(pix)
        self.view.setFixedSize(pix.size())

    def current_frame(self) -> np.ndarray | None:
        if self.lively:
            self.redraw()
        return None if self.frame_cache is None else self.frame_cache.copy()

    def capture_region(self) -> Region:
        top_left = self.view.mapToGlobal(QPoint(0, 0))
        return Region(top_left.x(), top_left.y(), self.view.width(), self.view.height())

    def _next_action(self):
        if self.game.tentative and self.game.naming is None:
            return "submit", self.game.submit()
        roll = self.rng.random()
        if roll < 0.3:
            return "opponent", self.game.opponent_move(frames=4)
        if roll < 0.45:
            return "shuffle", self.game.shuffle(frames=3)
        if roll < 0.75:
            return "place", itertools.chain(
                self.game.place_best(), self._hold(12), self.game.submit()
            )
        return "wait", self._hold(self.rng.randint(15, 30))

    def _hold(self, n):
        for _ in range(n):
            yield

    def step(self) -> None:
        self._ticks += 1
        if self._ticks % 10 == 0:
            self.game.tick_timer()
        if self._action is None:
            if self._idle > 0 or self.game.naming is not None:
                self._idle -= 1
                self.redraw()
                return
            name, gen = self._next_action()
            self._action = (name, gen)
            self.events.append((time.monotonic(), f"start {name}"))
        name, gen = self._action
        try:
            next(gen)
            self.last_change_at = time.monotonic()
        except StopIteration:
            self._action = None
            self._idle = 20
            self.events.append((time.monotonic(), f"stable after {name}"))
            self.stepped.emit(name)
        self.redraw()

    def _by_hand(self, act, event) -> None:
        if self._action is not None:
            return  # the script has the board
        self._idle = self.HAND_STEPS
        act(event.position().x(), event.position().y())
        self.last_change_at = time.monotonic()
        if not self.lively:
            self.redraw()

    def mousePressEvent(self, event) -> None:
        self._by_hand(self.game.press, event)

    def mouseMoveEvent(self, event) -> None:
        self._by_hand(self.game.carry, event)

    def mouseReleaseEvent(self, event) -> None:
        self._by_hand(self.game.release, event)

    def keyPressEvent(self, event) -> None:
        if self.game.naming is None or self.game.lists_letters:
            super().keyPressEvent(event)
            return
        self.game.name_blank(event.text().upper())
        self.redraw()

    def show_game(self, game: FakeGame) -> None:
        self.game = game
        self._action = None
        self.redraw()
