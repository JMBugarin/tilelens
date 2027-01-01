"""A fake game that moves and shows its effects as Letter League does, measured in a recording.

A tile in the hand trails behind the pointer, and it drops on the square under its own middle.
A laid tile looks like a rack tile until the turn is played. Outlines, puffs, flying pieces, a
speech bubble and a growing PLAY button cover parts of the board for a while.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Iterator

import cv2
import numpy as np

from tilelens.rules.board import Tile
from tilelens.rules.legality import IllegalPlacement, check_placement
from tilelens.rules.profile import BLANK
from tilelens.synth.game import FakeGame
from tilelens.synth.render import COMMITTED, UI_FONT, Rect, _rounded, _text, draw_tile

TRAILS = 0.13  # seconds
RAISED = 0.07  # all sizes are in squares
HOVERED = 1.15
IN_HAND = 0.7
SEE_THROUGH = 0.85
PUFFS = 0.5
PIECES = 1.0
GROWN = 1.4

VIOLET, BLUE, PALE = (220, 60, 120), (240, 175, 140), (240, 200, 210)
GRAY, WHITE = (150, 150, 150), (255, 255, 255)
CONFETTI = (VIOLET, (90, 200, 120), (80, 200, 248))


class LivelyGame(FakeGame):
    def __init__(self, *args, clock: Callable[[], float] = time.monotonic, **kw):
        super().__init__(*args, **kw)
        self.clock = clock
        self.pointer = (0.0, 0.0)
        self.held_at: tuple[float, float] | None = None  # the middle of the tile in the hand
        self.pressed: list[str] = []  # the game's own buttons
        self.says = "It's your turn!"
        self.outlined: set[tuple[int, int]] = set()  # all tiles of the words that are valid
        self._dragged = False
        self._moved_at = clock()
        self._judged_at = float("-inf")
        self._landed: dict[tuple[int, int], float] = {}

    # the player's hand

    def _follow(self) -> None:
        now = self.clock()
        if self.held_at is not None:
            left = math.exp(-(now - self._moved_at) / TRAILS)
            (px, py), (x, y) = self.pointer, self.held_at
            self.held_at = (px + (x - px) * left, py + (y - py) * left)
        self._moved_at = now

    def target(self) -> tuple[int, int] | None:
        """The outlined square: it gets the tile."""
        self._follow()
        if self.held_at is None:
            return None
        (x, y), (ox, oy), pitch = self.held_at, self.geometry.origin, self.geometry.pitch
        square = (int((y - oy) // pitch), int((x - ox) // pitch))
        free = self.board.in_bounds(*square) and not self.board.occupied(*square)
        return square if free and square not in self.tentative else None

    def buttons(self) -> dict[str, Rect]:
        bx, by, bw, bh = self.geometry.board
        rx, _, rw, _ = self.geometry.rack
        c = self.cell
        top, high, wide = by + bh + round(0.1 * c), round(0.8 * c), round(rw * 0.32)
        grown = round(GROWN * c) if self.outlined else 0
        return {
            "SWAP": (rx, top, wide, high),
            "PLAY": (rx + (rw - wide) // 2, top - grown, wide, high + grown),
            "RECALL": (rx + rw - wide, top, wide, high),
        }

    def press(self, x: float, y: float) -> None:
        self._follow()
        self.pointer = (x, y)
        for name, (bx, by, bw, bh) in self.buttons().items():
            if bx <= x < bx + bw and by <= y < by + bh:
                self.pressed.append(name)
                return
        super().press(x, y)
        if self.taken is not None and not self.picked:
            self.held_at, self._dragged = (x, y), False

    def carry(self, x: float, y: float) -> None:
        self._follow()
        self._dragged |= math.dist((x, y), self.pointer) > 1
        self.pointer = (x, y)

    def release(self, x: float, y: float) -> None:
        self._follow()
        self.pointer = (x, y)
        if self.held_at is None:
            return
        if self._dragged:
            self._put_down(x, y)
        else:
            self.held_at, self.picked = None, True

    def _put_down(self, x: float, y: float) -> None:
        before = set(self.tentative)
        super()._put_down(*(self.held_at or (x, y)))
        self.held_at = None
        for square in self.tentative.keys() - before:
            self._landed[square] = self.clock()
            self._judge()

    def name_blank(self, letter: str) -> None:
        if self.naming is not None:
            super().name_blank(letter)
            self._judge()

    def _judge(self) -> None:
        rack = self.position()[1]
        tiles = [Tile(r, c, letter, blank) for (r, c), (letter, blank) in self.tentative.items()]
        self.outlined = set()
        try:
            words = check_placement(self.board, rack, tiles, self.profile, self.lexicon)
        except IllegalPlacement as exc:
            self.says = "Invalid Word" if exc.code == "invalid_word" else "Invalid Placement"
            return
        self.says = ""
        self.outlined = {(cell.row, cell.col) for word in words for cell in word.cells}
        self._judged_at = self.clock()

    def submit(self) -> Iterator[None]:
        self.outlined, self.says = set(), ""
        yield from super().submit()

    def recall(self) -> Iterator[None]:
        self.outlined, self.says = set(), ""
        yield from super().recall()

    # the picture

    def scene(self):
        scene = super().scene()
        for square in self.tentative:
            del scene.tiles[square]
        return scene

    def laid_rect(self, square: tuple[int, int]) -> Rect:
        """A laid tile lies a little higher than its square, and it grows under the pointer."""
        x, y, w, _ = self.geometry.cell_rect(*square)
        px, py = self.pointer
        side = round(w * HOVERED) if x <= px < x + w and y <= py < y + w else w
        lift = round(w * RAISED)
        return (x - (side - w) // 2, y - (side - w) // 2 - lift, side, side)

    def frame(self) -> np.ndarray:
        self._follow()
        now, theme, c = self.clock(), self.scene().theme_obj, self.cell
        img = super().frame()

        def tile(rect, letter, blank=False, alpha=1.0):
            color = theme.rack_letter or (theme.blank_letter if blank else theme.letter)
            draw_tile(
                img, rect, letter, blank, COMMITTED, theme, self.profile, alpha, letter_color=color
            )

        def square_line(rect, color, wide=0.06):
            _rounded(img, rect, round(rect[2] * theme.radius), color, max(2, round(c * wide)))

        def button(name, rect, color, text, size=0.35):
            x, y, w, h = rect
            _rounded(img, rect, c // 8, color)
            _text(img, text, (x + w / 2, y + h / 2), c * size, UI_FONT, WHITE)

        self._draw_outline(img)
        for square in sorted(self.tentative, key=lambda s: self.laid_rect(s)[2]):
            tile(self.laid_rect(square), *self.tentative[square])
        for square, at in self._landed.items():
            self._draw_puffs(img, square, (now - at) / PUFFS)
        if self.outlined and now - self._judged_at < PIECES:
            self._draw_pieces(img, now - self._judged_at)
        for name, rect in self.buttons().items():
            color = theme.tile if name != "PLAY" else (240, 80, 145) if self.outlined else GRAY
            button(name, rect, color, name)
        if self.says:
            x, y, _, h = self.geometry.board
            bubble = (x + c // 4, y + h - round(1.6 * c), round(4.6 * c), round(1.2 * c))
            _rounded(img, bubble, c // 4, WHITE)
            middle = (bubble[0] + bubble[2] / 2, bubble[1] + bubble[3] / 2)
            _text(img, self.says, middle, c * 0.3, UI_FONT, (70, 90, 220))
        if self.held_at is not None:
            square_line(self.geometry.rack_slots[self.taken], VIOLET)
            if (square := self.target()) is not None:
                square_line(self.geometry.cell_rect(*square), VIOLET)
            letter, side = self.rack[self.taken], round(IN_HAND * c)
            x, y = self.held_at
            rect = (round(x - side / 2), round(y - side / 2), side, side)
            tile(rect, None if letter == BLANK else letter, alpha=SEE_THROUGH)
        return img

    def _draw_outline(self, img: np.ndarray) -> None:
        wide = max(2, round(self.cell * 0.065))
        around, inside = np.zeros(img.shape[:2], np.uint8), np.zeros(img.shape[:2], np.uint8)
        for square in self.outlined:
            x, y, w, h = self.geometry.cell_rect(*square)
            around[y - 2 * wide : y + h + wide, x - wide : x + w + wide] = 1
            inside[y : y + h, x : x + w] = 1
        img[(around & ~inside & 1).astype(bool)] = BLUE

    def _draw_puffs(self, img: np.ndarray, square: tuple[int, int], age: float) -> None:
        if age >= 1:
            return
        x, y, w, h = self.geometry.cell_rect(*square)
        over = img.copy()
        for i in range(7):
            turn, far = i * math.tau / 7, w * (0.8 + 0.3 * age)
            at = (round(x + w / 2 + far * math.cos(turn)), round(y + h / 2 + far * math.sin(turn)))
            cv2.circle(over, at, round(w * (0.3 - 0.12 * age)), PALE, -1, cv2.LINE_AA)
        cv2.addWeighted(over, 0.9 * (1 - age), img, 1 - 0.9 * (1 - age), 0, dst=img)

    def _draw_pieces(self, img: np.ndarray, age: float) -> None:
        rng, c = random.Random(round(self._judged_at * 1000)), self.cell
        squares = sorted(self.outlined)
        for _ in range(3 * len(squares)):
            x, y, w, h = self.geometry.cell_rect(*rng.choice(squares))
            x += rng.random() * w + rng.uniform(-1, 1) * c * age
            y += rng.random() * h + c * (2 * age * age - rng.random() * age)
            box = cv2.boxPoints(((x, y), (0.14 * c, 0.14 * c), rng.uniform(0, 90) + 200 * age))
            cv2.fillPoly(img, [box.astype(np.int32)], rng.choice(CONFETTI), cv2.LINE_AA)


__all__ = ["LivelyGame"]
