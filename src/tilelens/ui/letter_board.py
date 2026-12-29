"""Every letter as a key, for a tile that none of the suggested letters names."""

from __future__ import annotations

import string

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QGridLayout, QVBoxLayout, QWidget

from tilelens.rules.profile import BLANK
from tilelens.ui.cards import LetterKey, restyle
from tilelens.ui.design import Label, Space

COLUMNS = 9
GAP = 5
KEY_HEIGHT = 26
LEAST = 22  # width of the narrowest key


class LetterBoard(QWidget):
    """A to Z, and the blank: a rack tile is blank, a blank on the board shows a letter too.

    It stands in for the plays and is as tall as they were, so no key moves when it opens."""

    chosen = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._scale = 1.0
        self.kind = ""
        letters = string.ascii_uppercase
        self.normal, self._normal_grid = self._block(letters)
        self.blank, self._blank_grid = self._block(letters.lower())
        self.blank_key = self._key(BLANK, "Blank tile", "A blank tile")
        self.caption = Label("A blank tile that shows", "footnote", "secondary")
        lay = QVBoxLayout(self)
        self._lay = lay
        lay.addLayout(self._normal_grid)
        lay.addWidget(self.caption)
        lay.addLayout(self._blank_grid)
        lay.addWidget(self.blank_key)
        lay.addStretch(1)
        self.set_scale(1.0)
        self.set_kind("cell")

    def _key(self, answer: str, text: str = "", name: str = "") -> LetterKey:
        key = LetterKey(least=LEAST)
        key.set_answer(answer, text or answer.upper(), name)
        key.clicked.connect(lambda: self.chosen.emit(key.answer))
        return key

    def _block(self, letters: str) -> tuple[list[LetterKey], QGridLayout]:
        grid = QGridLayout()
        keys = [self._key(ch) for ch in letters]
        for i, key in enumerate(keys):
            grid.addWidget(key, i // COLUMNS, i % COLUMNS)
        for column in range(COLUMNS):
            grid.setColumnStretch(column, 1)
        return keys, grid

    @property
    def keys(self) -> list[LetterKey]:
        """The keys on show."""
        if self.kind == "rack":
            return [*self.normal, self.blank_key]
        return [*self.normal, *self.blank]

    def set_kind(self, kind: str) -> None:
        if kind == self.kind:
            return
        self.kind = kind
        for w in (self.caption, *self.blank):
            w.setVisible(kind != "rack")
        self.blank_key.setVisible(kind == "rack")

    def set_scale(self, scale: float) -> None:
        self._scale = scale
        side, gap = round(Space.M * scale), round(GAP * scale)
        self._lay.setContentsMargins(side, 0, side, 0)
        self._lay.setSpacing(gap)
        for grid in (self._normal_grid, self._blank_grid):
            grid.setSpacing(gap)
        for key in (*self.normal, *self.blank, self.blank_key):
            key.set_scale(scale)
            key.setFixedHeight(round(KEY_HEIGHT * scale))
        restyle(self.caption, "footnote", scale)


__all__ = ["LetterBoard"]
