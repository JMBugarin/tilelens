from __future__ import annotations

import base64
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from tilelens.rules.board import WALL_CELL, Board
from tilelens.rules.profile import BLANK, Profile
from tilelens.vision.cells import (
    A_LITTLE,
    ACROSS,
    GLYPH,
    SOLID,
    Blob,
    Glyph,
    board_features,
    extract_glyph,
    find_tile_blobs,
    is_whole,
    lies_across,
    off_line,
    one_digit,
    same_surface,
    to_lab,
)
from tilelens.vision.grid import Grid, detect_grid

COMMITTED = "committed"
RECENT = "recent"
TENTATIVE = "tentative"
UNKNOWN = "unknown"
UNSEEN = "unseen"

MATCH = 3.0
LETTER_MIN = 0.85
LETTER_MARGIN = 0.05
LETTER_LIKE = 0.6
INK_SPLIT = 12.0
BLANK_OFF_LINE = 15.0  # the color of a normal value stays within this of a mix with the tile's
BLANK_COLOR = 25.0
RACK_LEAD = 5.0
MAX_TEMPLATES = 8
MAX_NO_TILES = 40
HOME = {"cell": "board", "rack": "rack"}
NO_INK = 0.012  # less of a square than this is no letter
SIGN = 24  # the size of the picture that tells the sign on a start square
SIGN_EDGE = 3  # of it: the grid can be off by this, and a tile beside it can reach so far
SAME_SIGN = 16.0  # the sign is within 11 of itself at any zoom, and each tile is 24 or more off


EMPTY_MATCH = 0.85
SCALE_TOLERANCE = 0.03
SCALE_CHANGED = "board size changed since calibration; recalibrate"
OTHER_COLOR = "tile color not seen during calibration"


PRIOR_MIN = 0.85  # a stock-font shape must match this well to name a letter never seen
PRIOR_MARGIN = 0.07
PRIOR_SKIP = 0.93  # a learned template this close already explains the glyph
PRIOR_SCORE = 0.96  # stands in for the score of a prior-named letter; see Recognizer.match

LETTER_MIN_STRICT = 0.95
SAME_TILE = 0.98
SAME_PICTURE = 0.92  # the player's answer that something is no tile holds for a shape this like it
SAME_COLOR = 20.0
NEAR = 0.75  # of a square: what stays there on the screen is still the same thing
CROSS_WEIGHT = 0.3  # a shape learned from the rack says less about a tile on the board
ROUND = "CDGOQ"  # a small picture can lose the stroke that tells these letters apart
SAME_SHAPE = 0.98  # below this a round letter can also be another one
ROUND_LEAD = 0.12  # then its stock-font shape must lead the other round letters by this much
ROUND_KNOWN = -0.08  # or be at most this far behind, if learned shapes compare the two
CROSS_MIN = 0.92
CROSS_MARGIN = 0.04


def letter_ok(letter: str | None, s1: float, s2: float, strict: bool = False) -> bool:
    if letter is None or s1 < (LETTER_MIN_STRICT if strict else LETTER_MIN):
        return False
    return s1 - s2 >= (LETTER_MARGIN if s1 < 0.95 else LETTER_MARGIN / 2)


class CalibrationError(ValueError):
    pass


def _require(valid: bool) -> None:
    if not valid:
        raise ValueError("damaged calibration record")


def _number(value, *, positive=False) -> float:
    _require(type(value) in (int, float) and math.isfinite(value))
    _require(not positive or value > 0)
    return float(value)


def _integer(value, minimum=0) -> int:
    _require(type(value) is int and minimum <= value <= 2**31 - 1)
    return value


def _flag(value) -> bool:
    _require(isinstance(value, bool))
    return value


def _items(value, length=None) -> list:
    _require(isinstance(value, list) and (length is None or len(value) == length))
    return value


def _color(value, length=3) -> np.ndarray:
    parts = [_number(n) for n in _items(value, length)]
    _require(all(abs(n) <= 255 for n in parts))
    return np.array(parts, np.float32)


def _letter(value) -> str:
    _require(isinstance(value, str) and len(value) == 1 and value.isalpha())
    _require(value == value.upper())
    return value


@dataclass
class Proto:
    mean: np.ndarray
    radius: float
    state: str = ""

    def distance(self, v: np.ndarray) -> float:
        return float(np.linalg.norm(v - self.mean)) / self.radius

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "radius": self.radius, "state": self.state}

    @classmethod
    def from_dict(cls, d: dict) -> Proto:
        state = d.get("state", "")
        _require(state in ("", COMMITTED, RECENT, TENTATIVE))
        return cls(_color(d["mean"], 6), _number(d["radius"], positive=True), state)

    @classmethod
    def fit(cls, samples: list[np.ndarray], state: str = "", floor: float = 4.0) -> Proto:
        arr = np.array(samples, np.float32)
        mean = arr.mean(axis=0)
        d = np.linalg.norm(arr - mean, axis=1)
        return cls(mean, max(floor, float(np.percentile(d, 95)) if len(d) > 1 else floor), state)


def premium_key(profile: Profile, row: int, col: int) -> str:
    p = profile.premium_at(row, col)
    key = p.name if p else "plain"
    return key + ("*" if (row, col) in set(profile.start_squares) else "")


DARK_L = 45.0  # a tile is never this dark: black, charcoal and dark gray are interface colors


def tile_like(lab: np.ndarray) -> bool:
    """Could this color be a tile's background? Dark colors are the interface (Discord's
    dark theme, another window, the letterbox), whatever is written on them."""
    return float(lab[0]) >= DARK_L


@dataclass
class NoTile:
    """A picture of which the player said that it is no tile, and where it was then."""

    vec: np.ndarray | None  # None: no shape at all
    ink: np.ndarray
    background: np.ndarray
    marked: bool  # a small mark beside the shape, like the value of a tile
    own: bool  # it lies on the plain color of a square
    square: tuple[int, int] | None
    spot: tuple[float, float]  # its center, as shares of the frame's width and height

    @classmethod
    def of(cls, glyph: Glyph | None, ring: np.ndarray, own: bool, square, spot) -> NoTile:
        ring = np.array(ring[:3], np.float32)
        if glyph is None or glyph.ink_fraction < NO_INK:
            return cls(None, ring, ring, False, own, square, spot)
        ink = np.array(glyph.ink, np.float32)
        return cls(glyph.vec, ink, ring, glyph.value_mark, own, square, spot)

    def shows(self, other: NoTile) -> float:
        """How well another picture shows the same thing, 0 if it does not."""
        if (self.vec is None) != (other.vec is None) or (other.marked and not self.marked):
            return 0.0
        if not (self.own and other.own) and _apart(self.background, other.background):
            return 0.0
        if self.vec is None:
            return 1.0
        like = float(self.vec @ other.vec)
        return like if like >= SAME_PICTURE and not _apart(self.ink, other.ink) else 0.0

    def to_dict(self, enc) -> dict:
        return {
            "vec": None if self.vec is None else enc(self.vec),
            "ink": self.ink.tolist(),
            "background": self.background.tolist(),
            "marked": self.marked,
            "own": self.own,
            "square": self.square,
            "spot": self.spot,
        }

    @classmethod
    def from_dict(cls, d: dict, dec) -> NoTile:
        spot = tuple(_number(n) for n in _items(d["spot"], 2))
        _require(all(0 <= n <= 1 for n in spot))
        return cls(
            None if d["vec"] is None else dec(d["vec"]),
            _color(d["ink"]),
            _color(d["background"]),
            _flag(d["marked"]),
            _flag(d["own"]),
            None if d["square"] is None else tuple(_integer(n) for n in _items(d["square"], 2)),
            spot,
        )


def _apart(a: np.ndarray, b: np.ndarray) -> bool:
    return float(np.linalg.norm(a - b)) > SAME_COLOR


@dataclass
class Calibration:
    profile_fingerprint: str
    image_size: tuple[int, int]
    grid: Grid
    rack_band: tuple[int, int, int, int]
    rack_tile: float
    rack_proto: Proto
    empty: dict[str, Proto]
    tiles: list[Proto]
    normal_ink: np.ndarray
    blank_ink: np.ndarray | None
    values_expected: bool
    templates: dict[str, list[np.ndarray]] = field(default_factory=dict)
    rack_templates: dict[str, list[np.ndarray]] = field(default_factory=dict)
    empty_glyphs: dict[str, list[np.ndarray]] = field(default_factory=dict)
    masks: list[tuple[int, int, int, int]] = field(default_factory=list)
    auto: bool = False
    blank_value_ink: np.ndarray | None = None
    value_ink: np.ndarray | None = None  # the point value of a normal played tile
    label_ink: np.ndarray | None = None
    # background colors of played tiles that differ from their square's own color
    tile_backgrounds: list[np.ndarray] = field(default_factory=list)
    no_tiles: list[NoTile] = field(default_factory=list)
    blanks: list[np.ndarray] = field(default_factory=list)  # rack tiles that the player named so
    # what the player said that a square shows, each with the shape that it was said of: the
    # letter (None: no tile lies there) and whether the tile is a blank
    board_fixes: dict[tuple[int, int], list[tuple[np.ndarray, str | None, bool]]] = field(
        default_factory=dict
    )
    # the tiles of the board at the last of these answers: letter, blank, pixels per square and
    # how well the letter matched (None: the player named it). They tell that game from another.
    known_tiles: dict[tuple[int, int], tuple[str, bool, float, float | None]] = field(
        default_factory=dict
    )
    version: int = 1

    def add_tile_background(self, lab: np.ndarray, close: float = 10.0) -> bool:
        lab = np.asarray(lab, np.float32)[:3]
        if not tile_like(lab):
            return False
        if any(float(np.linalg.norm(lab - t)) < close for t in self.tile_backgrounds):
            return False
        self.tile_backgrounds.append(lab)
        return True

    def sanitize(self) -> int:
        """Forget tile colors that no tile has: a window or panel once taken for tiles teaches
        its dark background as one, after which its text reads as letters. Returns how many."""
        keep = [t for t in self.tile_backgrounds if tile_like(t)]
        dropped = len(self.tile_backgrounds) - len(keep)
        self.tile_backgrounds = keep
        return dropped

    def add_empty_glyph(self, key: str, vec: np.ndarray) -> None:
        bucket = self.empty_glyphs.setdefault(key, [])
        if not any(float(t @ vec) > 0.97 for t in bucket):
            bucket.append(vec.astype(np.float32))
            del bucket[:-4]

    def no_tile(
        self, look: NoTile, score: float | None, size: tuple[float, float]
    ) -> NoTile | None:
        """The answer of the player that this picture is no tile. A picture that matches a letter
        well (score) is one all the same, unless the answer was about this square or this place on
        the screen, and fits better. size: of a square, as shares of the frame."""
        for seen in self.no_tiles:
            like = seen.shows(look)
            here = seen.square is not None and seen.square == look.square
            here = here or all(
                abs(a - b) < NEAR * s for a, b, s in zip(seen.spot, look.spot, size, strict=True)
            )
            if like and (score is None or (here and like >= score)):
                return seen
        return None

    def add_no_tile(self, look: NoTile) -> None:
        self.no_tiles.append(look)
        del self.no_tiles[:-MAX_NO_TILES]

    def name_rack_tile(self, vec: np.ndarray, letter: str) -> None:
        """What the player said that a tile of this shape in the rack is."""
        self.blanks = [v for v in self.blanks if float(v @ vec) <= SAME_TILE]
        if letter == BLANK:
            self.blanks.append(vec.astype(np.float32))
            del self.blanks[:-MAX_TEMPLATES]
        else:
            self.add_template(letter, vec, rack=True)

    def add_template(self, letter: str, vec: np.ndarray, rack: bool = False) -> None:
        store = self.rack_templates if rack else self.templates
        bucket = store.setdefault(letter, [])
        if any(float(t @ vec) > 0.985 for t in bucket):
            return
        bucket.append(vec.astype(np.float32))
        if len(bucket) > MAX_TEMPLATES:
            bucket.pop(0)

    def to_json(self) -> str:
        def enc(vec):
            img = np.clip((vec.reshape(GLYPH, GLYPH) + 1) * 127.5, 0, 255).astype(np.uint8)
            ok, buf = cv2.imencode(".png", img)
            return base64.b64encode(buf.tobytes()).decode()

        data = {
            "version": self.version,
            "profile_fingerprint": self.profile_fingerprint,
            "image_size": list(self.image_size),
            "grid": self.grid.to_dict(),
            "rack_band": list(self.rack_band),
            "rack_tile": self.rack_tile,
            "rack_proto": self.rack_proto.to_dict(),
            "empty": {k: p.to_dict() for k, p in self.empty.items()},
            "tiles": [p.to_dict() for p in self.tiles],
            "normal_ink": self.normal_ink.tolist(),
            "blank_ink": None if self.blank_ink is None else self.blank_ink.tolist(),
            "values_expected": self.values_expected,
            "templates": {k: [enc(v) for v in vs] for k, vs in self.templates.items()},
            "rack_templates": {k: [enc(v) for v in vs] for k, vs in self.rack_templates.items()},
            "empty_glyphs": {k: [enc(v) for v in vs] for k, vs in self.empty_glyphs.items()},
            "masks": [list(m) for m in self.masks],
            "auto": self.auto,
            "label_ink": None if self.label_ink is None else self.label_ink.tolist(),
            "tile_backgrounds": [t.tolist() for t in self.tile_backgrounds],
            "no_tiles": [n.to_dict(enc) for n in self.no_tiles],
            "blanks": [enc(v) for v in self.blanks],
            "blank_value_ink": (
                None if self.blank_value_ink is None else self.blank_value_ink.tolist()
            ),
            "value_ink": None if self.value_ink is None else self.value_ink.tolist(),
            "board_fixes": [
                [int(r), int(c), enc(vec), letter, bool(blank)]
                for (r, c), fixes in self.board_fixes.items()
                for vec, letter, blank in fixes
            ],
            "known_tiles": [
                [int(r), int(c), letter, bool(blank), float(size), score]
                for (r, c), (letter, blank, size, score) in self.known_tiles.items()
            ],
        }
        return json.dumps(data)

    @classmethod
    def from_json(cls, text: str) -> Calibration:
        """Parse a saved calibration; anything damaged or of the wrong shape is a ValueError."""
        try:
            return cls._from_dict(json.loads(text))
        except (KeyError, TypeError, AttributeError, IndexError, OverflowError, cv2.error) as exc:
            raise ValueError(f"calibration data is damaged ({type(exc).__name__}: {exc})") from exc

    @classmethod
    def _from_dict(cls, d: dict) -> Calibration:

        def dec(s):
            _require(isinstance(s, str))
            buf = np.frombuffer(base64.b64decode(s, validate=True), np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            _require(img is not None and img.shape == (GLYPH, GLYPH))
            img = img.astype(np.float32) / 127.5 - 1
            v = img.ravel() - img.mean()
            return (v / max(np.linalg.norm(v), 1e-6)).astype(np.float32)

        def templates(records, letters=True):
            result = {}
            for key, pictures in records.items():
                _require(bool(key))
                result[_letter(key) if letters else key] = [dec(s) for s in _items(pictures)]
            return result

        def ink(key):
            return None if d.get(key) is None else _color(d[key])

        def rectangle(record, band=False):
            x, y, a, b = (_integer(n, -(2**31)) for n in _items(record, 4))
            _require((a > x and b > y) if band else (a > 0 and b > 0))
            return x, y, a, b

        _require(
            isinstance(d["profile_fingerprint"], str) and bool(d["profile_fingerprint"].strip())
        )
        grid = Grid.from_dict(d["grid"])
        _number(grid.x0)
        _number(grid.y0)
        _number(grid.pitch_x, positive=True)
        _number(grid.pitch_y, positive=True)
        _integer(grid.rows, 1)
        _integer(grid.cols, 1)
        board_fixes: dict = {}
        for record in _items(d.get("board_fixes", [])):
            r, c, vec, letter, blank = _items(record, 5)
            _require(letter is not None or not blank)
            fix = dec(vec), None if letter is None else _letter(letter), _flag(blank)
            board_fixes.setdefault((_integer(r), _integer(c)), []).append(fix)
        known = {}
        for record in _items(d.get("known_tiles", [])):
            r, c, letter, blank, size, score = _items(record, 6)
            if score is not None:
                score = _number(score)
                _require(-1.00001 <= score <= 1.00001)
            square = _integer(r), _integer(c)
            _require(square not in known)
            known[square] = _letter(letter), _flag(blank), _number(size, positive=True), score
        backgrounds = [_color(t) for t in _items(d.get("tile_backgrounds", []))]
        _require(bool(d["tiles"]) and all(d["empty"].keys()))
        return cls(
            profile_fingerprint=d["profile_fingerprint"],
            image_size=tuple(_integer(n, 1) for n in _items(d["image_size"], 2)),
            grid=grid,
            rack_band=rectangle(d["rack_band"], band=True),
            rack_tile=_number(d["rack_tile"], positive=True),
            rack_proto=Proto.from_dict(d["rack_proto"]),
            empty={k: Proto.from_dict(p) for k, p in d["empty"].items()},
            tiles=[Proto.from_dict(p) for p in _items(d["tiles"])],
            normal_ink=_color(d["normal_ink"]),
            blank_ink=None if d["blank_ink"] is None else _color(d["blank_ink"]),
            values_expected=_flag(d["values_expected"]),
            templates=templates(d["templates"]),
            rack_templates=templates(d.get("rack_templates", {})),
            empty_glyphs=templates(d.get("empty_glyphs", {}), letters=False),
            masks=[rectangle(m) for m in _items(d.get("masks", []))],
            auto=_flag(d.get("auto", False)),
            tile_backgrounds=[t for t in backgrounds if tile_like(t)],
            no_tiles=[NoTile.from_dict(n, dec) for n in _items(d.get("no_tiles", []))],
            blanks=[dec(s) for s in _items(d.get("blanks", []))],
            label_ink=ink("label_ink"),
            blank_value_ink=ink("blank_value_ink"),
            value_ink=ink("value_ink"),
            board_fixes=board_fixes,
            known_tiles=known,
            version=_integer(d.get("version", 1), 1),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.to_json())
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> Calibration:
        return cls.from_json(Path(path).read_text())


@dataclass(frozen=True)
class CellFix:
    """A user correction: letter None means empty; played False means not yet submitted."""

    letter: str | None
    blank: bool = False
    played: bool = True


def as_fix(value) -> CellFix:
    if isinstance(value, CellFix):
        return value
    if value is None:
        return CellFix(None)
    letter, blank = value
    return CellFix(letter, blank)


@dataclass
class CellRead:
    letter: str | None = None
    blank: bool = False
    state: str | None = None
    uncertain: bool = False
    reason: str = ""
    letter_score: float = 0.0
    candidates: tuple[str, ...] = ()
    value: int | None = None  # the number printed on a played tile
    star: bool = False  # the purple star that marks an unplayed start square
    foreign: bool = False  # something that is not the game lies over this square
    blank_unsure: bool = False  # uncertain because it may be a blank, not only for its letter
    only_blank: bool = False  # uncertain only because it may be a blank: its letter is certain
    odd_value: bool = False  # and its number has a color that no normal tile's number has
    own_value: bool = False  # the number was read, and it is the letter's own value
    covered: bool = False  # not read, because something lies over a part of the tile here
    under: bool = False  # not read, because something lies over a part of the square
    own_look: bool = False  # and that looks like a tile in the rack
    no_tile: bool = False  # the player said that what lies here is no tile
    answers: tuple[str, ...] = ()  # what to offer the player, the likeliest first

    def is_other(self, letter: str) -> bool:
        """The square clearly shows another letter, also if that tile may be a blank."""
        clear = self.only_blank or not self.uncertain
        return clear and self.letter is not None and self.letter != letter

    @property
    def only_color(self) -> bool:
        """The letter is certain, but no played tile had this color."""
        return self.reason == OTHER_COLOR

    @property
    def unclear_letter(self) -> bool:
        return self.uncertain and not (self.only_blank or self.only_color)


@dataclass
class RackRead:
    letter: str | None
    blank: bool
    uncertain: bool = False
    reason: str = ""
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)
    letter_score: float = 0.0
    candidates: tuple[str, ...] = ()
    answers: tuple[str, ...] = ()


@dataclass
class Reading:
    cells: list[list[CellRead]]
    rack: list[RackRead]
    grid: Grid
    visible: bool
    elapsed: float
    warnings: list[str] = field(default_factory=list)
    base_values: dict = field(default_factory=dict, repr=False, compare=False)
    # what the look showed on squares where the position has something else
    read_as: dict = field(default_factory=dict, repr=False, compare=False)
    bounds: tuple[int, int, int, int] | None = None  # first/last row and column of the board
    start_open: bool = False  # every visible start square is empty: no word has been played
    star_seen: bool = False
    rack_covered: int = 0  # rack tiles that are not read, because something lies over a part
    features: np.ndarray | None = field(default=None, repr=False)
    crops: list | None = field(default=None, repr=False)

    @property
    def uncertain_cells(self) -> list[tuple[int, int]]:
        return [
            (r, c)
            for r, row in enumerate(self.cells)
            for c, cell in enumerate(row)
            if cell.uncertain
        ]

    @property
    def covered_cells(self) -> list[tuple[int, int]]:
        return [
            (r, c) for r, row in enumerate(self.cells) for c, cell in enumerate(row) if cell.covered
        ]

    @property
    def rack_uncertain(self) -> bool:
        return any(t.uncertain for t in self.rack)

    @property
    def confident(self) -> bool:
        return (
            self.visible
            and not self.uncertain_cells
            and not self.rack_uncertain
            and not (self.warnings)
        )

    def stamp(self, cell: CellRead) -> int | None:
        """The printed number that counts for this tile, if it is not the letter's own value."""
        if not cell.value or not cell.letter or cell.blank:
            return None
        return cell.value if cell.value != self.base_values.get(cell.letter) else None

    def renumbered(self, cell: CellRead, stamp: int) -> bool:
        """The tile shows another number than this one."""
        number = self.base_values.get(cell.letter) if cell.own_value else self.stamp(cell)
        return number not in (None, stamp)

    def placed(self, states=(COMMITTED, RECENT)) -> Board:
        rows = len(self.cells)
        cols = len(self.cells[0]) if rows else 0
        cells = [
            [
                WALL_CELL
                if c.state == UNSEEN
                else ((c.letter, c.blank) if c.letter and c.state in states else None)
                for c in row
            ]
            for row in self.cells
        ]
        stamps = {
            (r, c): value
            for r, row in enumerate(self.cells)
            for c, cell in enumerate(row)
            if cell.state in states and (value := self.stamp(cell))
        }
        bounds = self.bounds
        if bounds is not None:
            cells = [
                [
                    None
                    if not (bounds[0] <= r <= bounds[2] and bounds[1] <= c <= bounds[3])
                    else cell
                    for c, cell in enumerate(row)
                ]
                for r, row in enumerate(cells)
            ]
        return Board(cols, rows, cells, stamps, bounds)

    def tentative_squares(self) -> list[tuple[int, int]]:
        return [
            (r, c)
            for r, row in enumerate(self.cells)
            for c, cell in enumerate(row)
            if cell.letter and cell.state in (TENTATIVE, UNKNOWN)
        ]

    def rack_counter(self, clear: bool = False) -> Counter:
        """The rack's tiles, or only those that read without a doubt."""
        out: Counter = Counter()
        for t in self.rack:
            if clear and t.uncertain:
                continue
            if t.blank:
                out[BLANK] += 1
            elif t.letter:
                out[t.letter] += 1
        return out

    def rack_order(self) -> tuple:
        """Rack slots for teaching, ignoring an unclear letter's best guess."""
        return tuple(("?" if t.uncertain else t.letter or "", t.blank) for t in self.rack)

    def signature(self) -> tuple:
        """Two readings with the same signature give the same plays and the same questions."""
        # an unclear square's best guess can change from frame to frame; that is not a change
        cells = tuple(
            tuple(
                ("?", False, c.state)
                if c.uncertain
                else (c.letter, c.blank, c.state, self.stamp(c))
                if c.letter
                else (c.state == UNSEEN) + c.covered
                for c in row
            )
            for row in self.cells
        )
        rack = tuple(sorted(self.rack_order()))
        # a shuffle changes nothing, unless it moves a tile that the panel asks about
        unclear = tuple(i for i, t in enumerate(self.rack) if t.uncertain)
        return (cells, rack, unclear, self.bounds)

    def guesses(self) -> tuple:
        """What the unclear tiles look like, how many tiles of the rack are covered, and the
        warnings, which can come from a guess."""
        unclear = [c for row in self.cells for c in row if c.uncertain]
        unclear += [t for t in self.rack if t.uncertain]
        looks = [
            (t.letter, t.blank, t.candidates, getattr(t, "blank_unsure", False)) for t in unclear
        ]
        return (*looks, self.rack_covered, *self.warnings)


_PRIORS: tuple[list[str], np.ndarray] | None = None


def font_priors() -> tuple[list[str], np.ndarray]:
    """Letter shapes in stock bold fonts, (letters, fonts x letters x glyph) from priors.npz."""
    global _PRIORS
    if _PRIORS is None:
        path = Path(__file__).with_name("priors.npz")
        try:
            data = np.load(path)
            _PRIORS = ([str(x) for x in data["letters"]], data["vecs"].astype(np.float32))
        except (OSError, ValueError, KeyError):
            _PRIORS = ([], np.zeros((0, 0, GLYPH * GLYPH), np.float32))
    return _PRIORS


def font_prior_scores(vec: np.ndarray) -> dict[str, float]:
    """Best cosine score of a glyph vector against each letter over the stock fonts."""
    letters, vecs = font_priors()
    if not letters:
        return {}
    best = (vecs @ vec).max(axis=0)
    return {ch: float(s) for ch, s in zip(letters, best, strict=True)}


def tells_round(stock: dict[str, float], letter: str, known=()) -> bool:
    """The stock-font shapes do not take this round letter for another one."""
    return letter not in ROUND or all(
        stock.get(letter, 0.0) - stock.get(k, 0.0)
        >= (ROUND_KNOWN if letter in known and k in known else ROUND_LEAD)
        for k in ROUND
        if k != letter
    )


def stock_letter(vec: np.ndarray, alphabet) -> tuple[str, bool]:
    """The letter that the stock-font shapes name, and whether they name it clearly."""
    stock = {k: v for k, v in font_prior_scores(vec).items() if k in alphabet}
    top, second = sorted(stock, key=stock.get, reverse=True)[:2]
    clear = stock[top] >= PRIOR_MIN and stock[top] - stock[second] >= PRIOR_MARGIN
    return top, clear and tells_round(stock, top)


def letter_like(vec: np.ndarray, score: float) -> bool:
    """Some letter looks like this at all, a known one or one of a stock font."""
    return max(score, *font_prior_scores(vec).values(), 0.0) >= LETTER_LIKE


def spot_of(img: np.ndarray, x: float, y: float) -> tuple[float, float]:
    return x / img.shape[1], y / img.shape[0]


def left_out(seen: NoTile, look: NoTile) -> CellRead:
    """What the player called no tile leaves an empty square. Nobody knows what lies under the
    same picture on another square, unless it is on the plain color of that square."""
    if look.own or seen.square == look.square:
        return CellRead(no_tile=True)
    return CellRead(state=UNSEEN)


def is_clear(cell: CellRead) -> bool:
    """A letter with its value, both without a doubt."""
    return bool(cell.letter) and not cell.uncertain and not cell.blank


def open_starts(cells: list[list[CellRead]], crops, starts, whole_rack: bool, signs: dict) -> dict:
    """A game can draw any sign on a start square. A first word also has a tile beside it, so with
    none there, and with no tile missing from the rack, a start square shows only that sign. When
    the loop confirms such a look, its picture is known, also while the player lays the first tiles.
    For a moment the first tile of a word can be alone too. Returns the pictures of this look."""
    alone = {}
    for r, c in starts:
        if cells[r][c].star or is_clear(cells[r][c]):
            continue
        look = crops[r * len(cells[r]) + c]
        look = to_lab(cv2.resize(look, (SIGN, SIGN), interpolation=cv2.INTER_AREA))
        beside = [
            *(row[c] for row in cells[max(0, r - 1) : r + 2]),
            *cells[r][max(0, c - 1) : c + 2],
        ]
        beside = [x for x in beside if x is not cells[r][c]]
        if whole_rack and all(x == CellRead() for x in beside):
            alone[r, c] = look
            cells[r][c] = CellRead()
            continue
        if (r, c) not in signs:
            continue
        middle = look[SIGN_EDGE:-SIGN_EDGE, SIGN_EDGE:-SIGN_EDGE]
        off = cv2.matchTemplate(signs[r, c], middle, cv2.TM_SQDIFF).min() / middle[..., 0].size
        if off < SAME_SIGN**2:
            cells[r][c] = CellRead()
        elif cells[r][c] == CellRead():  # neither the sign nor a tile
            cells[r][c] = CellRead(state=UNSEEN, under=True)
    return alone


def least_across(cell: CellRead) -> float:
    return A_LITTLE if cell.uncertain and not cell.only_blank else ACROSS


class Recognizer:
    use_priors = False

    def __init__(self, calibration: Calibration, profile: Profile):
        self.cal = calibration
        self.profile = profile
        self._keys = [
            [premium_key(profile, r, c) for c in range(profile.width)]
            for r in range(profile.height)
        ]
        self._starts = {tuple(square) for square in profile.start_squares}
        self._signs: dict[tuple[int, int], np.ndarray] = {}
        self._seen_signs: dict[tuple[int, int], np.ndarray] = {}  # in the last look
        self._rebuild_templates()

    def _rebuild_templates(self) -> None:
        self._sets = {}
        for name, store in (("board", self.cal.templates), ("rack", self.cal.rack_templates)):
            letters, vecs = [], []
            for letter, bucket in sorted(store.items()):
                for v in bucket:
                    letters.append(letter)
                    vecs.append(v)
            matrix = np.array(vecs, np.float32) if vecs else np.zeros((0, GLYPH * GLYPH))
            self._sets[name] = (np.array(letters), matrix)
        known = set(self.cal.templates) | set(self.cal.rack_templates)
        self.missing_letters = sorted(self.profile.alphabet - known)
        self._strict = {
            "board": bool(self.profile.alphabet - set(self.cal.templates)),
            "rack": bool(self.profile.alphabet - set(self.cal.rack_templates)),
        }

    def learn(self, letter: str, glyph: Glyph, rack: bool = False) -> None:
        self.cal.add_template(letter, glyph.vec, rack=rack)
        self._rebuild_templates()

    def _scores(self, name: str, vec: np.ndarray) -> dict[str, float]:
        letters, matrix = self._sets[name]
        best: dict[str, float] = {}
        if len(letters):
            for letter, s in zip(letters, matrix @ vec, strict=True):
                if s > best.get(letter, -2.0):
                    best[str(letter)] = float(s)
        return best

    def closest(self, vec: np.ndarray) -> float:
        """How well the best letter of this game matches, from the board or from the rack."""
        return max(
            (s for name in HOME.values() for s in self._scores(name, vec).values()), default=0.0
        )

    def likeness(self, vec: np.ndarray, home: str) -> dict[str, float]:
        """How well each letter explains an unclear shape: the stock fonts know every letter. A
        letter that this game has shown before would match its own shape almost exactly, so a
        lower match speaks against it."""
        stock = font_prior_scores(vec)
        here = self._scores(home, vec)
        there = self._scores("rack" if home == "board" else "board", vec)
        out = {}
        for ch in self.profile.alphabet:
            own = max(here.get(ch, -1.0), there.get(ch, -1.0))
            weight = 1.0 if ch in here else CROSS_WEIGHT if ch in there else 0.0
            if ch in stock or weight:
                out[ch] = stock.get(ch, own) - weight * (1.0 - own)
        return out

    def likeness_at(self, img, reading: Reading, kind: str, where) -> dict[str, float]:
        if kind == "rack":
            blobs = self.rack_blobs(img, reading.grid)
            glyph = extract_glyph(blobs[where].crop, blobs[where].ring)
        else:
            glyph = extract_glyph(
                reading.crops[where[0] * reading.grid.cols + where[1]], reading.features[where]
            )
        return {} if glyph is None else self.likeness(glyph.vec, HOME[kind])

    def match(self, glyph: Glyph, home: str = "board"):
        """Best letter for a glyph, preferring templates captured from the same place.

        Returns (letter, score, runner_up, candidates, same_source).
        """
        other = "rack" if home == "board" else "board"
        same = self._scores(home, glyph.vec)
        cross = self._scores(other, glyph.vec)
        merged = {k: (v, True) for k, v in same.items()}
        for k, v in cross.items():
            if k not in merged:
                merged[k] = (v, False)
        if not merged:
            return None, 0.0, 0.0, (), False
        ranked = sorted(merged.items(), key=lambda kv: -kv[1][0])
        letter, (s1, same_source) = ranked[0]
        s2 = ranked[1][1][0] if len(ranked) > 1 else -1.0
        if (
            self.use_priors
            and 0.85 <= s1 < LETTER_MIN_STRICT
            and self._prior_agrees(glyph.vec, letter)
        ):
            s1 = LETTER_MIN_STRICT  # a learned shape and a stock-font shape name the same letter
        named = self._prior_letter(glyph.vec, s1)
        if named is not None:
            # the letter has never been seen in this game's font; a stock-font shape named it
            # clearly. Report it as a confident same-source match so the usual rules apply.
            others = [k for k, _ in ranked if k != named][:2]
            return named, PRIOR_SCORE, 0.5, (named, *others), True
        return letter, s1, s2, self._candidates(glyph.vec, ranked), same_source

    def _candidates(self, vec: np.ndarray, ranked) -> tuple[str, ...]:
        """Best letters first: learned matches, then stock-font matches for unseen letters."""
        out = [k for k, _ in ranked[:3]]
        if self.use_priors:
            scores = self.prior_scores(vec)
            alpha = self.profile.alphabet
            for ch, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:3]:
                if ch in alpha and ch not in out:
                    out.append(ch)
        return tuple(out)

    def _prior_agrees(self, vec: np.ndarray, letter: str) -> bool:
        scores = {k: v for k, v in self.prior_scores(vec).items() if k in self.profile.alphabet}
        if len(scores) < 2:
            return False
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        return (
            ranked[0][0] == letter and ranked[0][1] >= 0.8 and ranked[0][1] - ranked[1][1] >= 0.04
        )

    def prior_scores(self, vec: np.ndarray) -> dict[str, float]:
        return font_prior_scores(vec)

    def _prior_letter(self, vec: np.ndarray, real_best: float) -> str | None:
        """The letter a stock-font shape names, only if it is one with no learned template."""
        if not self.use_priors or real_best >= PRIOR_SKIP or not self.missing_letters:
            return None
        scores = self.prior_scores(vec)
        allowed = {ch: s for ch, s in scores.items() if ch in self.profile.alphabet}
        if len(allowed) < 2:
            return None
        ranked = sorted(allowed.items(), key=lambda kv: -kv[1])
        (top, s1), (_, s2) = ranked[0], ranked[1]
        if top in self.missing_letters and s1 >= PRIOR_MIN and s1 - s2 >= PRIOR_MARGIN:
            return top
        return None

    def accept(self, home: str, letter, s1: float, s2: float, same_source: bool) -> bool:
        if letter is None:
            return False
        if same_source:
            return letter_ok(letter, s1, s2, self._strict[home])
        return s1 >= CROSS_MIN and s1 - s2 >= CROSS_MARGIN

    def surely(self, vec: np.ndarray, home: str, letter, s1: float, s2: float, same: bool) -> bool:
        """accept() for a reader that meets letters it never saw, and tiles in many sizes. A G can
        then be nearer to a known O than to any known G."""
        if not self.accept(home, letter, s1, s2, same):
            return False
        if letter not in ROUND or s1 >= SAME_SHAPE:
            return True
        known = self.profile.alphabet - set(self.missing_letters)
        return s1 - s2 >= LETTER_MARGIN and tells_round(self.prior_scores(vec), letter, known)

    def grid_for(self, img: np.ndarray) -> Grid:
        h, w = img.shape[:2]
        cw, ch = self.cal.image_size
        if (w, h) == (cw, ch):
            return self.cal.grid
        guess = self.cal.grid.scaled(w / cw, h / ch)
        try:
            return detect_grid(img, guess.rows, guess.cols, hint=guess.rect)
        except Exception:
            return guess

    def _empty_like(self, key: str, glyph: Glyph | None) -> bool:
        if glyph is None or glyph.ink_fraction < NO_INK:
            return True
        return any(float(t @ glyph.vec) > EMPTY_MATCH for t in self.cal.empty_glyphs.get(key, ()))

    def _from_rack(self, v: np.ndarray, played: Proto) -> bool:
        """The tile has the color of the rack's tiles rather than that of a played one. Where the
        two differ, it is on the board but not submitted yet."""
        rack = float(np.linalg.norm(v[:3] - self.cal.rack_proto.mean[:3]))
        return rack + RACK_LEAD < float(np.linalg.norm(v[:3] - played.mean[:3]))

    def _blank_decision(self, glyph: Glyph, background: np.ndarray) -> tuple[bool, bool, str]:
        """Return (is_blank, uncertain, reason)."""
        dn = float(np.linalg.norm(glyph.ink - self.cal.normal_ink))
        db = (
            None
            if self.cal.blank_ink is None
            else float(np.linalg.norm(glyph.ink - self.cal.blank_ink))
        )
        ink_says_blank = (db is not None and db + 4 < dn) or (db is None and dn > INK_SPLIT * 1.5)
        ink_says_normal = dn < INK_SPLIT and (db is None or dn + 4 < db)
        if self.cal.values_expected:
            if self.cal.value_ink is not None and glyph.value_ink is not None:
                # some games give a blank a mark too, in a color that no normal value has
                inks = (self.cal.value_ink, glyph.ink)
                off = min(off_line(glyph.value_ink, ink, background) for ink in inks)
                if off >= BLANK_COLOR and one_digit(glyph.value_mask) and not glyph.value_covered:
                    return True, False, ""
                if off > BLANK_OFF_LINE:
                    return True, True, "possible blank"
            if glyph.value_mark and not ink_says_blank:
                return False, False, ""
            if not glyph.value_mark and ink_says_blank:
                return True, False, ""
            return (not glyph.value_mark), True, "blank or not is unclear"
        if ink_says_normal:
            return False, False, ""
        if ink_says_blank and db is not None:
            return True, False, ""
        return True, True, "possible blank"

    def read(self, img: np.ndarray) -> Reading:
        t0 = time.perf_counter()
        grid = self.grid_for(img)
        feats, crops = board_features(img, grid)
        rows, cols = grid.rows, grid.cols
        rescaled = abs(grid.pitch_x / self.cal.grid.pitch_x - 1) > SCALE_TOLERANCE
        cells: list[list[CellRead]] = []
        matched = 0
        for r in range(rows):
            row = []
            for c in range(cols):
                v = feats[r, c]
                ep = self.cal.empty.get(self._keys[r][c])
                d_empty = ep.distance(v) if ep else np.inf
                tile_d = [(p.distance(v), p) for p in self.cal.tiles]
                d_tile, tp = min(tile_d, key=lambda x: x[0]) if tile_d else (np.inf, None)
                if d_empty < MATCH or d_tile < MATCH:
                    matched += 1
                cell = CellRead()
                glyph = extract_glyph(crops[r * cols + c], v)
                empty_like = self._empty_like(self._keys[r][c], glyph)
                if empty_like and d_empty < MATCH:
                    row.append(cell)
                    continue
                if empty_like:
                    if d_tile < MATCH:
                        cell.state = tp.state
                        cell.uncertain, cell.reason = True, "tile without a readable letter"
                    elif ep is None and d_tile > 2 * MATCH:
                        pass
                    else:
                        cell.uncertain, cell.reason = True, "unrecognized square"
                    row.append(cell)
                    continue
                played = d_tile < MATCH and not self._from_rack(v, tp)
                cell.state = tp.state if played else UNKNOWN
                if cell.state == UNKNOWN:
                    cell.uncertain, cell.reason = True, OTHER_COLOR
                letter, s1, s2, cands, same = self.match(glyph, "board")
                cell.letter, cell.letter_score, cell.candidates = letter, s1, cands
                # the edge of a tile in the player's hand looks like an I at the side of a square
                if glyph.touches_edge or not self.accept("board", letter, s1, s2, same):
                    # a part of something over the board, or the square's own label at another size
                    empty = d_empty < MATCH and not (glyph.value_mark and d_tile < d_empty)
                    if empty and not rescaled and not letter_like(glyph.vec, s1):
                        row.append(CellRead(state=UNSEEN, under=True))
                        continue
                    cell.uncertain, cell.reason = True, "letter is unclear"
                blank, unsure, why = self._blank_decision(glyph, v[:3])
                cell.blank = blank
                if unsure:
                    cell.only_blank = not cell.uncertain
                    cell.uncertain = cell.blank_unsure = True
                    cell.reason = cell.reason or why
                row.append(cell)
            cells.append(row)
        self._uncover(cells, img, grid, feats)
        if self.cal.no_tiles:
            self._leave_out(cells, img, grid, feats, crops)

        rack = self._read_rack(img, grid)
        visible = matched >= 0.6 * rows * cols
        whole = visible and len(rack) == self.profile.rack_size
        self._seen_signs = open_starts(cells, crops, self._starts, whole, self._signs)
        warnings = []
        if visible:
            warnings = self._sanity(cells, rack)
            if rescaled:
                warnings.append(SCALE_CHANGED)
        reading = Reading(cells, rack, grid, visible, time.perf_counter() - t0, warnings)
        reading.features = feats
        reading.crops = crops
        return reading

    @staticmethod
    def _uncover(cells: list[list[CellRead]], img, grid: Grid, feats: np.ndarray) -> None:
        """A square is not read if a sign or an icon of the game lies over a part of it."""
        found = [
            (r, c) for r, row in enumerate(cells) for c, x in enumerate(row) if x != CellRead()
        ]
        over = {
            (r, c): lies_across(img, grid.cell_rect(r, c), least_across(cells[r][c]))
            for r, c in found
        }
        for r, c in found:
            if over[r, c] is not None and cells[r][c].letter:
                over[r, c] = None if is_whole(img, grid.cell_rect(r, c)) else over[r, c]
        clear = [over[r, c] for r, c in found if not cells[r][c].uncertain]
        joined = 2 * sum(o is not None for o in clear) > len(clear)  # no line between two tiles
        for r, c in found:
            cell = cells[r][c]
            if over[r, c] is None or (joined and not cell.uncertain):
                continue
            color, hides = over[r, c]
            if is_clear(cell) and not hides:
                continue
            on_it = same_surface(color, feats[r, c])
            if on_it or hides or (cell.uncertain and not cell.only_blank):
                tile = bool(cell.letter) and not on_it
                cells[r][c] = CellRead(state=UNSEEN, covered=tile, under=True)

    def _look(self, r: int, c: int, img, grid: Grid, feats, crops) -> NoTile:
        v, ep = feats[r, c], self.cal.empty.get(self._keys[r][c])
        glyph = extract_glyph(crops[r * grid.cols + c], v)
        own = ep is not None and ep.distance(v) < MATCH
        return NoTile.of(glyph, v, own, (r, c), spot_of(img, *grid.cell_center(r, c)))

    def _leave_out(self, cells: list[list[CellRead]], img, grid: Grid, feats, crops) -> None:
        size = spot_of(img, grid.pitch_x, grid.pitch_y)
        for r, row in enumerate(cells):
            for c, cell in enumerate(row):
                if not (cell.letter or cell.uncertain):
                    continue
                look = self._look(r, c, img, grid, feats, crops)
                seen = self.cal.no_tile(look, None if cell.uncertain else cell.letter_score, size)
                if seen is not None:
                    row[c] = left_out(seen, look)

    @staticmethod
    def rack_look(b: Blob, img) -> NoTile:
        x, y, w, h = b.rect
        glyph = extract_glyph(b.crop, b.ring)
        return NoTile.of(glyph, b.ring, False, None, spot_of(img, x + w / 2, y + h / 2))

    def no_rack_tile(self, b: Blob, img) -> bool:
        """The player said that this is no tile of the rack."""
        if not self.cal.no_tiles:
            return False
        look, score = self.rack_look(b, img), 1.0  # a tile without a letter is a blank
        if look.vec is not None:
            letter, s1, s2, _, same = self.match(look, "rack")
            sure = self.accept("rack", letter, s1, s2, same)
            if sure and self.use_priors:
                sure = self.surely(look.vec, "rack", letter, s1, s2, same)
            score = s1 if sure else None
        return self.cal.no_tile(look, score, spot_of(img, *b.rect[2:])) is not None

    def board_confirmed(self, reading: Reading, guessed=()) -> None:
        self._signs |= self._seen_signs

    def forget_no_tiles(self) -> None:
        self.cal.no_tiles.clear()
        self._signs.clear()

    def learn_from_corrections(
        self,
        img: np.ndarray,
        reading: Reading,
        board_fixes: dict[tuple[int, int], CellFix | tuple[str, bool] | None],
        rack_fixes: dict[int, str] | None = None,
    ) -> None:
        """Teach the recognizer from user corrections on one frame.

        board_fixes maps (row, col) to a CellFix, a (letter, blank) pair for a played tile, or
        None for no tile; rack_fixes maps a rack slot index to its letter, '?' or "" for no tile.
        """
        feats = reading.features
        crops = reading.crops
        cols = len(reading.cells[0])
        for (r, c), raw in board_fixes.items():
            fix = as_fix(raw)
            v = feats[r, c]
            if fix.letter is None:
                if reading.cells[r][c] != CellRead():
                    self.cal.add_no_tile(self._look(r, c, img, reading.grid, feats, crops))
                continue
            glyph = extract_glyph(crops[r * cols + c], v)
            state = RECENT if fix.played else TENTATIVE
            near = [
                p for p in self.cal.tiles if p.distance(v) < MATCH and not self._from_rack(v, p)
            ]
            if not near:
                self.cal.tiles.append(Proto(v.copy(), 8.0, state))
            elif not fix.played:
                for p in near:
                    p.state = TENTATIVE
            if glyph is not None:
                self.cal.add_template(fix.letter, glyph.vec)
                if fix.blank and self.cal.blank_ink is None:
                    self.cal.blank_ink = glyph.ink.copy()
        if rack_fixes:
            blobs = self.rack_blobs(img, reading.grid)
            for i, letter in rack_fixes.items():
                if i >= len(blobs):
                    continue
                if not letter:
                    self.cal.add_no_tile(self.rack_look(blobs[i], img))
                    continue
                glyph = extract_glyph(blobs[i].crop, blobs[i].ring)
                if glyph is not None:
                    self.cal.name_rack_tile(glyph.vec, letter)
        self._rebuild_templates()

    def _rack_band(self, img, grid: Grid):
        h, w = img.shape[:2]
        cw, ch = self.cal.image_size
        fx, fy = w / cw, h / ch
        x0, y0, x1, y1 = self.cal.rack_band
        return (round(x0 * fx), round(y0 * fy), round(x1 * fx), round(y1 * fy)), (fx + fy) / 2

    def rack_blobs(self, img, grid):
        band, f = self._rack_band(img, grid)
        size = self.cal.rack_tile * f
        found = find_tile_blobs(
            img,
            band,
            self.cal.rack_proto.mean,
            self.cal.rack_proto.radius * MATCH,
            (size * 0.7, size * 1.35),
            native=grid.pitch_x,
        )
        return [b for b in found if b.fill >= SOLID and not self.no_rack_tile(b, img)]

    def _read_rack(self, img, grid) -> list[RackRead]:
        blobs = self.rack_blobs(img, grid)
        out = []
        for b in blobs:
            glyph = extract_glyph(b.crop, b.ring)
            if glyph is None or glyph.ink_fraction < 0.01:
                out.append(RackRead(None, True, rect=b.rect))
                continue
            letter, s1, s2, _, same = self.match(glyph, "rack")
            unsure = not self.accept("rack", letter, s1, s2, same)
            if unsure and any(float(v @ glyph.vec) >= SAME_PICTURE for v in self.cal.blanks):
                out.append(RackRead(None, True, rect=b.rect))
                continue
            out.append(
                RackRead(letter, False, unsure, "letter is unclear" if unsure else "", b.rect, s1)
            )
        if len(out) > self.profile.rack_size:
            for t in out:
                t.uncertain, t.reason = True, "more rack tiles than the rack holds"
        return out

    def _sanity(self, cells, rack) -> list[str]:
        tiles = [tile for row in (*cells, rack) for tile in row if not tile.uncertain]
        counts = Counter(BLANK if t.blank else t.letter for t in tiles if t.blank or t.letter)
        out = []
        for letter, n in counts.items():
            limit = (
                self.profile.blanks if letter == BLANK else self.profile.distribution.get(letter, 0)
            )
            if n > limit:
                out.append(f"more '{letter}' tiles than the set contains ({n} > {limit})")
        return out


def _parse_truth_board(rows: list[str], profile: Profile) -> list[list[tuple[str, bool] | None]]:
    if len(rows) != profile.height or any(len(r) != profile.width for r in rows):
        raise CalibrationError(
            f"typed board must be {profile.height} rows of {profile.width} characters"
        )
    out = []
    for line in rows:
        out.append([None if ch in ".-_ " else (ch.upper(), ch.islower()) for ch in line])
    return out


def _cluster(samples: list[np.ndarray], threshold: float = 14.0) -> list[list[np.ndarray]]:
    clusters: list[list[np.ndarray]] = []
    for s in samples:
        for cl in clusters:
            if np.linalg.norm(np.mean(cl, axis=0) - s) < threshold:
                cl.append(s)
                break
        else:
            clusters.append([s])
    clusters.sort(key=len, reverse=True)
    return clusters


def calibrate(
    samples: list[tuple[np.ndarray, list[str], str]],
    profile: Profile,
    board_hint: tuple[float, float, float, float] | None = None,
    grid: Grid | None = None,
) -> Calibration:
    """Learn colors and glyph templates from screens whose board and rack the user typed.

    Each sample is (image, board rows, rack letters left to right). Board rows use '.' for empty
    squares, uppercase for tiles and lowercase for blanks; '?' in the rack marks a blank.
    """
    if not samples:
        raise CalibrationError("at least one sample is needed")
    first = samples[0][0]
    size = (first.shape[1], first.shape[0])
    if grid is None:
        grid = detect_grid(first, profile.height, profile.width, hint=board_hint)
    empty_samples: dict[str, list[np.ndarray]] = {}
    tile_samples: list[np.ndarray] = []
    normal_ink, blank_ink, value_flags, marks = [], [], [], []
    templates: list[tuple[str, np.ndarray]] = []
    rack_templates: list[tuple[str, np.ndarray]] = []
    empty_glyph_samples: list[tuple[str, np.ndarray]] = []
    rack_rects, rack_rings = [], []
    keys = [
        [premium_key(profile, r, c) for c in range(profile.width)] for r in range(profile.height)
    ]

    parsed = []
    for img, rows, rack in samples:
        if (img.shape[1], img.shape[0]) != size:
            raise CalibrationError("all calibration screens must be the same size")
        truth = _parse_truth_board(rows, profile)
        parsed.append((img, truth, rack))
        feats, crops = board_features(img, grid)
        for r in range(profile.height):
            for c in range(profile.width):
                v = feats[r, c]
                t = truth[r][c]
                if t is None:
                    empty_samples.setdefault(keys[r][c], []).append(v)
                    eg = extract_glyph(crops[r * profile.width + c], v)
                    if eg is not None and eg.ink_fraction >= 0.012:
                        empty_glyph_samples.append((keys[r][c], eg.vec))
                    continue
                tile_samples.append(v)
                glyph = extract_glyph(crops[r * profile.width + c], v)
                if glyph is None:
                    raise CalibrationError(
                        f"no letter found on the tile at row {r + 1}, column {c + 1}; "
                        "check the board rectangle and the typed board"
                    )
                templates.append((t[0], glyph.vec))
                if t[1]:
                    blank_ink.append(glyph.ink)
                else:
                    normal_ink.append(glyph.ink)
                    value_flags.append(glyph.value_mark)
                    if glyph.value_ink is not None:
                        marks.append(
                            (float(np.linalg.norm(glyph.value_ink - v[:3])), glyph.value_ink)
                        )

    if not tile_samples:
        raise CalibrationError("the calibration board needs at least one tile")
    clusters = _cluster(tile_samples)
    tiles = [Proto.fit(clusters[0], COMMITTED, floor=8.0)]
    tiles += [Proto.fit(cl, RECENT, floor=8.0) for cl in clusters[1:]]
    empty = {k: Proto.fit(v, floor=5.0) for k, v in empty_samples.items()}

    pitch = (grid.pitch_x + grid.pitch_y) / 2
    gx, gy, gw, gh = grid.rect
    for img, _truth, rack in parsed:
        letters = [ch for ch in rack if not ch.isspace()]
        if not letters:
            raise CalibrationError("type the rack letters (use ? for a blank)")
        blobs = []
        for proto in tiles:
            band = (0, 0, img.shape[1], img.shape[0])
            found = [
                b
                for b in find_tile_blobs(
                    img,
                    band,
                    proto.mean,
                    max(proto.radius * MATCH, 14.0),
                    (pitch * 0.75, pitch * 2.2),
                    native=grid.pitch_x,
                )
                if not _overlaps(b.rect, (gx, gy, gw, gh))
            ]
            groups = _rows_of(found, pitch)
            exact = [g for g in groups if len(g) == len(letters)]
            if exact:
                blobs = min(exact, key=lambda g: abs(g[0].rect[1] - (gy + gh)))
                break
        if not blobs:
            raise CalibrationError(
                f"could not find {len(letters)} rack tiles; check the typed rack and that the "
                "rack is inside the captured region"
            )
        for b, ch in zip(blobs, letters, strict=True):
            rack_rects.append(b.rect)
            rack_rings.append(b.ring)
            if ch == BLANK:
                continue
            glyph = extract_glyph(b.crop, b.ring)
            if glyph is None:
                raise CalibrationError(f"no letter found on rack tile '{ch}'")
            rack_templates.append((ch.upper(), glyph.vec))

    sides = [(w + h) / 2 for _, _, w, h in rack_rects]
    tile_side = float(np.median(sides))
    xs0 = min(x for x, _, _, _ in rack_rects)
    xs1 = max(x + w for x, _, w, _ in rack_rects)
    ys0 = min(y for _, y, _, _ in rack_rects)
    ys1 = max(y + h for _, y, _, h in rack_rects)
    spread = tile_side * 1.3 * profile.rack_size
    band = (
        int(max(0, min(xs0, (xs0 + xs1) / 2 - spread / 2) - tile_side)),
        int(ys0 - tile_side * 0.4),
        int(max(xs1, (xs0 + xs1) / 2 + spread / 2) + tile_side),
        int(ys1 + tile_side * 0.4),
    )
    ink_n = np.median(np.array(normal_ink), axis=0) if normal_ink else np.zeros(3, np.float32)
    ink_b = np.median(np.array(blank_ink), axis=0) if blank_ink else None
    # small digits mix with the tile's color; the strongest quarter shows their own color best
    marks.sort(key=lambda mark: -mark[0])
    strongest = [ink for _, ink in marks[: max(1, len(marks) // 4)]]
    cal = Calibration(
        profile_fingerprint=profile.fingerprint(),
        image_size=size,
        grid=grid,
        rack_band=band,
        rack_tile=tile_side,
        rack_proto=Proto.fit(rack_rings, floor=5.0),
        empty=empty,
        tiles=tiles,
        normal_ink=ink_n.astype(np.float32),
        blank_ink=None if ink_b is None else ink_b.astype(np.float32),
        values_expected=bool(value_flags) and float(np.mean(value_flags)) > 0.8,
        value_ink=np.median(strongest, axis=0).astype(np.float32) if strongest else None,
    )
    for letter, vec in templates:
        cal.add_template(letter, vec)
    rec = Recognizer(cal, profile)
    for img, _truth, rack in parsed:
        letters = [ch for ch in rack if not ch.isspace()]
        blobs = rec.rack_blobs(img, grid)
        if len(blobs) != len(letters):
            continue
        for b, ch in zip(blobs, letters, strict=True):
            glyph = extract_glyph(b.crop, b.ring)
            if ch != BLANK and glyph is not None:
                cal.add_template(ch.upper(), glyph.vec, rack=True)
    if not cal.rack_templates:
        for letter, vec in rack_templates:
            cal.add_template(letter, vec, rack=True)
    for key, vec in empty_glyph_samples:
        cal.add_empty_glyph(key, vec)

    rec._rebuild_templates()
    for img, truth, _rack in parsed:
        reading = rec.read(img)
        wrong = 0
        for r in range(profile.height):
            for c in range(profile.width):
                t = truth[r][c]
                got = reading.cells[r][c]
                if (t is None) != (got.letter is None) or (t and (got.letter, got.blank) != t):
                    wrong += 1
        if wrong > 0.03 * profile.width * profile.height:
            raise CalibrationError(
                f"{wrong} squares disagree with the typed board after calibration; "
                "check the board rectangle"
            )
    return cal


def _overlaps(a, b) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def _rows_of(blobs, pitch):
    groups: list[list] = []
    for b in sorted(blobs, key=lambda b: b.rect[1]):
        cy = b.rect[1] + b.rect[3] / 2
        for g in groups:
            gy = g[0].rect[1] + g[0].rect[3] / 2
            if abs(gy - cy) < pitch * 0.5:
                g.append(b)
                break
        else:
            groups.append([b])
    for g in groups:
        g.sort(key=lambda b: b.rect[0])
    return groups
