"""Reading a board that was located from its colors (see locate.py).

Squares that are off screen or covered by interface elements are reported as unseen; the search
treats them as walls, so suggestions never depend on squares that cannot be seen.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from itertools import chain

import cv2
import numpy as np

from tilelens.rules.profile import BLANK, Profile
from tilelens.vision.cells import (
    CROP,
    OTHER_INK,
    PATCH,
    RING,
    SAME_SURFACE,
    SOLID,
    WHOLE,
    Blob,
    corner_mark_ink,
    crop,
    extract_glyph,
    fill_of,
    find_tile_blobs,
    is_even,
    is_whole,
    lab_distance,
    lies_across,
    margin_of,
    mask_to_vec,
    median_over,
    off_line,
    one_digit,
    patch_features,
    reach_of,
    same_surface,
    shape_on,
    tiles_in_part,
    to_lab,
)
from tilelens.vision.grid import Grid, move_squares
from tilelens.vision.locate import (
    BoardHint,
    BoardNotFound,
    BoardView,
    _layout_classes,
    _palette,
    locate_board,
    measure_extent,
    with_extent,
)
from tilelens.vision.recognizer import (
    BLANK_COLOR,
    BLANK_OFF_LINE,
    COMMITTED,
    HOME,
    NO_INK,
    RECENT,
    SAME_TILE,
    TENTATIVE,
    UNSEEN,
    Calibration,
    CalibrationError,
    CellRead,
    NoTile,
    Proto,
    RackRead,
    Reading,
    Recognizer,
    is_clear,
    least_across,
    left_out,
    letter_like,
    open_starts,
    premium_key,
    stock_letter,
    tile_like,
)
from tilelens.vision.values import MAX_STAMP, MAX_VALUE, ValueVotes, reachable, sure_value

RING_OK = 16.0
PANEL_COLOR = 4.0  # an empty square that is further from its color may be a panel
UNIFORM = 9.0
BLANK_MARK = 18.0
BLANK_LETTER = 30.0
BLANK_GRAY = 8.0  # a purple 0 on green comes to 10 from gray, a clear gray value to 2
_BLACK = np.zeros(3, np.float32)
_WHITE = np.array([100, 0, 0], np.float32)
_COLOR_ONLY = np.array([0, 1, 1], np.float32)
NEW_COLOR_SUPPORT = 3
NEW_COLOR = "tile color not seen yet"
TILE_BACKGROUND = 14.0
OWN_COLOR = 25.0  # from the color of the rack; a game can draw a laid tile a little lighter
EMPTY_COLOR = 10.0
IN_HAND = 0.4, 0.8  # of a square: the sides of a tile in the hand, which is drawn smaller
BESIDE = 0.1  # of the square, which still shows beside that tile
ONE_TILE = 1.2
CORNER_COVERED = 30.0
EDGE_COVERED = 45.0
FIX_MATCH = 0.9
SAME_TILE_LEAD = 0.02
UNMARKED_LETTER = 0.9
LABEL_INK = 25.0
LABEL_MATCH = 0.85
LABEL_CONTRAST = 35.0
LETTER_CONTRAST = 45.0
MIN_STAMP_PITCH = 44.0  # full-resolution pixels per square
STAR_FRACTION = 0.015
STAR_EDGE = 0.15  # violet along this much of one side of a square is a panel, not the star
EXTENT_EVERY = 0.7  # seconds between measurements of the board's edges
LIGHT_INK = 60.0
STAMP_LETTER_MIN = 0.9  # only a tile whose letter is certain is stamped
OBSTRUCTION_GRID = (96, 54)  # columns and rows of the screen-space map
OBSTRUCTION_HEAT = 1.5
OBSTRUCTION_MAX = 8.0
OBSTRUCTION_DECAY = 0.93
RACK_ROW = 3  # this many tiles side by side are the rack, in whatever size
LAID_PART = 0.7  # of a square: a tile in the hand is this large
LAID_LEAST = 0.2  # of that part; the letter and what flies over it have other colors
LAID_RAISED = 0.07
LAID_COLOR = 28.0  # a white bubble over a red square is nearer to a yellow tile than to red
EMPTY_COLOR = 12.0  # white letters are nearer to a pale square than to the tile, but not near
SAME_PIXEL = 8  # two pictures of a square are the same if no channel differs by more
RACK_LEVEL = 0.35  # of a tile: how far a tile in the rack lies from its row
RACK_EXACT = 0.12  # and from its place
RACK_OFF = 0.3  # and the whole row from the place that the board tells
RACK_SIZE = 0.03  # of a tile: two that differ by less in size are tiles of one rack
CORNERS_ALIKE = 0.5
PLAYED = 0.87  # of the tiles in the rack: a smaller one is on the board
ROUND = 0.05  # of a tile: no round corner is smaller
TINY = 20  # pixels: no larger tile with round corners seems to have a square one
MIDDLE = 0.06  # of a tile: a letter is no further from the middle, a part of a sign is
CLEAR_LETTER = 0.95
RACK_STEP = 1.2  # sides of a tile from one place to the next, if only one place is known
TILE_LEFT = 0.05  # of a place in the rack: with less of the color of a tile, none is seen there
RACK_LEAST = 0.2  # of a square: smaller shapes are parts of letters
WHOLE_SIDE = 0.95  # of a tile's side: less is in view if something lies over it
PLAYED = 0.88  # of a rack tile's side: one on a square with less on both sides was played
OUTLINED = 0.35  # of a square: the outline of a new word takes less than this
RACK_NEAR = 0.2  # the rack has no new place in a game that seems to have moved by less
SAME_PLACE = 0.05
LINE = 25  # two pixels side by side that differ by more are on a line of a letter or an outline
SHOWN = 0.1  # of the lines of a tile: with less in view, nothing tells that the rack is there
LINES_ACROSS = 0.01  # and so much of them runs up, and as much across
RACK_SIZES = 64  # so many places of the rack in other sizes are remembered
DEFAULT_RACK_ZONE = (0.0, 1.0, 0.35, 1.0)  # whole width: the game window can sit anywhere


NO_CROP = np.zeros((CROP, CROP, 3), np.uint8)
NO_CROP.flags.writeable = False


def _gone(cell: CellRead, letter: str) -> bool:
    """The square cannot show this letter."""
    if cell.uncertain and not cell.only_blank:
        return cell.letter is not None and letter not in (cell.letter, *cell.candidates)
    return cell.state != UNSEEN and cell.letter != letter


def _same_picture(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and cv2.norm(a, b, cv2.NORM_INF) <= SAME_PIXEL


def _same_lines(a: np.ndarray, b: np.ndarray) -> bool:
    """Two pictures of a square show its lines at the same place. Noise and another brightness do
    not count: their difference is about the same in each row and column."""
    if a.shape != b.shape:
        return False
    if np.array_equal(a, b):
        return True
    off = cv2.subtract(a, b, dtype=cv2.CV_32F)
    off -= off.mean(axis=(0, 1))
    return max(np.abs(off.mean(axis=k)).max() for k in (0, 1)) <= SAME_PIXEL


def _copy(cell: CellRead) -> CellRead:
    new = CellRead.__new__(CellRead)
    new.__dict__.update(cell.__dict__)
    return new


def _expected_lab(profile: Profile) -> np.ndarray:
    keys, palette = _palette(profile)
    return palette[_layout_classes(profile, keys)]


WORK_PITCH = 44.0


def work_frame(img: np.ndarray, grid: Grid) -> tuple[np.ndarray, Grid]:
    """Downscale so squares are about WORK_PITCH pixels; reading cost no longer grows with zoom."""
    f = WORK_PITCH / grid.pitch_x
    if f >= 0.9:
        return img, grid
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return small, grid.scaled(f)


def cell_sample(img: np.ndarray, grid: Grid, r: int, c: int):
    cell = crop(img, grid.cell_rect(r, c))
    patch = cv2.resize(cell, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
    feat = patch_features(to_lab(patch))
    inner = crop(img, grid.cell_rect(r, c, inset=0.06))
    return feat, cv2.resize(inner, (CROP, CROP), interpolation=cv2.INTER_AREA)


def ring_colors(crops: list[np.ndarray]) -> np.ndarray:
    """cell_sample(...)[0][:3] of every cell crop, converted and measured together."""
    patches = np.empty((len(crops) * PATCH, PATCH, 3), np.uint8)
    for i, cell in enumerate(crops):
        cv2.resize(
            cell,
            (PATCH, PATCH),
            dst=patches[i * PATCH : (i + 1) * PATCH],
            interpolation=cv2.INTER_AREA,
        )
    lab = to_lab(patches).reshape(len(crops), PATCH, PATCH, 3)
    return median_over(lab[:, RING], axis=1)


def rack_zone(profile: Profile) -> tuple[float, float, float, float]:
    app = profile.appearance
    return app.rack_zone if app and app.rack_zone else DEFAULT_RACK_ZONE


def _square_under(b: Blob, view: BoardView | None, unlike: float = 0.15) -> tuple[int, int] | None:
    """The board square that this shape fills exactly, or one with another size inside it."""
    if view is None:
        return None
    g = view.grid
    x, y, w, h = b.rect
    cx, cy = x + w / 2, y + h / 2
    c = int((cx - g.x0) // g.pitch_x)
    r = int((cy - g.y0) // g.pitch_y)
    if not (0 <= r < g.rows and 0 <= c < g.cols):
        return None
    ccx, ccy = g.cell_center(r, c)
    near = abs(cx - ccx) < 0.15 * g.pitch_x and abs(cy - ccy) < 0.15 * g.pitch_y
    same_size = abs((w + h) / 2 - g.pitch_x) < unlike * g.pitch_x
    return (r, c) if near and same_size else None


def _on_board(b: Blob, view: BoardView | None) -> bool:
    """This shape fills a board square, or it would if nothing hid one side of it."""
    x, y, w, h = b.rect
    side = max(w, h)
    corners = {(x, y), (x + w - side, y + h - side)}
    return any(_square_under(replace(b, rect=(*at, side, side)), view) for at in corners)


def _in_column(b: Blob, grid: Grid) -> bool:
    """As wide as a square and in line with a column: a tile on the board, or a part of one."""
    column = (b.rect[0] + b.rect[2] / 2 - grid.x0) / grid.pitch_x - 0.5
    same_width = abs(b.rect[2] - grid.pitch_x) < 0.15 * grid.pitch_x
    return same_width and abs(column - round(column)) < 0.15


def _on_board_square(b: Blob, view: BoardView | None, expected, tile_lab) -> bool:
    """A board square that happens to share the rack tile color, seen through the rack zone."""
    square = None if expected is None else _square_under(b, view)
    if square is None:
        return False
    color, tile = expected[square], tile_lab[:3]
    own = np.linalg.norm(b.ring[:3] - color) < np.linalg.norm(b.ring[:3] - tile)
    return bool(own and np.linalg.norm(color - tile) < 25)


def find_rack(
    img: np.ndarray,
    profile: Profile,
    tile_lab: np.ndarray,
    radius: float,
    view: BoardView | None = None,
    expected: np.ndarray | None = None,
    band: tuple[int, int, int, int] | None = None,
    memo: dict | None = None,
    known: float | None = None,
    no_tile=None,
    places: Sequence[RackPlace] = (),
) -> list[Blob]:
    """The row of rack tiles: same-sized tile-colored squares, side by side, in the rack zone.
    Games draw icons in that color too (the tile bag). They have another shape, or another size
    than the tiles that were seen before (known), or the player said that they are no tile.
    What fills a square of the board is in the rack only if the rack had a tile there before, or
    if the row has the step of a rack or is a whole one."""
    H, W = img.shape[:2]
    x0, x1, y0, y1 = rack_zone(profile)
    band = band or (round(x0 * W), round(y0 * H), round(x1 * W), round(y1 * H))
    x0, y0, x1, y1 = band

    def cut(x: int, y: int, w: int, h: int) -> bool:
        """The band ends in this shape."""
        first = 0 < x0 >= x - 1 or 0 < y0 >= y - 1
        return first or W > x1 <= x + w + 1 or H > y1 <= y + h + 1

    least = max(0.01 * H, 0.0 if view is None else round(RACK_LEAST * view.grid.pitch_x))
    small = [place for place in places if place.side < least]  # beside a board that was zoomed
    sizes = min([least, *(0.8 * place.side for place in small)]), 0.14 * H
    blobs = find_tile_blobs(img, band, tile_lab, radius, sizes, memo=memo)
    blobs = [
        b
        for b in blobs
        if (sum(b.rect[2:]) >= 2 * least or any(place.has(b) for place in small))
        and b.fill >= SOLID
        and 0.8 <= b.rect[2] / b.rect[3] <= 1.25
        and not cut(*b.rect)
        and not _on_board_square(b, view, expected, tile_lab)
        and not (no_tile and no_tile(b, img))
    ]
    if not blobs:
        return []

    def free(b: Blob) -> bool:
        return not _on_board(b, view)

    def middle(b: Blob) -> float:
        return b.rect[1] + b.rect[3] / 2

    rows: list[list[Blob]] = []
    for b in sorted(blobs, key=middle):
        if rows and middle(b) - middle(rows[-1][-1]) < 0.12 * b.rect[3]:
            rows[-1].append(b)
        else:
            rows.append([b])
    best: list[Blob] = []
    top = (0, False, 0, False, False, 0.0)
    for row in rows:
        # a row can hold tiles and other tile-colored shapes of another size (letters of a
        # button label): the rack is the group of one size that covers the most area
        for group in _size_groups(row):
            side = float(np.mean([(b.rect[2] + b.rect[3]) / 2 for b in group]))
            fits = known and any(_fits(b, known) or any(p.has(b) for p in places) for b in group)
            if known and len(group) < RACK_ROW and not fits:
                continue
            at = _at_places(group, side, places, free, profile.rack_size)
            if any(at):
                group = [b for b, here in zip(group, at, strict=True) if here or free(b)]
            elif places and not _is_new_place(group, side, places, view, profile.rack_size):
                continue
            word = _is_word(group, view)
            # played tiles in a row are larger than the rack on a zoomed board
            loose = sum(map(free, group))
            beside = 3 * loose > len(group) and bool(known or len(group) >= RACK_ROW)
            sure = 0 if word else sum(at)
            size = sure, loose >= RACK_ROW, sum(at), not word, beside, len(group) * side**2
            if size > top:
                best, top = group, size
    best.sort(key=lambda b: b.rect[0])
    most = profile.rack_size
    if top[4] and not top[2]:
        best = _without_played(best, view, most)
    if len(best) <= most:
        return best
    runs = [best[i : i + most] for i in range(len(best) - most + 1)]
    return max(runs, key=lambda run: (sum(map(free, run)), -np.ptp([b.rect[2:] for b in run])))


def _same(side: float, other: float) -> bool:
    return abs(side - other) < max(1.0, RACK_SIZE * other)


def _at_places(
    row: list[Blob], side: float, places: Sequence[RackPlace], free, most: int
) -> list[bool]:
    """Which tiles of this row lie where the rack had one. If the game has another size now, the
    tiles have just that size too. Otherwise the board was zoomed, and this is a word on it.
    Three tiles beside the squares that lie elsewhere show that the rack has a new place."""
    sure = [p for p in places if _same(p.side, places[0].side) or _same(side, p.side)]
    at = [any(p.reaches(b, most) and (p.has(b) or p.is_level(b)) for p in sure) for b in row]
    elsewhere = sum(free(b) and not here for b, here in zip(row, at, strict=True))
    return at if elsewhere < RACK_ROW else [False] * len(row)


def _is_new_place(
    row: list[Blob], side: float, places: Sequence[RackPlace], view: BoardView | None, most: int
) -> bool:
    """The rack can lie here now, although it had other places."""
    if len(row) < RACK_ROW:
        loose = [b for b in row if _square_under(b, view, OUTLINED) is None]
        return any(place.suits(b) for place in places for b in loose)
    if not _is_word(row, view):
        return True
    step = _place_of([b.rect for b in row], (0, 0), view.grid).step
    return len(row) >= most and any(
        _same(side, place.side) and abs(step - place.step) < abs(step - view.grid.pitch_x)
        for place in places
    )


def _is_word(row: list[Blob], view: BoardView | None) -> bool:
    """These tiles lie in squares, and their step does not tell that they are a rack."""
    if view is None:
        return False
    if len(row) < RACK_ROW:
        return any(_on_board(b, view) for b in row)

    def inside(b: Blob) -> bool:
        """The outline of a new word makes its tiles smaller. A cover moves their middles."""
        whole = min(b.rect[2:]) >= WHOLE_SIDE * max(b.rect[2:])
        return whole and _square_under(b, view, OUTLINED) is not None

    played = sum(inside(b) or _on_board(b, view) for b in row)
    rects = [b.rect for b in row if inside(b)]
    in_step = len(rects) < 2 or _place_of(rects, (0, 0), view.grid).in_step()
    return 2 * played >= len(row) and in_step


def _without_played(rack: list[Blob], view: BoardView | None, most: int) -> list[Blob]:
    """A played tile can lie level with the rack: it fills a square, and it is out of step or of
    another size."""
    side = np.median([s for b in rack for s in b.rect[2:]])
    rack = [b for b in rack if max(b.rect[2:]) > PLAYED * side or not _on_board(b, view)]
    free = [b for b in rack if not _on_board(b, view)]
    if len(free) >= RACK_ROW and len(free) < len(rack):
        side = np.median([s for b in free for s in b.rect[2:]])
    whole = [b for b in free if min(b.rect[2:]) > WHOLE_SIDE * side]
    if view is not None and RACK_ROW <= len(whole) < len(rack):
        place = _place_of([b.rect for b in whole], (0, 0), view.grid)
        at = [place.holds(b) and place.reaches(b, most) for b in rack]
        rack = [b for b, here in zip(rack, at, strict=True) if here or not _on_board(b, view)]
    while len(rack) > RACK_ROW:
        gaps = np.diff([b.rect[0] for b in rack])  # a tile that was taken out leaves a whole place
        step = np.median(gaps / np.maximum(1, np.round(gaps / (1.15 * side))))
        for end, gap in ((0, gaps[0]), (-1, gaps[-1])):
            places = gap / step
            neighbour = rack[1 if end == 0 else -2]
            if min(neighbour.rect[2:]) < WHOLE_SIDE * side:
                continue
            if abs(places - round(places)) > 0.12 and _on_board(rack[end], view):
                del rack[end]
                break
        else:
            break
    return rack


def step_of(xs: Sequence[float], side: float) -> float:
    """From one place in a rack to the next, or 0 if it has only one tile."""
    wide = max(xs) - min(xs)
    if not wide:
        return 0.0
    least = min(np.diff(sorted(xs)))
    least /= max(1, round(least / (1.15 * side)))  # over places without a tile
    return wide / round(wide / least)


def _fits(b: Blob, known: float) -> bool:
    """A tile of this size. It is about 15% larger under the pointer."""
    return all(0.88 * known <= side <= 1.2 * known for side in b.rect[2:])


def _size_groups(row: list[Blob]) -> list[list[Blob]]:
    """Blobs of one row grouped by size, each group within 20% of its median."""
    items = sorted(row, key=lambda b: (b.rect[2] + b.rect[3]) / 2)
    groups: list[list[Blob]] = []
    for b in items:
        size = (b.rect[2] + b.rect[3]) / 2
        for g in groups:
            med = float(np.median([(x.rect[2] + x.rect[3]) / 2 for x in g]))
            if abs(size - med) < 0.2 * med:
                g.append(b)
                break
        else:
            groups.append([b])
    return groups


def _has_label(key: str) -> bool:
    """A square of this type can show a printed label. A start square can show any sign."""
    return key != "plain" and not key.endswith("*")


def _label_clusters(glyphs: list[np.ndarray]) -> list[np.ndarray]:
    """The most common shape among a premium type's glyphs is its printed label."""
    if len(glyphs) < 2:
        return []
    mat = np.array(glyphs)
    sims = mat @ mat.T
    support = (sims > LABEL_MATCH).sum(axis=1)
    i = int(np.argmax(support))
    if support[i] < max(2, 0.4 * len(glyphs)):
        return []
    members = [glyphs[j] for j in np.nonzero(sims[i] > LABEL_MATCH)[0]]
    return members[:4]


def _learn_tile_backgrounds(cal: Calibration, seen: list[tuple[np.ndarray, np.ndarray]]) -> None:
    """Keep tile colors seen on at least two squares, so a lone panel corner is not one."""
    colors = [col for col, _ in seen]
    for col in colors:
        support = sum(1 for o in colors if float(np.linalg.norm(o - col)) < TILE_BACKGROUND)
        if support >= 2:
            cal.add_tile_background(col)


def rack_tiles(frame: np.ndarray, profile: Profile, view: BoardView | None = None) -> list[Blob]:
    """Rack tiles found by the profile's rack tile color."""
    app = profile.appearance
    tile_lab = to_lab(np.array(app.rack_tile, np.uint8).reshape(1, 1, 3)).reshape(3)
    return find_rack(frame, profile, tile_lab, 22.0, view, _expected_lab(profile))


def calibrate_auto(frame: np.ndarray, profile: Profile, rack: str) -> Calibration:
    """Learn from one screen: the board is found from its colors; only the rack is typed."""
    app = profile.appearance
    if app is None or app.rack_tile is None:
        raise CalibrationError("the profile needs [appearance] squares and rack_tile")
    try:
        view = locate_board(frame, profile)
    except BoardNotFound as exc:
        raise CalibrationError(f"board not found: {exc}") from None
    grid = view.grid
    board_img, board_grid = work_frame(frame, grid)
    expected = _expected_lab(profile)
    keys = [
        [premium_key(profile, r, c) for c in range(profile.width)] for r in range(profile.height)
    ]
    blobs = rack_tiles(frame, profile, view)
    under_rack = _covered_by(
        frame, grid, profile.height, profile.width, [b.rect for b in blobs], profile.rack_size
    )
    by_key: dict[str, list[np.ndarray]] = {}
    tile_backgrounds: list[np.ndarray] = []
    empty_feats: dict[str, list[np.ndarray]] = {}
    for r in range(profile.height):
        for c in range(profile.width):
            if not view.visible[r, c] or under_rack[r, c]:
                continue
            feat, crop_ = cell_sample(board_img, board_grid, r, c)
            if np.linalg.norm(feat[:3] - expected[r, c]) >= RING_OK:
                glyph = extract_glyph(crop_, feat)
                if glyph is not None and glyph.value_mark and not glyph.touches_edge:
                    tile_backgrounds.append((feat[:3], glyph.vec))
                continue
            glyph = extract_glyph(crop_, feat, label=_has_label(keys[r][c]))
            if glyph is None:
                empty_feats.setdefault(keys[r][c], []).append(feat)
            else:
                by_key.setdefault(keys[r][c], []).append((glyph.vec, glyph.ink, glyph.value_mark))

    letters = [ch for ch in rack.upper() if not ch.isspace()]
    if len(blobs) != len(letters):
        raise CalibrationError(
            f"found {len(blobs)} rack tiles but {len(letters)} letters were typed"
        )
    rings, rack_glyphs, value_flags, blank_ink = [], [], [], None
    for b, ch in zip(blobs, letters, strict=True):
        rings.append(b.ring)
        if ch == BLANK:
            blank_ink = corner_mark_ink(b.crop, b.ring)
            continue
        glyph = extract_glyph(b.crop, b.ring)
        if glyph is None:
            raise CalibrationError(f"no letter found on rack tile '{ch}'")
        rack_glyphs.append((ch, glyph))
        value_flags.append(glyph.value_mark)

    sides = [(b.rect[2] + b.rect[3]) / 2 for b in blobs]
    xs0 = min(b.rect[0] for b in blobs)
    xs1 = max(b.rect[0] + b.rect[2] for b in blobs)
    ys0 = min(b.rect[1] for b in blobs)
    ys1 = max(b.rect[1] + b.rect[3] for b in blobs)
    side = float(np.median(sides))
    cal = Calibration(
        profile_fingerprint=profile.fingerprint(),
        image_size=(frame.shape[1], frame.shape[0]),
        grid=grid,
        rack_band=(int(xs0 - side), int(ys0 - side * 0.4), int(xs1 + side), int(ys1 + side * 0.4)),
        rack_tile=side,
        rack_proto=Proto.fit(rings, floor=6.0),
        empty={k: Proto.fit(v, floor=5.0) for k, v in empty_feats.items()},
        tiles=[Proto.fit(rings, COMMITTED, floor=8.0)],
        normal_ink=np.median([g.ink for _, g in rack_glyphs], axis=0).astype(np.float32)
        if rack_glyphs
        else np.zeros(3, np.float32),
        blank_ink=None,
        values_expected=bool(value_flags) and float(np.mean(value_flags)) > 0.8,
        auto=True,
        blank_value_ink=blank_ink,
    )
    for ch, glyph in rack_glyphs:
        cal.add_template(ch, glyph.vec, rack=True)
    _learn_tile_backgrounds(cal, tile_backgrounds)
    if not cal.tile_backgrounds:
        # a single tile counts when its letter clearly is one of the typed rack letters
        rack_vecs = [g.vec for _, g in rack_glyphs]
        for col, vec in tile_backgrounds:
            if rack_vecs and max(float(v @ vec) for v in rack_vecs) > 0.85:
                cal.add_tile_background(col)
    label_inks = []
    for key, items in by_key.items():
        if cal.values_expected:
            # a glyph with a point value is a tile in the square's own color, not a label
            items = [it for it in items if not it[2]]
        members = _label_clusters([v for v, _, _ in items])
        for vec in members:
            cal.add_empty_glyph(key, vec)
        if members:
            label_inks += [
                ink for v, ink, _ in items if any(float(v @ m) > LABEL_MATCH for m in members)
            ]
    if label_inks:
        cal.label_ink = np.median(np.array(label_inks), axis=0).astype(np.float32)
    return cal


def has_star(crop_: np.ndarray) -> bool:
    """Violet pixels in the middle of a square: the star drawn on the start square. A violet
    panel over a part of the square comes in from a side."""
    hsv = cv2.cvtColor(crop_, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    violet = cv2.inRange(hsv, (118, 70, 90), (158, 255, 255)) > 0
    if violet[h // 8 : h - h // 8, w // 8 : w - w // 8].mean() < STAR_FRACTION:
        return False
    a, b = max(1, h // 24), max(1, w // 24)
    sides = violet[:a], violet[-a:], violet[:, :b], violet[:, -b:]
    return max(side.mean() for side in sides) < STAR_EDGE


def _corner_covered(crop_: np.ndarray, feat: np.ndarray, lab: np.ndarray | None = None) -> bool:
    """Part of the square is hidden under something of another color (a panel corner)."""
    size = crop_.shape[0]
    if lab is None:
        lab = to_lab(crop_)
    ring = feat[:3]
    a, b = round(size * 0.14), round(size * 0.4)
    spots = (
        lab[a:b, a:b],
        lab[a:b, size - b : size - a],
        lab[size - b : size - a, a:b],
        lab[size - b : size - a, size - b : size - a],
    )
    corners = median_over(np.stack([s.reshape(-1, 3) for s in spots]), axis=1)
    # a panel edge across the square leaves a band of its color along one side
    a, b, m = round(size * 0.06), round(size * 0.14), round(size * 0.25)
    strips = (
        lab[a:b, m : size - m],
        lab[size - b : size - a, m : size - m],
        lab[m : size - m, a:b],
        lab[m : size - m, size - b : size - a],
    )
    edges = median_over(np.stack([s.reshape(-1, 3) for s in strips]), axis=1)
    # the ring mixes both colors when a panel hides half the square; corners do not
    pairs = [corners[i] - corners[j] for i in range(4) for j in range(i + 1, 4)]
    vecs = np.concatenate([corners - ring, edges - ring, pairs])
    limits = np.repeat([CORNER_COVERED, EDGE_COVERED, CORNER_COVERED], [4, 4, 6])
    norms = np.sqrt(np.add.reduce(vecs * vecs, axis=1))
    over = norms > limits
    for i in np.flatnonzero(np.abs(norms - limits) <= 1e-4 * limits):
        # the norm of a 3-vector is a dot product; measure the ones near the limit that way
        over[i] = float(np.linalg.norm(np.array(vecs[i]))) > limits[i]
    return bool(over.any())


def _flat(crop_: np.ndarray) -> bool:
    """crop_.std() < 6, decided by a cheap estimate unless that lies close to 6."""
    spread = float(cv2.meanStdDev(crop_.reshape(-1, 1))[1][0, 0])
    if abs(spread - 6.0) > 1e-3:
        return spread < 6.0
    return float(crop_.std()) < 6


def _without_line(raw: np.ndarray) -> bool:
    """A side of the square shows no grid line, but the color of the square."""
    middle = np.median(raw.reshape(-1, 3), axis=0)
    sides = raw[0], raw[-1], raw[:, 0], raw[:, -1]
    return any(np.abs(side - middle).max(axis=1).mean() < 0.5 for side in sides)


def _own_corners(b: Blob, square: bool, usual: float) -> bool:
    """A cover with a straight edge closes two corners, and a round one opens one much more. All
    tiles of a game can have square corners, and the smallest ones can seem to have one."""
    least, second, *_, most = sorted(b.corners)
    if square:
        return most == 0
    alike = least + 1 >= CORNERS_ALIKE * usual or usual <= 3
    if max(b.rect[2:]) < PATCH and second - least > 1:
        return False
    return second > 0 and (least > 0 or max(b.rect[2:]) <= TINY) and alike


def _is_all_cover(b: Blob, letters: list[Blob]) -> bool:
    """This empty tile can be a cover in the color of the tiles. That one has a corner that is
    nearly square, or on a small tile less round than those of the tiles with a letter."""
    least, side = min(b.corners), max(b.rect[2:])
    if not letters:
        return least < max(1, ROUND * side if side >= PATCH else 0)
    usual = np.median([min(one.corners) for one in letters])
    if side >= PATCH:
        return least < min(usual, ROUND * side)
    same = [min(one.corners) for one in letters if one.rect[2:] == b.rect[2:]]
    return least < min([usual, *same])


def _moves(rect, seen) -> tuple[tuple[int, int], ...] | None:
    """How far the edges of this tile lie inside those of the one that was seen at its place."""
    x, y, w, h = rect
    for u, v, wide, high in seen:
        if abs(2 * (x - u) + w - wide) < wide and abs(2 * (y - v) + h - high) < high:
            return (x - u, u + wide - x - w), (y - v, v + high - y - h)
    return None


def _is_cut(b: Blob, seen: list[Blob]) -> bool:
    """A cover took a part of this tile. It leaves the other three edges just where they were, and
    it takes the ends of the two round corners. A tile that is drawn in another size does not."""
    for old in seen:
        at = _moves(b.rect, [old.rect])
        if at is None:
            continue
        inside = at[1] + at[0]  # top, bottom, left, right
        if max(inside) < 2 or sum(map(bool, inside)) != 1:
            return False
        ends = ((0, 1), (2, 3), (0, 2), (1, 3))[inside.index(max(inside))]
        before, now = (sum(one.corners[i] for i in ends) for one in (old, b))
        return now < before or before < 4
    return False


def _lost_an_edge(blobs: list[Blob], seen: list[Blob]) -> list[bool]:
    """Which tiles a cover has cut since they were seen. If a tile has neither edge at its place,
    the rack moved or has another size."""
    rects = [b.rect for b in seen]
    moves = [_moves(b.rect, rects) for b in blobs]
    if any(min(map(abs, pair)) > 1 for at in moves if at for pair in at):
        return [False] * len(blobs)
    return [_is_cut(b, seen) for b in blobs]


def _with_new(blobs: list[Blob], seen: list[Blob]) -> list[Blob]:
    """The edges as they were seen first, so that a cover that comes slowly does not change them."""
    rects = [b.rect for b in seen]
    moves = [_moves(b.rect, rects) for b in blobs]
    if any(max(map(abs, pair)) > 1 for at in moves if at for pair in at):
        return blobs
    return [*seen, *(b for b, at in zip(blobs, moves, strict=True) if at is None)]


def _is_mostly(part: np.ndarray, color: tuple[int, ...] | None) -> bool:
    if color is None:
        return False
    low, high = ([c + d for c in color] for d in (-SAME_PIXEL, SAME_PIXEL))
    return cv2.inRange(part, np.array(low), np.array(high)).mean() > 127


def _solid_corner(img: np.ndarray, rect) -> bool:
    """One color fills a corner of the box further than the round corner of a tile does."""
    x, y, w, h = rect
    if min(w, h) < PATCH:
        return False
    tile, n = img[y : y + h, x : x + w], max(4, round(min(w, h) * 0.09))
    corners = tile[:n, :n], tile[:n, -n:], tile[-n:, :n], tile[-n:, -n:]
    return any(cv2.norm(c[:-1, :-1], c[1:, 1:], cv2.NORM_INF) == 0 for c in corners)


def _slack(b: Blob) -> float:
    """By how many pixels a whole tile can be wider than it is high: its lines get no larger with
    it, up to a point."""
    side = max(b.rect[2:])
    return max(2.1, min(3.1, 0.09 * side), 0.036 * side)


def _rack_bounds(img: np.ndarray, rects, most: int = 7) -> tuple[float, float, float, float, bool]:
    """The tiles and what lies behind them, and whether that ends on all sides of them."""
    xs = [x for x, _, w, _ in rects] + [x + w for x, _, w, _ in rects]
    ys = [y for _, y, _, h in rects] + [y + h for _, y, _, h in rects]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    x, y, width, side = max(rects, key=lambda r: r[1])
    top = max(0, y - side)
    band = img[top : y + 2 * side]
    for offset, tolerance in ((2, 0), (2, 5), (margin_of(side), 0), (round(side * 0.17), 30)):
        if y - offset < top:
            continue
        seed = x + width // 2, y - offset - top
        diff = (tolerance,) * 3
        _, _, mask, (left, above, wide, tall) = cv2.floodFill(
            band, None, seed, 0, diff, diff, cv2.FLOODFILL_MASK_ONLY | 4
        )
        if tall >= 2 * side:
            # A matching board line can join the backing.
            solid = np.flatnonzero(mask[1:-1, 1:-1].sum(axis=1) > wide / 2)
            if not solid.size:
                continue
            above, tall = int(solid[0]), int(solid[-1] - solid[0]) + 1
        above += top
        if (
            left < x0
            and left + wide > x1
            and above < y
            and above + tall > y + side
            and 2 * side < wide < 10 * side
            and tall < 2 * side
        ):
            # A fine outline can divide the backing into inner and outer bands.
            if above >= top + 3 and np.array_equal(
                img[above - 3, seed[0]], img[y - offset, seed[0]]
            ):
                _, _, _, (a, b, w, h) = cv2.floodFill(
                    band, None, (seed[0], above - top - 3), 0, flags=cv2.FLOODFILL_MASK_ONLY | 4
                )
                if a < left and a + w > left + wide and b + top + h > above + tall and h < 2 * side:
                    left, above, wide, tall = a, b + top, w, h
            fringe = int(tolerance > SAME_PIXEL)
            box = left - fringe, left + wide + fringe, above, above + tall
            if _surrounds(box, rects, (x0, x1, y, y + side), img.shape, most):
                return *box[:2], min(y0, box[2]), max(y1, box[3]), True
    return *_near_bounds(img, rects, (x0, x1, y0, y1)), False


def _surrounds(box, rects, tiles, shape, most: int) -> bool:
    """This is the backing of these tiles, and it did not run into something beside it: they lie in
    its middle, and it goes on beside them by whole places of the rack."""
    left, right, above, below = box
    x0, x1, y0, y1 = tiles
    side = y1 - y0
    over, near = y0 - above, max(3, 0.08 * side)
    if left <= 0 or above <= 0 or right >= shape[1] or below >= shape[0]:
        return False
    if abs(over - (below - y1)) > near:
        return False
    beside = x0 - left - over, right - x1 - over
    step = step_of([x + w / 2 for x, _, w, _ in rects], side)
    if not step:
        places = round(sum(beside) / (RACK_STEP * side))
        step = sum(beside) / places if places else RACK_STEP * side
        if not 1 < step / side < 1.5:
            return False
    if round((right - left - 2 * over) / step) > most:
        return False
    return all(abs(at - round(at / step) * step) <= near for at in beside)


def _near_bounds(img: np.ndarray, rects, tiles) -> tuple[float, float, float, float]:
    """The tiles and a little beside them, if the color above them is there too."""
    x0, x1, y0, y1 = tiles
    pad = 0.25 * rects[0][3]
    x, y = x0 + rects[0][2] // 2, y0 - max(3, round(pad / 3))
    if y < 0:
        return tiles
    color = img[y, x].astype(float)
    if not cv2.inRange(img[y : y + 1, x0:x1], color - SAME_PIXEL, color + SAME_PIXEL).all():
        return tiles

    def reach(row: int, col: int, down: int, right: int) -> float:
        """How far that color goes on from a side of the tiles, if it is there halfway."""
        inset = round(pad / 2)
        for n in range(inset, round(pad) + 1):
            r, c = row + n * down, col + n * right
            inside = 0 <= r < img.shape[0] and 0 <= c < img.shape[1]
            if not inside or max(abs(img[r, c] - color)) > SAME_PIXEL:
                return n if n > inset else 0
        return pad

    above = img[max(0, y0 - round(pad)) : y + 1, x][::-1]
    height = int(np.argmin(np.append(np.abs(above - color).max(axis=1) <= SAME_PIXEL, False)))
    middle = (y0 + y1) // 2
    return (
        x0 - reach(middle, x0, 0, -1),
        x1 + reach(middle, x1, 0, 1),
        max(y0 - pad, y + 1 - height - 2),  # allow for rounding the grid
        y1 + reach(y1, x, 1, 0),
    )


def _covered_by(img: np.ndarray, grid, rows: int, cols: int, rects, most: int = 7) -> np.ndarray:
    """Squares under the rack, which floats on top of the board in zoomed views."""
    if not rects:
        return np.zeros((rows, cols), bool)
    x0, x1, y0, y1, backing = _rack_bounds(img, rects, most)
    xs_, ys_, w, h = grid.axes(rows, cols)
    cx, cy = np.array(xs_), np.array(ys_)
    across = (cx < x1) & (x0 < cx + w)
    down = (cy < y1) & (y0 < cy + h)
    mask = down[:, None] & across[None, :]

    # Check for a tile face continuing across a misplaced grid line up to the backing.
    def beside(frame, origin, pitch, starts, size, other, span, lo, hi, a, b, result):
        for edge, offsets, direction in ((lo, lo - starts - size, -1), (hi, starts - hi, 1)):
            for i in np.flatnonzero((offsets >= 0) & (offsets < margin_of(size))):
                for j in np.flatnonzero((other + span > a) & (other < b)):
                    u, v = sorted((edge, edge + direction * (offsets[i] + size // 5)))
                    lines = frame[
                        max(0, other[j] + span // 4) : other[j] + 3 * span // 4,
                        max(0, u) : v,
                    ]
                    if not lines.size:
                        continue
                    # A grid line may itself be cut off as its colour changes.
                    # Include the rounding gap, up to the width of a grid line.
                    depth = min(2 + offsets[i], max(2, round(size * 0.03)))
                    end = lines[:, -depth:] if direction < 0 else lines[:, :depth]
                    if (np.ptp(lines, axis=1).max(axis=1) <= SAME_PIXEL).mean() > 0.4 or (
                        abs(origin + (i + (direction < 0)) * pitch - edge) < 1
                        and (np.ptp(end, axis=1).max(axis=1) > SAME_PIXEL).mean() > 0.8
                    ):
                        result[j, i] = True

    if backing and min(w, h) > 10:
        beside(img, grid.x0, grid.pitch_x, cx, w, cy, h, x0, x1, y0, y1, mask)
        beside(img.transpose(1, 0, 2), grid.y0, grid.pitch_y, cy, h, cx, w, y0, y1, x0, x1, mask.T)
    return mask


def _place_of(rects, size: tuple[int, int], grid: Grid) -> RackPlace:
    _, y, w, h = np.median(rects, axis=0)
    xs = tuple(rect[0] + rect[2] / 2 for rect in rects)
    return RackPlace(size, grid, xs, float(y + h / 2), float(w), float(h))


class ObstructionMap:
    """Where on the screen something other than the game keeps lying over the board.

    The game's own panels and buttons stay where they are while the board moves under them, and
    other windows (Discord's own interface, another app) lie over everything. Squares that were
    taken for foreign again and again are remembered in screen coordinates, so what moves there
    is skipped at once and is not learned from. They are forgotten soon after the thing leaves."""

    def __init__(self) -> None:
        cols, rows = OBSTRUCTION_GRID
        self.heat = np.zeros((rows, cols), np.float32)

    def _slice(self, rect, size):
        cols, rows = OBSTRUCTION_GRID
        x, y, w, h = rect
        fw, fh = size
        x0, x1 = int(max(0, x) * cols / fw), int(np.ceil(min(fw, x + w) * cols / fw))
        y0, y1 = int(max(0, y) * rows / fh), int(np.ceil(min(fh, y + h) * rows / fh))
        return slice(y0, max(y0 + 1, y1)), slice(x0, max(x0 + 1, x1))

    def decay(self) -> None:
        self.heat *= OBSTRUCTION_DECAY

    def mark(self, rect, size) -> None:
        ys, xs = self._slice(rect, size)
        self.heat[ys, xs] = np.minimum(OBSTRUCTION_MAX, self.heat[ys, xs] + 1.0)

    def active(self) -> bool:
        return bool(self.heat.max() >= OBSTRUCTION_HEAT)

    @staticmethod
    def spans(xs, ys, w: int, h: int, size) -> tuple:
        """The heat cells that squares at columns xs and rows ys, each w by h, cover."""
        cols, rows = OBSTRUCTION_GRID

        def span(starts, length: int, full: int, n: int):
            a = np.asarray(starts)
            lo = (np.maximum(0, a) * n / full).astype(np.int64)
            hi = np.ceil(np.minimum(full, a + length) * n / full).astype(np.int64)
            return np.minimum(lo, n), np.minimum(np.maximum(lo + 1, hi), n)

        x_lo, x_hi = span(xs, w, size[0], cols)
        y_lo, y_hi = span(ys, h, size[1], rows)
        return y_lo[:, None], y_hi[:, None], x_lo[None, :], x_hi[None, :]

    def blocked_map(self, spans: tuple) -> np.ndarray:
        """blocked() of every square at once."""
        cols, rows = OBSTRUCTION_GRID
        top, bottom, left, right = spans
        sums = np.zeros((rows + 1, cols + 1), np.int64)
        sums[1:, 1:] = (self.heat >= OBSTRUCTION_HEAT).cumsum(axis=0).cumsum(axis=1)
        hot = sums[bottom, right] - sums[top, right] - sums[bottom, left] + sums[top, left]
        area = (bottom - top) * (right - left)
        return (area > 0) & (hot / np.maximum(area, 1) >= 0.6)

    def blocked(self, rect, size) -> bool:
        ys, xs = self._slice(rect, size)
        area = self.heat[ys, xs]
        return bool(area.size) and float((area >= OBSTRUCTION_HEAT).mean()) >= 0.6


@dataclass(frozen=True)
class RackPlace:
    """Where the rack lies in a picture of this size, and where the board was then."""

    size: tuple[int, int]
    grid: Grid
    xs: tuple[float, ...]  # the middles of its tiles
    y: float
    side: float
    height: float
    held: tuple[float, ...] = ()  # the places that have a tile now, also if something hides it
    under: tuple[int, ...] | None = None  # the color between them
    # how each of its tiles looked when it was whole, with its left and top side
    faces: tuple[tuple[int, int, np.ndarray], ...] = field(default=(), compare=False)

    @cached_property
    def step(self) -> float:
        """From one place to the next, or 0 if only one tile was there."""
        return step_of(self.xs, self.side)

    def in_step(self) -> bool:
        """The tiles are as far apart as the squares: this can be a word on the board."""
        return abs(self.step - self.grid.pitch_x) < 0.03 * self.step

    def band(self, tiles: int) -> tuple[int, int, int, int]:
        """The part of the picture that a rack of so many tiles can take."""
        wide = (tiles - 1) * (self.step or RACK_STEP * self.side) + self.side
        return (
            max(0, round(max(self.xs) - wide)),
            max(0, round(self.y - self.side)),
            min(self.size[0], round(min(self.xs) + wide)),
            min(self.size[1], round(self.y + self.side)),
        )

    def beside(self, grid: Grid) -> RackPlace:
        """The place if the whole game moved or changed its size, and the board now lies here."""
        was, f = self.grid, grid.pitch_x / self.grid.pitch_x
        xs, held = (tuple(grid.x0 + (x - was.x0) * f for x in at) for at in (self.xs, self.held))
        y, side, height = grid.y0 + (self.y - was.y0) * f, self.side * f, self.height * f
        faces = self._faces_at(xs[0] - self.xs[0], y - self.y) if abs(side - self.side) < 1 else ()
        return replace(
            self, grid=grid, xs=xs, y=y, side=side, height=height, held=held, faces=faces
        )

    def _faces_at(self, dx: float, dy: float) -> tuple[tuple[int, int, np.ndarray], ...]:
        dx, dy = round(dx), round(dy)
        return tuple((x + dx, y + dy, face) for x, y, face in self.faces)

    def with_faces(self, tiles: list[Blob], img: np.ndarray) -> RackPlace:
        """The place with the looks of these whole tiles."""
        new, near = [], 0.5 * (self.step or self.side)
        for x, y, w, h in (b.rect for b in tiles):
            u, v = max(0, x - 2), max(0, y - 2)
            new.append((u, v, img[v : y + h + 2, u : x + w + 2].copy()))
        old = (at for at in self.faces if all(abs(at[0] - x) > near for x, *_ in new))
        return replace(self, faces=(*new, *old))

    def shown(self, img: np.ndarray, slack: int = 0) -> float:
        """How much of the lines of one of its tiles, its outline and its letter, is still here,
        or up to slack pixels beside it. A cover takes some of them. Another thing of the same
        color has its lines elsewhere."""
        best = 0.0
        for x, y, face in self.faces:
            h, w = face.shape[:2]
            lines = [
                cv2.absdiff(face[a:, b:], face[: h - a, : w - b]).max(axis=2) > LINE
                for a, b in ((0, 1), (1, 0))
            ]
            total = max(1, sum(map(np.count_nonzero, lines)))
            for dx, dy in np.ndindex(2 * slack + 1, 2 * slack + 1):
                u, v = x + dx - slack, y + dy - slack
                now = img[max(0, v) : max(0, v + h), max(0, u) : max(0, u + w)]
                if now.shape != face.shape:
                    continue
                same = cv2.absdiff(face, now).max(axis=2) <= SAME_PIXEL
                here = (
                    np.count_nonzero(lines[0] & same[:, 1:] & same[:, :-1]) / total,
                    np.count_nonzero(lines[1] & same[1:] & same[:-1]) / total,
                )
                if min(here) >= LINES_ACROSS:  # the side of a played tile can lie on that of this
                    best = max(best, sum(here))
        return best

    def apart(self, other: RackPlace) -> float:
        """How far one place lies from the other, in tiles."""
        ends = ((min(at.xs), max(at.xs), at.y, at.side) for at in (self, other))
        return max(abs(a - b) for a, b in zip(*ends, strict=True)) / self.side

    def off(self, b: Blob) -> tuple[float, float]:
        """From the nearest place of a tile to this shape."""
        x, y = b.rect[0] + b.rect[2] / 2, b.rect[1] + b.rect[3] / 2
        first = min(self.xs)
        if step := self.step:
            x -= step * round((x - first) / step)
        return x - first, y - self.y

    def holds(self, b: Blob) -> bool:
        return max(map(abs, self.off(b))) < RACK_EXACT * self.side

    def has(self, b: Blob) -> bool:
        return self.holds(b) and _fits(b, self.side)

    def is_level(self, b: Blob) -> bool:
        """One place does not tell where the others are, but their tiles have just its size."""
        level = abs(self.off(b)[1]) < RACK_EXACT * self.side
        return not self.step and level and _same((b.rect[2] + b.rect[3]) / 2, self.side)

    def crosses(self, b: Blob) -> bool:
        """This shape is as high as the row, or a part of it."""
        return abs(b.rect[1] + b.rect[3] / 2 - self.y) < 0.5 * self.height

    def suits(self, b: Blob) -> bool:
        """A tile of just this size, or one in this row that the pointer makes larger."""
        level = abs(self.off(b)[1]) < RACK_LEVEL * self.side
        return _same((b.rect[2] + b.rect[3]) / 2, self.side) or (level and _fits(b, self.side))

    def reaches(self, b: Blob, tiles: int) -> bool:
        """This shape and the known places are in one rack of so many tiles."""
        xs = (*self.xs, b.rect[0] + b.rect[2] / 2)
        return max(xs) - min(xs) < (tiles - 0.5) * (self.step or RACK_STEP * self.side)

    def settled(self, blobs: list[Blob]) -> RackPlace:
        """The place as these tiles show it: a grid is less exact far from the board. Three tiles
        that are off by the same way show it too. Tiles on the board have another step."""
        offs = [self.off(b) for b in blobs]
        near = [at for at in offs if max(map(abs, at)) < RACK_OFF * self.side]
        some = ([x for x in near if math.dist(at, x) < SAME_PLACE * self.side] for at in near)
        same = max(some, key=len, default=[])
        if len(same) < RACK_ROW or self.in_step():
            same = [at for at, b in zip(offs, blobs, strict=True) if self.holds(b)] or [(0, 0)]
        dx, dy = np.median(same, axis=0)
        xs, held = (tuple(x + dx for x in at) for at in (self.xs, self.held))
        faces = self._faces_at(dx, dy)
        return replace(self, xs=xs, y=self.y + dy, held=held, faces=faces)


class ViewReader:
    """Locates the board each time it moves and reads every visible square."""

    tracks_view = True

    def __init__(self, calibration: Calibration, profile: Profile):
        self.cal = calibration
        self.profile = profile
        self.rec = Recognizer(calibration, profile)
        self.rec.use_priors = True
        self.expected = _expected_lab(profile)
        self.keys = self.rec._keys
        self.view: BoardView | None = None
        self._place: Grid | None = None  # where the board was last, also in another game
        self._confirmed_place: Grid | None = None  # and where it was in the last confirmed look
        app = profile.appearance
        rack_bgr = app.rack_tile if app and app.rack_tile else None
        self.rack_lab = (
            to_lab(np.array(rack_bgr, np.uint8).reshape(1, 1, 3)).reshape(3)
            if rack_bgr
            else calibration.rack_proto.mean[:3]
        )
        self.locates = 0
        self.obstructions = ObstructionMap()
        self._skipped: dict[int, np.ndarray] = {}  # the squares that the last look did not read
        self.unchecked = False  # there are some
        self.sanitized = self.cal.sanitize()
        self._extent_at = 0.0
        self.hint = BoardHint()
        self.starts = {tuple(sq) for sq in profile.start_squares}
        self._signs: dict[tuple[int, int], np.ndarray] = {}
        self._seen_signs: dict[tuple[int, int], np.ndarray] = {}  # in the last look
        # with a repeating pattern, a view can be placed one period off: the star shows it
        down, across = profile.period or (profile.height, profile.width)
        self.star_squares = {
            (r, c)
            for r0, c0 in self.starts
            for r in range(r0 % down, profile.height, down)
            for c in range(c0 % across, profile.width, across)
        }
        self._cache: dict[int, tuple] = {}
        self._rack_place: RackPlace | None = None
        self._rack_empty = False  # at the last look for it there
        self._rack_count = 0
        self._rack_locates = -1
        self._rack_side: tuple[int, float] | None = None  # height of the frame, size of a tile
        self._rack_row: RackPlace | None = None  # all its places that were seen
        self._rack_before: list[RackPlace] = []  # and where it was in other sizes
        self._rack_seen: tuple = (0, 0), []  # the size of the picture, and its whole tiles
        self._rack_corner = 0.0, 0.0  # the side of a whole tile, and how far its corners are open
        self._rack_ends: tuple[float, float] | None = None  # of what lies behind its first tile
        self._rack_step = 0.0  # from one of its places to the next, in sides of a tile
        self._blob_memo: dict = {}
        self._rings: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._anchors: dict[tuple[int, int], np.ndarray] = {}  # empty squares when it was found
        self._cache_rev: tuple | None = None
        self.values = ValueVotes()
        self.stamp_memory: dict[tuple[int, int, str], int] = {}
        self.unconfirmed: set[tuple[int, int, str]] = set()  # numbers since the last confirmed look
        self.known_values: dict[str, int] = dict(profile.letter_values)
        self.answers = 0  # how often board_fixes changed
        # the profile can give the board another size than it had when the calibration was saved
        self.board_fixes = {
            (r, c): fixes
            for (r, c), fixes in self.board_fixes.items()
            if 0 <= r < profile.height and 0 <= c < profile.width
        }
        # what the player said a rack tile shows, kept with the glyph it was said of
        self.rack_fixes: list[tuple[np.ndarray, str]] = []
        self.rack_memory: list[tuple[np.ndarray, str]] = []

    @property
    def board_fixes(self) -> dict[tuple[int, int], list[tuple[np.ndarray, str | None, bool]]]:
        """What the player said a square shows, kept with the glyph it was said of. The
        calibration has them, so they are there after a restart too."""
        return self.cal.board_fixes

    @board_fixes.setter
    def board_fixes(self, fixes: dict) -> None:
        self.cal.board_fixes = fixes

    def _ring_colors(self, img: np.ndarray, grid: Grid, cells: list[tuple[int, int]]):
        """Ring colors of cells; a square that looks as it did at the last call keeps its color."""
        kept: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        rings = [None] * len(cells)
        crops, missing = [], []
        for i, (r, c) in enumerate(cells):
            cell = crop(img, grid.cell_rect(r, c))
            seen = self._rings.get((r, c))
            if seen is not None and seen[0].shape == cell.shape and np.array_equal(seen[0], cell):
                rings[i] = seen[1]
                kept[(r, c)] = seen
            else:
                crops.append(cell)
                missing.append(i)
        if missing:
            measured = ring_colors(crops)
            for k, i in enumerate(missing):
                rings[i] = measured[k].copy()
                kept[cells[i]] = (crops[k].copy(), rings[i])
        self._rings = kept
        return rings

    def _still_aligned(self, img: np.ndarray, view: BoardView) -> bool:
        if (img.shape[1], img.shape[0]) != getattr(self, "_size", None):
            return False
        bare = view.visible.copy()
        for square in self.hint.tiles:  # a tile hides the color of its square
            bare[square] = False
        rows, cols = np.nonzero(bare)
        if len(rows) < 8:
            return False
        rng = np.random.default_rng(len(rows))
        pick = rng.choice(len(rows), size=min(60, len(rows)), replace=False)
        cells = [(int(rows[i]), int(cols[i])) for i in pick]
        rings = self._ring_colors(img, view.grid, cells)
        shown = []
        premium_seen = premium_ok = 0
        for (r, c), ring in zip(cells, rings, strict=True):
            ok = float(np.linalg.norm(ring - self.expected[r, c])) < RING_OK
            if ok:
                shown.append((r, c))
            if self.profile.premium_at(r, c) is not None:
                premium_seen += 1
                premium_ok += ok
        if len(shown) < 0.45 * len(pick) or (premium_seen >= 3 and premium_ok < 0.6 * premium_seen):
            return False
        # a small movement leaves most squares their color, but moves the lines in all of them
        now = {square: self._rings[square][0] for square in shown}
        same = [_same_lines(self._anchors[sq], now[sq]) for sq in shown if sq in self._anchors]
        if 2 * sum(same) < len(same):
            return False
        self._anchors = now | self._anchors
        return True

    def _refresh_extent(self, img: np.ndarray) -> None:
        """The board grows as words near its edge: measure its edges again now and then."""
        now = time.monotonic()
        if now - self._extent_at < EXTENT_EVERY:
            return
        self._extent_at = now
        view = self.view
        measured = measure_extent(img, self.profile, view)
        if measured != (view.extent, view.span, view.canvas):
            self.view = with_extent(view, measured, self.profile)

    def is_aligned(self, img: np.ndarray) -> bool:
        """Cheap check that the last located board is still where it was in this frame."""
        return self.view is not None and self._still_aligned(img, self.view)

    def locate(self, img: np.ndarray) -> BoardView:
        if self.view is not None and self._still_aligned(img, self.view):
            self._refresh_extent(img)
            return self.view
        before = self.view
        view = locate_board(img, self.profile, hint=replace(self.hint, grid=self._place))
        if before is not None and view.stayed:  # a window hid too much of it
            measured = view.extent, view.span, view.canvas
            view = replace(view, extent=before.extent, seen=before.seen)
            view = with_extent(view, measured, self.profile)
        self.view, self._place = view, view.grid
        self._extent_at = time.monotonic()
        self._size = (img.shape[1], img.shape[0])
        self._anchors = {}
        self._still_aligned(img, view)  # keeps what the squares show now
        self.locates += 1
        return self.view

    def _learn_new_colors(self) -> bool:
        """A background shared by several squares that each show a point value and a clearly
        matching letter is a tile color (a highlight, or plain tiles not seen at calibration).
        Panels and popups do not line up with squares that way."""
        learned = False
        found = self._new_colors
        for _, _, col in found:
            support = sum(
                1 for _, _, o in found if float(np.linalg.norm(o - col)) < TILE_BACKGROUND
            )
            if support >= NEW_COLOR_SUPPORT and not any(
                float(np.linalg.norm(col - t)) < TILE_BACKGROUND for t in self.cal.tile_backgrounds
            ):
                self.cal.add_tile_background(col)
                learned = True
        return learned

    def _rack_look(self, feat: np.ndarray) -> bool:
        return float(np.linalg.norm(feat[:3] - self.rack_lab[:3])) < TILE_BACKGROUND

    def _tile_background(self, feat: np.ndarray) -> bool:
        return any(
            float(np.linalg.norm(feat[:3] - t)) < TILE_BACKGROUND for t in self.cal.tile_backgrounds
        )

    def _blank_decision(self, glyph, background) -> tuple[bool, bool, str]:
        # normal letters are black or white, so their ink mixes that and the tile; a blank drawn
        # in a color of its own lies off both lines
        if min(off_line(glyph.ink, end, background) for end in (_BLACK, _WHITE)) > BLANK_LETTER:
            return True, False, ""
        if glyph.value_mark and glyph.value_ink is not None:
            # a normal value is gray or drawn in the letter's color, and small digits mix with
            # the tile's color; a blank's mark has a color that no such mix gives. The learned
            # blank mark color only confirms, since the background tints it.
            mark = glyph.value_ink
            gray = off_line(mark * _COLOR_ONLY, _BLACK, background * _COLOR_ONLY)
            off = off_line(mark, glyph.ink, background)
            digit = one_digit(glyph.value_mask)
            if off <= BLANK_OFF_LINE or gray <= (BLANK_GRAY if digit else BLANK_OFF_LINE):
                return False, False, ""
            off = min(gray, off)
            known = self.cal.blank_value_ink
            sure = known is not None and float(np.linalg.norm(mark - known)) < BLANK_MARK
            sure = sure or (off >= BLANK_COLOR and digit)
            if sure and not glyph.value_covered:
                return True, False, ""
            return True, True, "possible blank"
        if self.cal.values_expected:
            return True, True, "possible blank"
        return False, False, ""

    def read(self, img: np.ndarray) -> Reading:
        t0 = time.perf_counter()
        try:
            view = self.locate(img)
        except BoardNotFound as exc:
            self.view, self.unchecked = None, False
            rows, cols = self.profile.height, self.profile.width
            empty_cells = [[CellRead(state=UNSEEN) for _ in range(cols)] for _ in range(rows)]
            reading = Reading(empty_cells, [], self.cal.grid, False, time.perf_counter() - t0)
            reading.warnings = [str(exc)]
            return reading
        grid = view.grid
        rack = self._read_rack(img, view)
        rack_glyphs, rack_covered = self.last_rack_glyphs, self.last_rack_covered
        board_img, board_grid = work_frame(img, grid)
        rows, cols = self.profile.height, self.profile.width
        rects = [t.rect for t in rack if t.rect is not None]
        covered = _covered_by(img, grid, rows, cols, rects, self.profile.rack_size)
        feats = np.zeros((rows, cols, 6), np.float32)
        crops: list = [None] * (rows * cols)
        self._new_colors: list[tuple[int, int, np.ndarray]] = []
        rev = self._revision()
        if rev != self._cache_rev:
            self._cache, self._cache_rev = {}, rev
        fresh: dict[int, tuple] = {}
        frame_size = (img.shape[1], img.shape[0])
        guard = self.obstructions
        guard.decay()
        watching = guard.active()
        unseen = CellRead(state=UNSEEN)
        cells = [[_copy(unseen) for _ in range(cols)] for _ in range(rows)]
        fxs, fys, fw, fh = grid.axes()
        bxs, bys, bw, bh = board_grid.axes()
        board_h, board_w = board_img.shape[:2]
        edge = margin_of(bw)
        spans = guard.spans(fxs, fys, fw, fh, frame_size)
        blocked = guard.blocked_map(spans) if watching else None
        skipped: dict[int, np.ndarray] = {}
        live_rows, live_cols = np.nonzero(view.visible & ~covered)
        for r, c in zip(live_rows.tolist(), live_cols.tolist(), strict=True):
            key = r * cols + c
            frame_rect = (fxs[c], fys[r], fw, fh)
            x, y = bxs[c], bys[r]
            if x >= 0 and y >= 0 and x + bw <= board_w and y + bh <= board_h:
                raw = board_img[y : y + bh, x : x + bw]
            else:
                raw = crop(board_img, (x, y, bw, bh))
            hidden = watching and blocked[r, c]
            hit = self._cache.get(key)
            around = None
            if hit is not None and hit[4] is not None:
                m = (hit[4].shape[1] - bw) // 2
                around = crop(board_img, (x - m, y - m, bw + 2 * m, bh + 2 * m))
            if (
                hit is not None
                and hit[0].shape == raw.shape
                and np.array_equal(hit[0], raw)
                and (around is None or np.array_equal(hit[4], around))
            ):
                # the square shows exactly what it showed when it was last read
                raw, feat, crop_, cell, _ = hit
                cell = _copy(cell)
            else:
                before = self._skipped.get(key) if hit is None else hit[0]
                raw = raw.copy()
                if hidden and (before is None or not _same_picture(before, raw)):
                    # what moves there is not the board; the next look reads what stays
                    cells[r][c] = CellRead(state=UNSEEN, foreign=True)
                    skipped[key] = raw
                    continue
                feat, crop_ = cell_sample(board_img, board_grid, r, c)
                cell = self._read_cell(r, c, feat, crop_)
                if (
                    self.cal.no_tiles
                    and (cell.uncertain or cell.under)
                    and self._same_sign(img, grid, r, c)
                ):
                    cell = CellRead(no_tile=True)
                around = None
                if cell.letter or (cell == CellRead() and self._off_color(r, c, feat)):
                    rect, m = (x, y, bw, bh), edge
                    over = lies_across(board_img, rect, least_across(cell))
                    if over is not None and cell.letter:
                        m = reach_of(bw)
                        over = None if is_whole(board_img, rect) else over
                    if cell.letter and self._in_hand(board_img, rect, self.expected[r, c]):
                        m = reach_of(bw)
                        cell, over = CellRead(state=UNSEEN, under=True), None
                    around = crop(board_img, (x - m, y - m, bw + 2 * m, bh + 2 * m)).copy()
                    cell = self._covered(cell, r, c, feat, over)
                if (
                    cell.letter
                    and not cell.blank
                    and not cell.uncertain
                    and cell.letter_score >= STAMP_LETTER_MIN
                ):
                    number = self._stamp(img, grid, r, c, cell.letter)
                    # a tile still showing its own value needs no stamp
                    cell.own_value = number == self.known_values.get(cell.letter, 0)
                    cell.value = None if cell.own_value else number
            feats[r, c] = feat
            crops[key] = crop_
            fresh[key] = (raw, feat, crop_, _copy(cell), around)
            if cell.foreign and not hidden:
                guard.mark(frame_rect, frame_size)
                watching = guard.active()
                blocked = guard.blocked_map(spans) if watching else None
            cells[r][c] = cell
        self._cache, self._skipped, self.unchecked = fresh, skipped, bool(skipped)
        if any(_gone(cells[r][c], letter) for r, c, letter in self.unconfirmed):
            # those looks showed another board: the next look reads the numbers afresh
            for square in self.unconfirmed:
                self.stamp_memory.pop(square, None)
            self.unconfirmed.clear()
            self._cache = {}
        self._mark_panels(cells, feats, fresh)
        self._mark_own(cells, board_img, board_grid)
        if self._learn_new_colors():
            # read again the squares whose tile color was not known
            for r in range(rows):
                for c in range(cols):
                    if cells[r][c].reason == NEW_COLOR:
                        cells[r][c] = self._read_cell(r, c, feats[r, c], crops[r * cols + c])
        seen = {(r, c) for r, c in self.starts if view.visible[r, c] and not covered[r, c]}
        seen = {(r, c) for r, c in seen if self._own_color(r, c, feats[r, c])}
        whole = len(rack) == self.profile.rack_size
        self._seen_signs = open_starts(cells, crops, seen, whole, self._signs)
        reading = Reading(cells, rack, grid, True, time.perf_counter() - t0, [])
        self._mark_start(reading, view, covered)
        reading.features = feats
        reading.crops = [NO_CROP if x is None else x for x in crops]
        reading.view = view
        reading.rack_glyphs = rack_glyphs
        reading.rack_covered = rack_covered
        reading.base_values = self.known_values
        reading.bounds = view.extent
        self._remember_tiles(reading)
        self._vote_values(img, reading, grid)
        return reading

    def laid(self, img: np.ndarray, reading: Reading, squares) -> dict[tuple[int, int], str]:
        """Which of these squares show a tile in the look of the rack: one that the player laid
        in this turn, or one in the player's hand. BLANK stands for a tile without a letter, and
        "" for a letter that is not sure.

        read() leaves such a tile out, because the game's buttons look the same."""
        found = {}
        for r, c in squares:
            x, y, w, h = reading.grid.cell_rect(r, c)
            side = round(LAID_PART * w)
            part = crop(img, (x + (w - side) // 2, y + (h - side) // 2, side, side))
            part = to_lab(cv2.resize(part, (PATCH, PATCH), interpolation=cv2.INTER_AREA))
            tile = lab_distance(part, self.rack_lab)
            empty = lab_distance(part, self.expected[r, c])
            near = (tile < 0.6 * empty) & (tile < LAID_COLOR)
            open_ = (empty < 0.6 * tile) & (empty < EMPTY_COLOR)
            if near.mean() < LAID_LEAST or near.sum() <= open_.sum():
                continue
            # it lies a little higher than its square
            tile = crop(img, (x, y - round(LAID_RAISED * h), w, h))
            tile = cv2.resize(tile, (CROP, CROP), interpolation=cv2.INTER_AREA)
            glyph = extract_glyph(tile, np.median(part[near], axis=0), retry=True)
            if glyph is None or glyph.ink_fraction < NO_INK:
                found[(r, c)] = BLANK
                continue
            letter, s1, s2, _, same = self.rec.match(glyph, "rack")
            sure = self.rec.surely(glyph.vec, "rack", letter, s1, s2, same)
            found[(r, c)] = letter if sure else ""
        return found

    def keep_rack(self, reading: Reading | None, size: tuple[int, int] = (0, 0)) -> None:
        """Until keep_rack(None), look for the rack only at its place in this reading of a picture
        of this size, or where that place is after the game moved. When few tiles are left in it,
        a row of tiles on the board could count as the rack, and a tile behind a gap could be left
        out."""
        self._rack_empty = False
        if reading is None:
            self._rack_place = None
        elif reading.rack:
            self._rack_place = _place_of([t.rect for t in reading.rack], size, reading.grid)
            row = self._rack_row
            if row is not None and row.size == size and all(map(row.has, reading.rack)):
                self._rack_place = row  # it also knows the places of tiles that are out of it

    def strays(self, img: np.ndarray, reading: Reading) -> list[tuple[int, int]]:
        """Squares with a tile that the player laid in this turn. The game's buttons have the same
        color, but they do not end at the lines of the board."""
        if len(reading.rack) >= self.profile.rack_size:
            return []
        open_, grid = [], reading.grid
        under_rack = _covered_by(
            img, grid, grid.rows, grid.cols, [t.rect for t in reading.rack], self.profile.rack_size
        )
        for r, c in np.argwhere(reading.view.visible & ~under_rack).tolist():
            cell = reading.cells[r][c]
            if cell.state == UNSEEN or cell.uncertain:
                open_.append((r, c))
        found = self.laid(img, reading, open_)
        if not found:
            return []
        radius = max(18.0, self.cal.rack_proto.radius * 3)
        near = (lab_distance(to_lab(img), self.rack_lab) < radius).astype(np.uint8)
        near = cv2.morphologyEx(near, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=4)

        def fits(square) -> bool:
            x, y, w, h = grid.cell_rect(*square)
            inside = labels[y : y + h, x : x + w]
            shape = np.bincount(inside[inside > 0], minlength=1).argmax()
            left, top, wide, high = stats[shape, :4]
            sides = (
                (left - grid.x0) / grid.pitch_x,
                (left + wide - grid.x0) / grid.pitch_x,
                (top - grid.y0) / grid.pitch_y + LAID_RAISED,
                (top + high - grid.y0) / grid.pitch_y + LAID_RAISED,
            )
            # a label of a button is no letter, and a button is wider than one square
            tile = found[square] or max(wide / grid.pitch_x, high / grid.pitch_y) < 1.15
            return shape > 0 and tile and all(abs(side - round(side)) < 0.15 for side in sides)

        found = [square for square in found if fits(square)]
        # with more than the rack misses, played tiles of this game look the same
        return found if len(found) <= self.profile.rack_size - len(reading.rack) else []

    def _mark_panels(self, cells, feats: np.ndarray, pictures: dict[int, tuple]) -> None:
        """A panel can have nearly the color of an empty square. It hides the grid lines too,
        and the squares beside it show the right color."""
        off = np.linalg.norm(feats[:, :, :3] - self.expected, axis=2)
        odd = (off > PANEL_COLOR) & (off < RING_OK)
        if not odd.any() or (off <= PANEL_COLOR).sum() < odd.sum():
            return
        for r, c in np.argwhere(odd).tolist():
            if cells[r][c] == CellRead() and _without_line(pictures[r * off.shape[1] + c][0]):
                cells[r][c] = CellRead(state=UNSEEN)

    @staticmethod
    def _in_hand(img: np.ndarray, rect: tuple[int, int, int, int], empty: np.ndarray) -> bool:
        """The tile is smaller than the square, and the empty square shows beside it. A laid tile
        can have a wide border, which fills the square."""
        shape = shape_on(img, rect)
        if shape is None or min(shape[1]) < IN_HAND[0] or max(shape[1]) >= IN_HAND[1]:
            return False
        return bool((lab_distance(to_lab(crop(img, rect)), empty) < EMPTY_COLOR).mean() > BESIDE)

    def _mark_own(self, cells, img: np.ndarray, grid: Grid) -> None:
        """What lies over a square can look like a tile of the rack. The game's buttons have that
        color too, but another size. A sign over a played tile hides a part of it."""
        for r, row in enumerate(cells):
            for c, cell in enumerate(row):
                if not cell.under:
                    continue
                rect, empty = grid.cell_rect(r, c), self.expected[r, c]
                shape = shape_on(img, rect)
                if shape is not None:
                    color, sides, box = shape
                    off = float(np.linalg.norm(color - self.rack_lab[:3]))
                    near = off < min(OWN_COLOR, float(np.linalg.norm(color - empty)))
                    laid = min(sides) > IN_HAND[0] and max(sides) < ONE_TILE
                    laid = laid and (fill_of(box) >= WHOLE or is_even(box))
                    cell.own_look = near and (laid or self._in_hand(img, rect, empty))

    def _remember_tiles(self, reading: Reading) -> None:
        """Where tiles were last seen, so a later view of a repeating board lines up with them."""
        tiles = frozenset(
            (r, c)
            for r, row in enumerate(reading.cells)
            for c, cell in enumerate(row)
            if cell.letter and cell.state in (COMMITTED, RECENT) and not cell.uncertain
        )
        if tiles or reading.start_open:
            self.hint = BoardHint(tiles)

    def _mark_start(self, reading: Reading, view: BoardView, covered: np.ndarray) -> None:
        """The purple star on an empty start square means nobody has played yet, so the board
        has no played tiles. Anything tile-like elsewhere is a tile being placed, not a played
        one."""
        seen = [(r, c) for r, c in self.starts if view.visible[r, c] and not covered[r, c]]
        if not any(reading.cells[r][c].star for r, c in seen):
            if any(reading.cells[r][c].star for r, c in self.star_squares) and not any(
                cell.letter and not cell.uncertain for row in reading.cells for cell in row
            ):
                # the tiles of another game put the view one period off: find the board again
                self.hint, self.view, self._place = BoardHint(), None, None
            return
        if any(reading.cells[r][c].letter or reading.cells[r][c].state for r, c in seen):
            return
        reading.start_open = reading.star_seen = True
        for r, row in enumerate(reading.cells):
            for c, cell in enumerate(row):
                if cell.letter and cell.state in (COMMITTED, RECENT):
                    reading.cells[r][c] = replace(cell, state=TENTATIVE, value=None)

    def _stamp(self, img: np.ndarray, grid: Grid, r: int, c: int, letter: str) -> int | None:
        """The number on a played tile: its value with the premiums it was played on, which
        is what the game counts whenever the tile is used again."""
        base = self.known_values.get(letter, 0)
        # a number only a few pixels tall is not worth reading; use what was seen before
        value, tile = None, (r, c, letter)
        if grid.pitch_x >= MIN_STAMP_PITCH:
            value = sure_value(img, grid.cell_rect(r, c), MAX_STAMP, base)
        if value is None:
            return self.stamp_memory.get(tile)
        if self.stamp_memory.get(tile) != value:
            self.stamp_memory[tile] = value
            self.unconfirmed.add(tile)
        return value

    def _revision(self) -> tuple:
        """Changes whenever what was learned could change how a square reads."""
        cal = self.cal
        return (
            sum(len(v) for v in cal.templates.values()),
            sum(len(v) for v in cal.rack_templates.values()),
            len(cal.tile_backgrounds),
            sum(len(v) for v in cal.empty_glyphs.values()),
            self.answers,
            cal.blank_value_ink is None,
            cal.label_ink is None,
        )

    def _vote_values(self, img: np.ndarray, reading: Reading, grid: Grid) -> None:
        """Read the values printed on rack tiles; board tiles show premium-adjusted numbers."""
        trusted = self.values.trusted()
        for tile in reading.rack:
            letter = tile.letter
            if tile.uncertain or tile.blank or not letter or letter in trusted:
                continue
            value = sure_value(img, tile.rect, MAX_VALUE)
            if value is not None:
                self.values.add(letter, value)

    def _own_color(self, r: int, c: int, feat: np.ndarray) -> bool:
        """The square shows its own color: empty, or a tile that takes the square's color."""
        return float(np.linalg.norm(feat[:3] - self.expected[r, c])) < RING_OK

    def _off_color(self, r: int, c: int, feat: np.ndarray) -> bool:
        """Near the color of an empty square, but not that color: it can be a popup's."""
        return float(np.linalg.norm(feat[:3] - self.expected[r, c])) >= SAME_SURFACE

    def _outline(self, r: int, c: int, feat, crop_, lab=None):
        """The letter on a square, found the same way for reading and for learning."""
        own = self._own_color(r, c, feat)
        label = own and _has_label(self.keys[r][c])
        return extract_glyph(crop_, feat, retry=not own, lab=lab, label=label)

    def _look(self, r: int, c: int, feat: np.ndarray, glyph) -> tuple[NoTile, tuple[float, float]]:
        """What lies on a square, and the size of a square as shares of the frame."""
        grid, (w, h) = self.view.grid, self._size
        x, y = grid.cell_center(r, c)
        look = NoTile.of(glyph, feat, self._own_color(r, c, feat), (r, c), (x / w, y / h))
        return look, (grid.pitch_x / w, grid.pitch_y / h)

    def _same_sign(self, img, grid, r, c):
        """After a pan the grid can shift a few pixels. Check the sign at its saved centre."""
        x, y = grid.cell_center(r, c)
        for seen in self.cal.no_tiles:
            if seen.square != (r, c) or seen.vec is None:
                continue
            dx = seen.spot[0] * img.shape[1] - x
            dy = seen.spot[1] * img.shape[0] - y
            if max(abs(dx), abs(dy)) > margin_of(grid.pitch_x):
                continue
            aligned = replace(grid, x0=grid.x0 + dx, y0=grid.y0 + dy)
            feat, part = cell_sample(img, aligned, r, c)
            glyph = self._outline(r, c, feat, part)
            if glyph is not None and seen.shows(self._look(r, c, feat, glyph)[0]):
                return True
        return False

    def _read_cell(self, r: int, c: int, feat: np.ndarray, crop_: np.ndarray) -> CellRead:
        ring_ok = self._own_color(r, c, feat)
        if not ring_ok and not tile_like(feat[:3]):
            # dark: Discord's dark theme, another window, the letterbox. Never a tile's color,
            # whatever is written on it.
            return CellRead(state=UNSEEN, foreign=True)
        if ring_ok and (r, c) in self.star_squares and has_star(crop_):
            # the square still has its own color and shows violet: the spinning star that
            # marks where the first word goes, never a letter
            return CellRead(star=True)
        if ring_ok and _flat(crop_):
            return CellRead()
        lab = to_lab(crop_)
        if _corner_covered(crop_, feat, lab):
            return CellRead(state=UNSEEN, under=True)
        glyph = self._outline(r, c, feat, crop_, lab)
        key = self.keys[r][c]
        if glyph is None or glyph.ink_fraction < NO_INK:
            return CellRead() if ring_ok else CellRead(state=UNSEEN, under=True)
        letter, s1, s2, cands, same = self.rec.match(glyph, "board")
        for vec, fixed, blank in reversed(self.board_fixes.get((r, c), ())):
            like = float(vec @ glyph.vec)
            if like > FIX_MATCH and (like >= s1 or fixed == letter):
                return CellRead(fixed, blank, COMMITTED, letter_score=1.0) if fixed else CellRead()
        if self.cal.no_tiles:
            clear = self.rec.surely(glyph.vec, "board", letter, s1, s2, same)
            clear = clear and not self._blank_decision(glyph, feat[:3])[1]
            look, size = self._look(r, c, feat, glyph)
            seen = self.cal.no_tile(look, s1 if clear else None, size)
            if seen is not None:
                return left_out(seen, look)
        contrast = float(np.linalg.norm(glyph.ink - feat[:3]))
        label_score = max(
            (float(t @ glyph.vec) for t in self.cal.empty_glyphs.get(key, ())), default=0.0
        )
        premium = self.profile.premium_at(r, c) is not None
        # tiles carry a point value and square labels do not; only an unmarked glyph that
        # clearly is a letter can be a tile here (a blank), and that is asked about
        label_ink = self.cal.label_ink
        unmarked = (
            premium
            and self.cal.values_expected
            and not glyph.value_mark
            and not glyph.touches_edge
            and (label_ink is None or float(np.linalg.norm(glyph.ink - label_ink)) < LABEL_INK)
        )
        label = (
            (label_score > LABEL_MATCH and (label_score >= s1 or not glyph.value_mark))
            or (
                ring_ok
                and premium
                and contrast < LABEL_CONTRAST
                and not (glyph.value_mark and self.cal.values_expected)
            )
            or (ring_ok and unmarked and s1 < UNMARKED_LETTER)
        )
        if label and ring_ok:
            return CellRead()
        if glyph.touches_edge:
            return CellRead(state=UNSEEN, under=True)
        if not ring_ok and self._rack_look(feat) and float(glyph.ink[0]) > LIGHT_INK:
            # a rack tile's color with its light lettering is a rack tile or a button in the
            # game's interface (PASS TURN), never a tile that has been played on the board
            return CellRead(state=UNSEEN, foreign=True, under=True)
        accepted = self.rec.surely(glyph.vec, "board", letter, s1, s2, same)
        blank, unsure, why = self._blank_decision(glyph, feat[:3])
        tile = CellRead(letter, blank, COMMITTED, True, "", s1, cands, blank_unsure=unsure)
        if not ring_ok and not self._tile_background(feat):
            # neither the square's color nor a known tile color: a tile in a new color (it
            # carries a point value) is asked about once; anything else covers the square
            if glyph.value_mark or not self.cal.values_expected:
                if accepted:
                    self._new_colors.append((r, c, feat[:3].copy()))
                tile.reason = NEW_COLOR
                return tile
            return CellRead(state=UNSEEN, under=True)
        if ring_ok and unmarked:
            tile.blank = tile.blank_unsure = True
            tile.reason = "square label or blank tile?"
            return tile
        if accepted:
            tile.uncertain, tile.only_blank, tile.reason = unsure, unsure, why
            if unsure and glyph.value_mark and glyph.value_ink is not None:
                tile.odd_value = one_digit(glyph.value_mask) and not glyph.value_covered
            return tile
        if contrast >= LETTER_CONTRAST:
            # a sign, and a tile can lie under it
            if ring_ok and not glyph.value_mark and not letter_like(glyph.vec, s1):
                return CellRead(state=UNSEEN, under=True)
            tile.reason = "letter is unclear"
            return tile
        return CellRead() if ring_ok else CellRead(state=UNSEEN, under=True)

    def _covered(self, cell: CellRead, r: int, c: int, feat: np.ndarray, over) -> CellRead:
        """A letter on something that lies over the board is no tile (a sign or an icon of the
        game), unless it is clear and has a value. A tile whose letter is hidden in part, or
        unclear beside that thing, is not read."""
        if over is None:
            return cell
        color, hides = over
        if is_clear(cell) and not hides:
            return cell
        if same_surface(color, feat):
            cell = CellRead(state=UNSEEN, foreign=True, under=True)
        elif hides or (cell.uncertain and not cell.only_blank):
            # a letter without a value in the color of its square is more likely no tile at all
            tile = not (self._own_color(r, c, feat) and cell.blank_unsure)
            cell = CellRead(state=UNSEEN, covered=tile, under=True)
        else:
            return cell
        self._new_colors = [new for new in self._new_colors if new[:2] != (r, c)]
        return cell

    def _find_rack(self, img: np.ndarray, view: BoardView | None, radius: float) -> list[Blob]:
        """Look near where the rack was last seen first; search the whole zone when it moved."""
        H, W = img.shape[:2]
        known = self._rack_side[1] if self._rack_side and self._rack_side[0] == H else None
        no_tile = self.rec.no_rack_tile if self.cal.no_tiles else None
        find = partial(
            find_rack,
            img,
            self.profile,
            self.rack_lab,
            radius,
            view=view,
            expected=self.expected,
            memo=self._blob_memo,
            known=known,
            no_tile=no_tile,
            places=self._places_before(view, (W, H)),
        )
        if self._rack_place is not None and self._rack_place.size == (W, H):
            blobs = self._find_kept_rack(find, view, no_tile)
            blobs = self._find_old_size(find, blobs, view, (W, H))
            self._rack_empty = not blobs
            return blobs
        row = self._rack_row
        if row is not None and row.size == (W, H) and self._rack_locates == self.locates:
            blobs = find(band=row.band(self.profile.rack_size))
            word = all(_on_board(b, view) for b in blobs)  # it can be one on the board
            if len(blobs) == self._rack_count and not word:
                return blobs
        blobs = find()
        if known and not blobs and self._rack_locates != self.locates:
            blobs = find(known=None)  # the game can have another size now
            self._rack_side = None if blobs else self._rack_side
        blobs = self._find_old_size(find, blobs, view, (W, H))
        if len(blobs) >= RACK_ROW:
            self._rack_side = H, float(np.median([b.rect[2] for b in blobs]))
        if blobs:
            self._rack_count, self._rack_locates = len(blobs), self.locates
        return blobs

    def _find_old_size(
        self, find, blobs: list[Blob], view: BoardView | None, size: tuple[int, int]
    ) -> list[Blob]:
        """The tiles at a place of the rack in a size that it had before, if these blobs are not
        the rack. They can be too small for the size that it had since then."""
        before = [place for place in self._rack_before if place.size == size]
        now = self._places_before(view, size)
        if not before or len(blobs) >= RACK_ROW or any(p.has(b) for p in now for b in blobs):
            return blobs
        if view is not None:
            before += [place.beside(view.grid) for place in before if place.grid != view.grid]

        def is_back(b: Blob) -> bool:
            side = sum(b.rect[2:]) / 2
            return any(_same(side, place.side) and place.has(b) for place in before)

        return [b for b in find(known=None, places=before) if is_back(b)] or blobs

    def _places_before(self, view: BoardView | None, size: tuple[int, int]) -> tuple:
        """Where the rack can be, if only the board or the whole game moved since the last look."""
        row = self._rack_row
        if row is None or view is None or row.size != size:
            return ()
        return row, row.beside(view.grid)

    def _find_kept_rack(self, find, view: BoardView | None, no_tile) -> list[Blob]:
        """The rack at its place. The player can pan and zoom the board under it, or move the
        window with both, and the tiles tell which it was. With none in sight both stay possible."""
        kept = self._rack_place

        def search(place: RackPlace, near=False) -> list[Blob]:
            band = place.band(self.profile.rack_size)

            def is_none(b: Blob, img: np.ndarray) -> bool:
                cut = b.rect[0] <= band[0] or b.rect[0] + b.rect[2] >= band[2]
                if cut or abs(place.off(b)[1]) > RACK_LEVEL * place.side:
                    return True
                if not near and _on_board(b, view) and not (place.holds(b) or place.is_level(b)):
                    return True
                return no_tile is not None and no_tile(b, img)

            return find(view=None, band=band, known=place.side, no_tile=is_none)

        def settled(place: RackPlace) -> RackPlace:
            blobs = search(place, near=True)
            if any(map(place.holds, blobs)):  # then a row on the board does not move the place
                blobs = [b for b in blobs if place.holds(b) or not _on_board(b, view)]
            return place.settled(blobs)

        moved = kept if view is None else kept.beside(view.grid)
        far = moved.apart(kept)
        if far < SAME_PLACE:
            return search(settled(kept))
        found = []
        for told in (replace(kept, grid=view.grid), moved):
            blobs = search(place := settled(told))
            held = [b for b in blobs if place.has(b)]
            own = sum(not _on_board(b, view) for b in held)
            off = math.hypot(place.xs[0] - told.xs[0], place.y - told.y)
            found.append(((own, len(held), -off), blobs, place))
        # after a move by about one step of the rack, only the distance tells them apart
        two = found[0][2].apart(found[1][2]) > 2 * RACK_OFF
        (own, held, _), blobs, place = max(found, key=lambda one: one[0] if two else one[0][:2])
        near = far < RACK_NEAR
        # what fills a square can be a played tile, and is one if the rack was empty before
        if own or (held and (near or not self._rack_empty)):
            self._rack_place = place.settled(blobs)
        if own or (held and not self._rack_empty) or near:
            return blobs

        def is_none(b: Blob, img: np.ndarray) -> bool:
            return _in_column(b, view.grid) or (no_tile is not None and no_tile(b, img))

        def full(blobs: list[Blob]) -> RackPlace | None:
            if len(blobs) == self.profile.rack_size:
                return _place_of([b.rect for b in blobs], kept.size, view.grid)
            return None

        # the game has a new layout, or both moved, each by its own way
        place = full(blobs := find(known=None))
        if place is None or place.in_step():
            place = full(blobs := find(view=None, known=moved.side, no_tile=is_none))
        self._rack_place = place or kept
        # one or two shapes show no new place of a rack that was empty
        return [] if self._rack_empty and len(blobs) < RACK_ROW else blobs

    def _read_rack(self, img: np.ndarray, view: BoardView | None = None) -> list[RackRead]:
        radius = max(18.0, self.cal.rack_proto.radius * 3)
        out = []
        self.last_rack_glyphs, self.last_rack_covered = [], 0
        blobs = self._find_rack(img, view, radius)
        side = np.median([s for b in blobs for s in b.rect[2:]]) if blobs else 0
        # one cover leaves a side of each tile as it was, so these sides show a smaller played tile
        least = PLAYED * np.median([max(b.rect[2:]) for b in blobs]) if blobs else 0
        found = [b for b in blobs if max(b.rect[2:]) >= least or not _on_board(b, view)]
        blobs = []
        whole = [(b, extract_glyph(b.crop, b.ring)) for b in self._whole_tiles(found, img)]
        letters = [b for b, g in whole if g is not None and g.ink_fraction >= 0.01]
        # a rack never has more blanks than the game
        many = len(whole) - len(letters) > max(2, self.profile.blanks)
        for b, glyph in whole:
            empty = glyph is None or glyph.ink_fraction < 0.01
            if empty and (many or _is_all_cover(b, letters)):
                continue
            blobs.append(b)
            self.last_rack_glyphs.append(None if glyph is None else glyph.vec)
            if empty:
                out.append(RackRead(None, True, rect=b.rect))
                continue
            letter, s1, s2, cands, same = self.rec.match(glyph, "rack")
            unsure = not self.rec.surely(glyph.vec, "rack", letter, s1, s2, same)
            if unsure:
                known, score = self._known_rack_tile(glyph.vec)
                if score > max(SAME_TILE, (s2 if letter == known else s1) + SAME_TILE_LEAD):
                    blank = known == BLANK
                    letter = None if blank else known
                    out.append(RackRead(letter, blank, False, "", b.rect, score, cands))
                    continue
            out.append(
                RackRead(
                    letter, False, unsure, "letter is unclear" if unsure else "", b.rect, s1, cands
                )
            )
        row = None if view is None else self._all_places(blobs, side, view, img)
        if row is not None and len(out) < self.profile.rack_size:
            self.last_rack_covered = self._tiles_in_part(img, out, row, radius)
        cut = []
        if len(blobs) < len(found) and not _is_word(found, view):
            cut = [b for b in found if not any(b is one for one in blobs)]
            cut = [b for b in cut if not self._at_sign(b.rect, img)]
            if self.last_rack_covered and row is not None:  # then a played tile below it is none
                cut = [b for b in cut if row.crosses(b)]
            self.last_rack_covered = max(self.last_rack_covered, len(cut))
        if row is not None:
            hidden = self._hidden_places(img, out, cut, row, radius)
            self.last_rack_covered = max(self.last_rack_covered, hidden)
        self._rack_empty &= not self.last_rack_covered
        return out

    def _whole_tiles(self, blobs: list[Blob], img: np.ndarray) -> list[Blob]:
        """The tiles that show that nothing hides a part of them. Each one tells it by itself,
        because one cover can cut most of the row: its four corners are open and alike, it is as
        wide as it is high, and it has the edges that it had before."""
        if not blobs:
            return []
        count, size = len(blobs), img.shape[1::-1]
        square = 2 * sum(not any(b.corners) for b in blobs) > count
        side, usual = self._rack_corner
        usual = max([usual] * any(_fits(b, side) for b in blobs) + [max(b.corners) for b in blobs])
        seen = self._rack_seen[1] if self._rack_seen[0] == size else []
        cut = _lost_an_edge(blobs, seen)
        solid = [_solid_corner(img, b.rect) for b in blobs]
        if 2 * sum(solid) > count:
            solid = [False] * count
        whole = [
            b
            for b, *signs in zip(blobs, cut, solid, strict=True)
            if not any(signs)
            and _own_corners(b, square, usual)
            and abs(b.rect[2] - b.rect[3]) <= _slack(b)
        ]
        if len(whole) >= RACK_ROW:
            shape = np.median([b.rect[2] / b.rect[3] for b in whole])
            whole = [b for b in whole if abs(b.rect[2] - b.rect[3] * shape) <= _slack(b)]
        if len(whole) == count:
            self._rack_corner = whole[0].rect[2], max(max(b.corners) for b in whole)
            self._rack_seen = size, _with_new(whole, seen)
        return whole

    def _all_places(
        self, rack: list[Blob], side: float, view: BoardView, img: np.ndarray
    ) -> RackPlace | None:
        """The places of the tiles in view, and those of tiles that were beside them before."""
        whole = [b for b in rack if min(b.rect[2:]) > WHOLE_SIDE * side]
        size, most = img.shape[1::-1], self.profile.rack_size
        row = self._rack_row
        if row is not None and row.size != size:
            row = None
        before = [place for place in self._rack_before if place.size == size]
        if not whole:
            return None if row is None else self._place_under_cover(row, view, img)
        if row is None and _is_word(whole, view):
            return None
        now, moved = _place_of([b.rect for b in whole], size, view.grid), False
        olds = [] if row is None else [(row, False), (row.beside(view.grid), True)]
        if olds and row.faces and olds[1][0].apart(row) >= SAME_PLACE and row.shown(img) < SHOWN:
            olds = olds[1:]  # a played tile lies there now
        along = olds[-1][0] if olds else None
        stays = ((place, False) for place in before)
        moves_too = ((at.beside(view.grid), True) for at in before if at.grid != view.grid)
        for old, moves in chain(olds, stays, moves_too):
            held = [b for b in whole if old.has(b)]
            if 2 * len(held) > len(whole):
                old = old.settled(held)
                near = 0.5 * (old.step or old.side)
                xs = [b.rect[0] + b.rect[2] / 2 for b in held]
                xs = (*old.xs, *(x for x in xs if min(abs(x - at) for at in old.xs) > near))
                if max(xs) - min(xs) < (most - 0.5) * (old.step or old.side):
                    now, moved = replace(old, grid=view.grid, xs=xs), moves
                    break
        if len(now.xs) >= RACK_ROW:
            self._rack_step = now.step / now.side
        if along is not None:  # both are right after a small step
            moved = moved or along.apart(now) < row.apart(now) < SAME_PLACE
        # the place keeps its first size while the tiles still fit, but not its first middle
        real = _place_of([b.rect for b in whole], size, view.grid)
        resized = abs(real.side - now.side) >= 1
        sizes = {round(place.side): place for place in before}
        if row is not None and (resized or abs(row.side - now.side) >= 1):
            sizes.setdefault(round(row.side), row)
        if resized:
            sizes[round(real.side)] = replace(real, held=real.xs, under=now.under)
        else:
            sizes.pop(round(now.side), None)
        self._keep_sizes(sizes.values(), now, moved)
        self._rack_row = now = now.with_faces(whole, img)
        return now

    def _place_under_cover(
        self, row: RackPlace, view: BoardView, img: np.ndarray
    ) -> RackPlace | None:
        """The places if no whole tile is in view. When the board moved, the rack stayed or moved
        with it. What still shows of its tiles tells which, or that it is gone."""
        moved = row.beside(view.grid)
        if moved.apart(row) < SAME_PLACE:
            return row
        shown = row.shown(img), moved.shown(img, 1)  # a grid tells a place less exactly
        if max(shown) < SHOWN:
            return None
        along = shown[1] > shown[0]
        now = moved if along else replace(row, grid=view.grid)
        self._keep_sizes(self._rack_before, now, along)
        self._rack_row = now
        return now

    def _keep_sizes(self, before: Iterable[RackPlace], now: RackPlace, moved: bool) -> None:
        """The places in other sizes stay where they are, or move with the whole game."""
        grid = now.grid
        self._rack_before = [
            place
            if place.grid == grid and not place.faces
            else replace(place.beside(grid) if moved else place, grid=grid, faces=())
            for place in before
        ][-RACK_SIZES:]

    def _at_sign(self, rect: tuple[float, ...], img: np.ndarray) -> bool:
        """The player said that the thing at this place of the rack is no tile. What a cover leaves
        of it can look like a tile, so the place decides, unless a whole letter is there."""
        x, y, w, h = rect
        height, width = img.shape[:2]
        for sign in self.cal.no_tiles:
            if sign.square is not None:
                continue
            off = abs(sign.spot[0] * width - x - w / 2), abs(sign.spot[1] * height - y - h / 2)
            if max(off) < RACK_NEAR * max(w, h):
                spot = round(x + 0.1 * w), round(y + 0.1 * h), round(0.8 * w), round(0.8 * h)
                return sign.vec is None or not self._is_letter(crop(img, spot), sign)
        return False

    def _is_letter(self, face: np.ndarray, sign: NoTile) -> bool:
        """A letter with the ink of this sign is in the middle, so it is no part of the sign."""
        ink = (lab_distance(to_lab(face), sign.ink) < OTHER_INK).astype(np.uint8)
        _, labels, stats, middles = cv2.connectedComponentsWithStats(ink)
        x, y = (middles / ink.shape[::-1]).T
        value = (x > 0.6) & ((y < 0.36) | (y > 0.64))
        value[0] = True
        letter = ~value[labels]
        vec = mask_to_vec(letter)
        if vec is None:
            return False
        across = np.flatnonzero(letter.any(axis=0))
        if abs((across[0] + across[-1] + 1) / 2 / letter.shape[1] - 0.5) > MIDDLE:
            return False
        like = max(self.rec.closest(vec), *self.rec.likeness(vec, "rack").values())
        return like > max(CLEAR_LETTER, float(vec @ sign.vec))

    def _tiles_in_part(
        self, img: np.ndarray, rack: list[RackRead], row: RackPlace, radius: float
    ) -> int:
        """Tiles of this rack that are not in it, because something hides too much of them."""
        side, most = row.side, self.profile.rack_size
        first, last = min(row.xs), max(row.xs)
        step = row.step or self._rack_step * side
        beside = range(1 - most, most) if step else (0,)
        step = step or RACK_STEP * side
        left, top = side / 2, row.y - side / 2
        taken = [b.rect[0] + b.rect[2] / 2 for b in rack]
        if self.cal.no_tiles:
            size = 0.8 * side, 1.2 * side
            band = (0, max(0, round(top - side / 2)), img.shape[1], round(top + 1.5 * side))
            shapes = find_tile_blobs(img, band, self.rack_lab, radius, size)
            taken += [b.rect[0] + b.rect[2] / 2 for b in shapes if self.rec.no_rack_tile(b, img)]
        places = [
            (x - left, top)
            for x in (first + k * step for k in beside)
            if max(x, last) - min(x, first) < (most - 0.5) * step
            and -left < x < img.shape[1] + left
            and all(abs(x - other) > step / 2 for other in taken)
            and not self._at_sign((x - left, top, side, side), img)
        ]
        if places and rack:
            lo, hi, _, _, backing = _rack_bounds(img, [t.rect for t in rack], most)
            self._rack_ends = (lo - row.xs[0], hi - row.xs[0]) if backing else None
        if places and self._rack_ends:
            lo, hi = (row.xs[0] + end for end in self._rack_ends)
            places = [
                (x, y)
                for x, y in places
                if lo < x + left < hi or any(abs(x + left - at) < step / 2 for at in row.xs)
            ]
        if not places:
            return 0
        ends = first - left, last - left
        found = tiles_in_part(img, self.rack_lab, radius, places, side, ends)
        return min(found, most - len(rack))

    def _hidden_places(
        self,
        img: np.ndarray,
        rack: list[RackRead],
        cut: list[Blob],
        row: RackPlace,
        radius: float,
    ) -> int:
        """The places that had a tile, have none in the rack now, and still show its color. A place
        that shows only what lies under the rack lost its tile."""
        side, half = row.side, row.side / 2
        now = [t.rect[0] + t.rect[2] / 2 for t in rack]
        near, left = 0.5 * (row.step or side), []
        for x in (*row.held, *(b.rect[0] + b.rect[2] / 2 for b in cut)):
            if all(abs(x - at) > near for at in (*now, *left)):
                left.append(x)
        left = [x for x in left if not self._at_sign((x - half, row.y - half, side, side), img)]
        hidden, held = 0, now
        if left:
            top, n = max(0, round(row.y - half)), max(1, int(side // 24))  # some pixels tell it
            band = img[top : round(row.y + half)]
            for x in left:
                a, b = (max(0, round(at)) for at in (x - half, x + half))
                part = band[:, a:b]
                if not part.size:
                    continue
                free = np.ones(part.shape[:2], bool)
                for u, v, w, h in (t.rect for t in rack):
                    free[max(0, v - top) : v + h - top, max(0, u - a) : max(0, u + w - a)] = False
                part, free = part[::n, ::n].copy(), free[::n, ::n]
                tile = lab_distance(to_lab(part), self.rack_lab) < radius
                shows = (tile & free).mean() >= TILE_LEFT
                hidden += shows
                if shows or not _is_mostly(part, row.under):
                    held.append(x)
        under = row.under
        if rack and not self.last_rack_covered and not hidden:
            x, y, w, h = rack[0].rect
            under = tuple(img[y + h // 2, min(img.shape[1] - 1, x + w + round(0.07 * w))].tolist())
        self._rack_row = replace(row, held=tuple(held), under=under)
        return min(int(hidden), self.profile.rack_size - len(rack))

    def _known_rack_tile(self, vec: np.ndarray) -> tuple[str, float]:
        """The letter of a tile that looked like this when the player named it or when the rack
        was confirmed. An answer for one tile says nothing about a similar letter."""
        seen = {"": 0.0}
        blanks = ((v, BLANK) for v in self.cal.blanks)
        for v, ch in (*self.rack_fixes, *self.rack_memory, *blanks):
            seen[ch] = max(seen.get(ch, 0.0), float(v @ vec))
        (known, score), *others = sorted(seen.items(), key=lambda kv: -kv[1])
        clear = not others or score > others[0][1] + SAME_TILE_LEAD
        return (known, score) if clear else ("", 0.0)

    def learn(self, img, reading: Reading, board_fixes, rack_fixes=None) -> None:
        """Teach letters (and the blank mark) from corrections on a located frame."""
        from tilelens.vision.recognizer import as_fix

        cols = self.profile.width
        self.answers += 1
        for (r, c), raw in board_fixes.items():
            fix = as_fix(raw)
            feat = reading.features[r, c]
            glyph = self._outline(r, c, feat, reading.crops[r * cols + c])
            if fix.letter is None:
                if glyph is not None and reading.cells[r][c] != CellRead():
                    self.cal.add_no_tile(self._look(r, c, feat, glyph)[0])
                continue
            if glyph is not None:
                self.board_fixes.setdefault((r, c), []).append(
                    (glyph.vec, fix.letter if fix.played else None, fix.blank)
                )
            if glyph is not None:
                if not self._own_color(r, c, feat):
                    self.cal.add_tile_background(feat[:3])
                self.cal.add_template(fix.letter, glyph.vec)
                if fix.blank and glyph.value_ink is not None:
                    self.cal.blank_value_ink = glyph.value_ink
        glyphs = getattr(reading, "rack_glyphs", None) or []
        for i, letter in (rack_fixes or {}).items():
            vec = glyphs[i] if i < len(glyphs) else None
            if not letter:
                self._no_rack_tile(img, reading, i)
            elif vec is not None:
                self.rack_memory = [
                    (v, ch) for v, ch in self.rack_memory if float(v @ vec) <= SAME_TILE
                ]
                if letter != BLANK:
                    self.rack_fixes.append((vec, letter))
                self.cal.name_rack_tile(vec, letter)
        self.rec._rebuild_templates()

    def _no_rack_tile(self, img, reading: Reading, i: int) -> None:
        radius = max(18.0, self.cal.rack_proto.radius * 3)
        looks = [
            self.rec.rack_look(b, img)
            for b in self._find_rack(img, reading.view, radius)
            if b.rect == reading.rack[i].rect
        ]
        for look in looks:
            self.cal.add_no_tile(look)
        self._rack_row, self._rack_before = None, []

    def likeness_at(self, img, reading: Reading, kind: str, where) -> dict[str, float]:
        if kind == "rack":
            vec = reading.rack_glyphs[where]
        else:
            r, c = where
            crop_ = reading.crops[r * reading.grid.cols + c]
            glyph = self._outline(r, c, reading.features[r, c], crop_)
            vec = None if glyph is None else glyph.vec
        return {} if vec is None else self.rec.likeness(vec, HOME[kind])

    def forget_no_tiles(self) -> None:
        """The player takes back what was called no tile, and the rack is looked for afresh."""
        self.rec.forget_no_tiles()
        self._signs.clear()
        self._rack_side = self._rack_row = None
        self._rack_before = []
        self.answers += 1

    learn_from_corrections = learn

    def remember_rack(self, reading: Reading) -> None:
        """Keep the shapes of a confirmed rack, so a frame where a tile reads unclear (a hover,
        an animation) still resolves to the letter it was confirmed as."""
        glyphs = getattr(reading, "rack_glyphs", None) or []
        for tile, vec in zip(reading.rack, glyphs, strict=False):
            if vec is None or tile.uncertain or tile.blank or not tile.letter:
                continue
            if any(ch == tile.letter and float(v @ vec) > 0.985 for v, ch in self.rack_memory):
                continue
            self.rack_memory.append((vec, tile.letter))
        del self.rack_memory[:-60]

    def board_confirmed(self, reading: Reading, guessed=()) -> None:
        """Keep the numbers of the tiles that this look shows clearly, and drop what was kept for
        tiles on squares that are empty now. Guessed: tiles that the word list decided about."""

        def clear(r, c, letter):
            cell = reading.cells[r][c]
            return cell.letter == letter and not cell.uncertain and (r, c) not in guessed

        def empty(r, c):
            return reading.cells[r][c].letter is None and reading.cells[r][c].state is None

        self._signs |= self._seen_signs
        if self.view is not None:
            self._confirmed_place = self.view.grid
        self.unconfirmed = {tile for tile in self.unconfirmed if not clear(*tile)}
        for r, c, letter in [k for k in self.stamp_memory if empty(k[0], k[1])]:
            del self.stamp_memory[(r, c, letter)]
        for square in [k for k in self.board_fixes if empty(*k)]:
            # an answer that no tile is here stays: it is about the square's own label
            self.board_fixes[square] = [f for f in self.board_fixes[square] if f[1] is None]
            self.answers += 1

    def learn_values(self, values: dict[str, int]) -> None:
        """Use the letter values that the game shows. The numbers on the played tiles had to fit
        the old ones, so they are read again."""
        self.known_values.update(values)
        for tile, number in list(self.stamp_memory.items()):
            if not reachable(number, self.known_values.get(tile[2], 0)):
                del self.stamp_memory[tile]
        self._cache = {}

    def shift(self, down: int, across: int) -> None:
        """The view before was placed wrongly, and this one is not. Corrections and numbers move
        to their squares."""
        self._confirmed_place = self._place
        by = down, across, self.profile.height, self.profile.width
        self.board_fixes = move_squares(self.board_fixes, *by)
        self.stamp_memory = move_squares(self.stamp_memory, *by)
        self.unconfirmed = set(move_squares(dict.fromkeys(self.unconfirmed), *by))
        self._cache = {}

    def new_game(self) -> None:
        """Corrections and numbers tied to squares belong to one game. A play that was taken back
        looks like another game, so the board still is where it was. The tiles of the old game can
        have put this look at a wrong place, so the place of the last confirmed one counts."""
        self.board_fixes.clear()
        self.stamp_memory.clear()
        self.unconfirmed.clear()
        self.hint, self.view = BoardHint(), None  # its board can be smaller
        self._place = self._confirmed_place or self._place
        self._cache = {}

    def consolidate(
        self,
        reading: Reading,
        per_letter: int = 3,
        confirmed: bool = False,
        cells: set | None = None,
    ) -> int:
        """Keep board shapes of letters from a fully confirmed reading.

        Board tiles are then matched against board tiles, which is stricter and more accurate
        than matching them against rack or chart shapes. Only a few per letter are kept. With
        cells, only those squares are learned from (the ones inside valid words).
        """
        if not (confirmed or reading.confident) or reading.crops is None:
            return 0
        cols = self.profile.width
        added = 0
        for r, row in enumerate(reading.cells):
            for c, cell in enumerate(row):
                if not cell.letter or cell.blank or cell.uncertain or cell.state == UNSEEN:
                    continue
                if cells is not None and (r, c) not in cells:
                    continue
                if len(self.cal.templates.get(cell.letter, ())) >= per_letter:
                    continue
                glyph = extract_glyph(reading.crops[r * cols + c], reading.features[r, c])
                if glyph is None or glyph.touches_edge:
                    continue
                feat = reading.features[r, c]
                if float(np.linalg.norm(feat[:3] - self.expected[r, c])) >= RING_OK:
                    self.cal.add_tile_background(feat[:3])
                self.cal.add_template(cell.letter, glyph.vec)
                added += 1
        if added:
            self.rec._rebuild_templates()
        return added


def add_screen(cal: Calibration, frame: np.ndarray, profile: Profile, rack: str) -> None:
    """Learn more rack letters (and labels) from another screen with a typed rack."""
    extra = calibrate_auto(frame, profile, rack)
    for letter, vecs in extra.rack_templates.items():
        for v in vecs:
            cal.add_template(letter, v, rack=True)
    for key, vecs in extra.empty_glyphs.items():
        for v in vecs:
            cal.add_empty_glyph(key, v)
    if cal.blank_value_ink is None:
        cal.blank_value_ink = extra.blank_value_ink
    if cal.label_ink is None:
        cal.label_ink = extra.label_ink


class NeedsLetters(CalibrationError):
    """The rack could not be read without help; guess holds the best letter per tile."""

    def __init__(self, message: str, guess: str, unsure: list[int]):
        super().__init__(message)
        self.guess = guess
        self.unsure = unsure


def guess_rack(frame: np.ndarray, profile: Profile, view: BoardView | None = None):
    """Read the rack from stock-font shapes alone: (letters or None per tile, best letters)."""
    out: list[str | None] = []
    best: list[str] = []
    for b in rack_tiles(frame, profile, view):
        glyph = extract_glyph(b.crop, b.ring)
        if glyph is None or glyph.ink_fraction < 0.01:
            out.append(BLANK)
            best.append(BLANK)
            continue
        letter, clear = stock_letter(glyph.vec, profile.alphabet)
        best.append(letter)
        out.append(letter if clear else None)
    return out, best


def calibrate_unaided(
    frame: np.ndarray, profile: Profile, previous: Calibration | None = None
) -> Calibration:
    """Calibrate from one screen without typing the rack: stock-font shapes name its letters.

    Raises NeedsLetters, naming the tiles that need a human, when they cannot.
    """
    import copy

    try:
        view = locate_board(frame, profile)
    except BoardNotFound as exc:
        raise CalibrationError(f"board not found: {exc}") from None
    letters, best = guess_rack(frame, profile, view)
    if not letters:
        raise CalibrationError("no rack found: bring the game's rack into view")
    if any(ch is None for ch in letters):
        raise NeedsLetters(
            "some rack tiles need confirming",
            "".join(best),
            [i for i, ch in enumerate(letters) if ch is None],
        )
    rack = "".join(letters)
    if previous is not None and previous.auto:
        cal = copy.deepcopy(previous)
        add_screen(cal, frame, profile, rack)
        return cal
    return calibrate_auto(frame, profile, rack)
