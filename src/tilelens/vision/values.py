"""Reading the point value printed on a tile, so scores follow the game's own values."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from tilelens.vision.cells import PATCH, crop, mask_to_vec, patch_features, to_lab

DIGIT_MIN = 0.80
DIGIT_MARGIN = 0.06
WEAK, WEAK_MARGIN = 0.85, 0.085
ONE_MIN, ONE_MARGIN = 0.86, 0.165
MIN_AREA = 6
FAINT = 0.3  # a pixel with this share of the number's contrast can be part of a thin stroke
FAINT_MIN = 8.0
SPILL = 0.2  # share of a number's ink that can lie outside its digits
SIDE = 96
VOTES_NEEDED = 3
VOTE_SHARE = 0.8
MAX_VALUE = 20
MAX_STAMP = 999

_DIGITS: tuple[list[str], np.ndarray] | None = None


def digit_priors() -> tuple[list[str], np.ndarray]:
    global _DIGITS
    if _DIGITS is None:
        try:
            data = np.load(Path(__file__).with_name("priors.npz"))
            _DIGITS = (
                [str(x) for x in data["digits"]],
                data["digit_vecs"].astype(np.float32),
            )
        except (OSError, ValueError, KeyError):
            _DIGITS = ([], np.zeros((0, 0, 0), np.float32))
    return _DIGITS


def _digit(mask: np.ndarray) -> str | None:
    chars, vecs = digit_priors()
    vec = mask_to_vec(mask)
    if vec is None or not chars:
        return None
    best = (vecs @ vec).max(axis=0)
    order = np.argsort(-best)
    if best[order[0]] < DIGIT_MIN or best[order[0]] - best[order[1]] < DIGIT_MARGIN:
        return None
    return chars[int(order[0])]


def _shapes(zone: np.ndarray, x0: int) -> list[tuple[int, int, int, int, np.ndarray]]:
    """The digits right of x0, left to right: x, y, width, height, mask.

    A shape that runs off the zone belongs to the letter. Digits of one number have about the
    same height, which leaves out bits of the tile's frame.
    """
    rows, size = zone.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        zone[:, x0:].astype(np.uint8), connectivity=8
    )
    found = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area >= MIN_AREA and x > 0 and y + h < rows and h <= 0.4 * size:
            found.append((x0 + x, y, w, h, labels[y : y + h, x : x + w] == i))
    tall = max((h for *_, h, _ in found), default=0)
    return sorted((s for s in found if s[3] >= 0.6 * tall), key=lambda s: s[0])


def _digits(inner: np.ndarray, ring: np.ndarray) -> list[tuple[int, int, int, int, np.ndarray]]:
    """The digits in the tile's top-right corner, or nothing if one of them may be missing.

    The number has its own threshold because it can be much fainter than the letter. Its color
    shows if a digit runs into the letter or starts left of the corner. Then the search starts
    further left, without the letter's ink.
    """
    size = inner.shape[0]
    y1, x0, x1 = round(size * 0.46), round(size * 0.52), size - round(size * 0.03)
    lab = to_lab(inner)[:y1]
    dist = np.linalg.norm(lab - ring[None, None, :3], axis=2)
    dist[:, x1:] = 0
    scaled = np.clip(dist[:, x0:x1] * 4.0, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    zone = dist > max(12.0, float(t) / 4.0)
    found = _shapes(zone, x0)
    if not found:
        return []
    inside = np.zeros_like(zone)
    for x, y, w, h, mask in found:
        inside[y : y + h, x : x + w] |= mask
    strong = inside & (dist >= np.percentile(dist[inside], 60))
    ink = np.median(lab[strong], axis=0)
    contrast = float(np.linalg.norm(ink - ring[:3]))
    own = zone & (np.linalg.norm(lab - ink, axis=2) < 0.5 * contrast)

    def cut_off(shapes) -> bool:
        """The number's color goes on left of its first digit."""
        left, top, tall = shapes[0][0], min(s[1] for s in shapes), max(s[3] for s in shapes)
        rows = slice(top, top + round(0.7 * tall))  # the letter starts right below the number
        return bool(own[rows, max(0, left - round(0.6 * tall)) : left].any())

    letter = (dist > contrast + max(8.0, 0.2 * contrast)).astype(np.uint8)
    beside = cv2.dilate(letter, np.ones((3, 3), np.uint8), iterations=2) == 0
    if cut_off(found):
        more = _shapes(zone & beside, round(size * 0.36))
        if len(more) <= len(found) or cut_off(more):
            return []
        found = more
    along = (lab - ring[:3]) @ ((ink - ring[:3]) / contrast)
    across = np.sqrt(np.maximum(dist * dist - along * along, 0))
    amount = np.where(beside & (across < 0.5 * along), along, 0)
    return found if _whole(found, amount, contrast, x1) else []


def _whole(shapes, amount: np.ndarray, contrast: float, x1: int) -> bool:
    """No more ink of the number is beside its digits. A thin stroke is fainter than the rest, so
    a digit can lose a part, or fall apart and be left out."""
    digits = np.zeros(amount.shape, np.uint8)
    for x, y, w, h, mask in shapes:
        digits[y : y + h, x : x + w] |= mask
    top, bottom = min(s[1] for s in shapes), max(s[1] + s[3] for s in shapes)
    tall = max(s[3] for s in shapes)
    near = round(0.6 * tall)
    left, right = max(0, shapes[0][0] - near), min(x1, shapes[-1][0] + shapes[-1][2] + near)
    close = cv2.dilate(digits, np.ones((3, 3), np.uint8)) > 0
    spill = np.where(~close & (amount > max(4.0, 0.15 * contrast)), amount, 0)
    if spill[top:bottom, left:right].sum() > SPILL * amount[close].sum():
        return False
    rest = amount > max(FAINT_MIN, FAINT * contrast)
    rest &= cv2.dilate(digits, np.ones((5, 5), np.uint8)) == 0
    rest[:, x1:] = False
    n, labels, stats, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, _ = (int(v) for v in stats[i])
        edge = x + w >= x1 and (w <= 4 or h > 1.3 * tall)
        if edge or y + h == rest.shape[0]:
            continue  # the edge of the tile, or the letter
        if int((labels[top:bottom, left:right] == i).sum()) >= MIN_AREA:
            return False
    return True


def _digit_choices(mask: np.ndarray) -> list[str]:
    """The digits a shape could be: the best match and those too close to it to tell apart.

    A weak match must lead by more. So must a 1, because a narrow 3, 4 or 8 can look most like one.
    A weak 7 can be a slanted 1.
    """
    chars, vecs = digit_priors()
    vec = mask_to_vec(mask)
    if vec is None or not chars:
        return []
    best = (vecs @ vec).max(axis=0)
    second, top = np.sort(best)[-2:]
    first = chars[int(best.argmax())]
    if top < (WEAK if first == "7" else DIGIT_MIN):
        return []
    margin = DIGIT_MARGIN if top >= WEAK else WEAK_MARGIN
    if first == "1":
        if top < ONE_MIN and top - second < ONE_MARGIN:
            return []
        margin = ONE_MARGIN
    margins = [max(margin, WEAK_MARGIN) if c == "1" else margin for c in chars]
    return [c for c, s, m in zip(chars, best, margins, strict=True) if s >= top - m]


def tile_value(
    img: np.ndarray,
    rect: tuple[int, int, int, int],
    limit: int = MAX_VALUE,
    base: int | None = None,
    inset: float = 0.06,
    min_height: float = 0.0,
) -> int | None:
    """The number printed on the tile at rect (full-resolution pixels), or None.

    With base (the letter's own value) a stamped number is accepted when just one close reading
    of its digits is the base times premiums, which settles 3 against 5 on a thick font.
    """
    x, y, w, h = rect
    if w < 24 or h < 24:
        return None
    tile = cv2.resize(crop(img, rect), (PATCH, PATCH), interpolation=cv2.INTER_AREA)
    ring = patch_features(to_lab(tile))[:3]
    inner = crop(
        img,
        (
            x + round(w * inset),
            y + round(h * inset),
            round(w * (1 - 2 * inset)),
            round(h * (1 - 2 * inset)),
        ),
    )
    inner = cv2.resize(inner, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    found = _digits(inner, ring)
    if not found or len(found) > (3 if limit > MAX_VALUE else 2):
        return None
    scale = w * (1 - 2 * inset) / SIDE  # pixels of the original per pixel of the working crop
    if min_height and max(s[3] for s in found) * scale < min_height:
        return None  # digits only a few pixels tall cannot be told apart reliably
    masks = [s[4] for s in found]
    if len(masks) == 1:
        _, _, cw, ch, mask = found[0]
        if cw > 1.15 * ch:  # two touching digits
            masks = [mask[:, : cw // 2], mask[:, cw // 2 :]]
    if base:
        return _reachable_reading(masks, base, limit)
    text = ""
    for m in masks:
        d = _digit(m)
        if d is None:
            return None
        text += d
    value = int(text)
    return value if 0 < value <= limit else None


def _reachable_reading(masks, base: int, limit: int) -> int | None:
    from itertools import product

    readings = {int("".join(digits)) for digits in product(*map(_digit_choices, masks))}
    fits = [v for v in readings if 0 < v <= limit and reachable(v, base)]
    return fits[0] if len(fits) == 1 else None


class ValueVotes:
    """Point values seen per letter; a value is trusted once it is seen often and consistently."""

    def __init__(self) -> None:
        self.votes: dict[str, Counter] = {}

    def add(self, letter: str, value: int) -> None:
        self.votes.setdefault(letter, Counter())[value] += 1

    def trusted(self) -> dict[str, int]:
        out = {}
        for letter, counts in self.votes.items():
            value, n = counts.most_common(1)[0]
            if n >= VOTES_NEEDED and n >= VOTE_SHARE * sum(counts.values()):
                out[letter] = value
        return out


def reachable(value: int, base: int) -> bool:
    """A stamped value is the letter's value times premiums, which are 2s and 3s."""
    if base <= 0 or value % base:
        return False
    k = value // base
    for f in (2, 3):
        while k % f == 0:
            k //= f
    return k == 1
