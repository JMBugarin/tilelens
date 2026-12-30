from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from tilelens.vision.grid import Grid

PATCH = 32
CROP = 48
GLYPH = 24
COVER_COLOR = 12.0


UNIT = np.arange(256, dtype=np.float32) / np.float32(255.0)


def to_lab(bgr: np.ndarray) -> np.ndarray:
    if bgr.dtype == np.uint8:
        return cv2.cvtColor(cv2.LUT(bgr, UNIT), cv2.COLOR_BGR2Lab)
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def lab_distance(lab: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """np.linalg.norm(lab - ref[:3], axis=2): the same float32 operations in the same order."""
    if lab.dtype != np.float32 or ref.dtype != np.float32:
        return np.linalg.norm(lab - ref[None, None, :3], axis=2)
    d = lab[:, :, 0] - ref[0]
    d *= d
    t = lab[:, :, 1] - ref[1]
    t *= t
    d += t
    np.subtract(lab[:, :, 2], ref[2], out=t)
    t *= t
    d += t
    return np.sqrt(d, out=d)


def off_line(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Distance from color p to the segment between colors a and b."""
    a = a.astype(np.float32)
    ab = b.astype(np.float32) - a
    t = float(np.clip(np.dot(p - a, ab) / max(1e-6, float(np.dot(ab, ab))), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def one_digit(mask: np.ndarray) -> bool:
    """A larger patch of color is something that lies over the tile's corner. Crumbs of the
    letter beside the digit do not count."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA]
    solid = area > 0.1 * area[1:].max()
    solid[0] = False
    ys, xs = np.nonzero(solid[labels])
    return np.ptp(xs) < 0.25 * mask.shape[1] and np.ptp(ys) < 0.3 * mask.shape[0]


def runs_off(lab: np.ndarray, ink: np.ndarray) -> bool:
    """The color of the value mark goes on to the tile's edge, so something lies over the corner.
    A digit has the tile's color around it."""
    size = lab.shape[0]
    near = lab_distance(lab, ink) < COVER_COLOR
    depth, right = round(size * 0.08) + 1, round(size * 0.6)
    return bool(
        near[:, -depth:].all(axis=1).any()
        or near[:depth, right:].all(axis=0).any()
        or near[-depth:, right:].all(axis=0).any()
    )


def median_over(a: np.ndarray, axis: int = 0) -> np.ndarray:
    """np.median(a, axis) for float arrays without NaN, without its Python overhead."""
    n = a.shape[axis]
    if n == 0:
        return np.median(a, axis=axis)
    half = n // 2
    at = (slice(None),) * (axis % a.ndim)
    if n % 2:
        return np.partition(a, half, axis=axis)[(*at, half)]
    part = np.partition(a, [half - 1, half], axis=axis)
    return (part[(*at, half - 1)] + part[(*at, half)]) / 2


def _band(lo: float, hi: float, size: int = PATCH) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    edge = np.minimum(np.minimum(xx, size - xx), np.minimum(yy, size - yy)) / size
    return (edge >= lo) & (edge < hi)


RING = _band(0.10, 0.24)
OUTER = _band(0.02, 0.09)
RING_AT = np.flatnonzero(RING.ravel())
OUTER_AT = np.flatnonzero(OUTER.ravel())


def crop(img: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = rect
    H, W = img.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((max(1, h), max(1, w), 3), img.dtype)
    out = img[y0:y1, x0:x1]
    if (x0, y0, x1, y1) != (x, y, x + w, y + h):
        out = cv2.copyMakeBorder(out, y0 - y, y + h - y1, x0 - x, x + w - x1, cv2.BORDER_REPLICATE)
    return out


def patch_features(patch_lab: np.ndarray) -> np.ndarray:
    """6-vector: median Lab of the inner ring and of the outer band of a PATCH x PATCH cell."""
    flat = patch_lab.reshape(-1, 3)
    ring = median_over(np.take(flat, RING_AT, axis=0))
    outer = median_over(np.take(flat, OUTER_AT, axis=0))
    return np.concatenate([ring, outer]).astype(np.float32)


def board_features(img: np.ndarray, grid: Grid) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return (rows, cols, 6) appearance features and per-cell CROP x CROP BGR tile crops."""
    feats = np.zeros((grid.rows, grid.cols, 6), np.float32)
    crops: list[np.ndarray] = []
    for r in range(grid.rows):
        for c in range(grid.cols):
            cell = crop(img, grid.cell_rect(r, c))
            patch = cv2.resize(cell, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
            feats[r, c] = patch_features(to_lab(patch))
            inner = crop(img, grid.cell_rect(r, c, inset=0.06))
            crops.append(cv2.resize(inner, (CROP, CROP), interpolation=cv2.INTER_AREA))
    return feats, crops


@dataclass
class Glyph:
    vec: np.ndarray
    ink: np.ndarray
    value_mark: bool
    ink_fraction: float
    value_ink: np.ndarray | None = None
    touches_edge: bool = False
    value_mask: np.ndarray | None = None
    value_covered: bool = False


def _otsu(values: np.ndarray) -> float:
    v = np.clip(values * 2.0, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t) / 2.0


def mask_to_vec(mask: np.ndarray) -> np.ndarray | None:
    """Normalise a letter mask (any size) to the unit glyph vector used for matching."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    g = mask[y0:y1, x0:x1].astype(np.float32)
    h, w = g.shape
    side = max(h, w)
    sq = np.zeros((side, side), np.float32)
    sq[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = g
    small = cv2.resize(sq, (GLYPH, GLYPH), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 1.3).ravel()
    small = small - small.mean()
    norm = float(np.linalg.norm(small))
    if norm < 1e-6:
        return None
    return (small / norm).astype(np.float32)


def _merged_value_mark(labels, main, value_pixels, size) -> np.ndarray | None:
    """A point value that touches its letter (the "1" of a "10" above a Z).

    Digits of one number share a band of rows. Within that band the letter's own pixels join
    its body, which reaches left of the corner; a leading digit is a small piece of the band
    that stays on its own beside the digits already found.
    """
    if not value_pixels.any():
        return None
    ys, xs = np.nonzero(value_pixels)
    y0, y1, x0 = ys.min(), ys.max(), xs.min()
    slab = np.zeros(labels.shape, np.uint8)
    slab[y0 : y1 + 1] = labels[y0 : y1 + 1] == main
    n, lab, stats, _ = cv2.connectedComponentsWithStats(slab, connectivity=8)
    out = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if x >= 0.5 * size and x + w <= x0 and w <= 0.3 * size and h >= 0.6 * (y1 - y0 + 1):
            out = (lab == i) if out is None else out | (lab == i)
    return out


def extract_glyph(
    crop_bgr: np.ndarray,
    background_lab: np.ndarray,
    thr_scale: float | None = None,
    retry: bool = False,
    lab: np.ndarray | None = None,
) -> Glyph | None:
    """Separate the letter from the tile background, dropping a corner point-value mark.

    thr_scale (a fraction of the darkest pixel's distance) raises the threshold, so that a
    fainter point value that touches the letter falls away from it; retry does that on its own
    when the outline reaches the edge (for tiles, not for printed square labels)."""
    size = crop_bgr.shape[0]
    if lab is None:
        lab = to_lab(crop_bgr)
    dist = lab_distance(lab, background_lab)
    raw_dist = dist.copy()
    margin = max(1, round(size * 0.08))
    dist[:margin] = 0
    dist[-margin:] = 0
    dist[:, :margin] = 0
    dist[:, -margin:] = 0
    thr = max(16.0, _otsu(dist[margin:-margin, margin:-margin]))
    if thr_scale is not None:
        thr = max(thr, thr_scale * float(dist.max()))
    mask = (dist > thr).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    min_area = max(4, int(0.004 * size * size))
    edge = 0.2 * size

    def hugs_edge(comp):
        x, y, w, h = stats[comp, :4]
        return y + h < edge or x + w < edge or y > size - edge or x > size - edge

    def in_outer_band(comp):
        x, y, w, h = stats[comp, :4]
        band = 0.27 * size
        return y + h < band or x + w < band or y > size - band or x > size - band

    def in_any_corner(comp):
        cx, cy = cents[comp]
        return abs(cx - size / 2) > 0.2 * size and abs(cy - size / 2) > 0.2 * size

    def small_mark(comp):
        # a point value is a small digit; a thin letter (L, I) can be smaller than its own digit
        return (
            stats[comp, cv2.CC_STAT_HEIGHT] < 0.34 * size
            and stats[comp, cv2.CC_STAT_WIDTH] < 0.34 * size
        )

    def in_value_corner(comp):
        cx, cy = cents[comp]
        if cx > 0.5 * size and cy < 0.34 * size and small_mark(comp):
            return True  # the first digit of a two-digit value sits nearer the middle
        return cx > 0.6 * size and (cy > 0.58 * size or cy < 0.42 * size)

    comps = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    central = [i for i in comps if not hugs_edge(i)]
    if not central:
        return None

    def centrality(i):
        cx, cy = cents[i]
        off = max(abs(cx - size / 2), abs(cy - size / 2)) / size
        return stats[i, cv2.CC_STAT_AREA] * (1.0 if off < 0.3 else 0.2)

    main = max(central, key=centrality)
    main_area = stats[main, cv2.CC_STAT_AREA]
    if main_area < min_area * 3:
        return None
    mx, my = cents[main]
    if max(abs(mx - size / 2), abs(my - size / 2)) > 0.27 * size and in_value_corner(main):
        return None
    keep = np.zeros(n, bool)
    keep[main] = True
    value = False
    value_pixels = np.zeros(labels.shape, bool)
    for comp in comps:
        if comp == main:
            continue
        area = stats[comp, cv2.CC_STAT_AREA]
        if in_value_corner(comp) and (area < 0.45 * main_area or small_mark(comp)):
            value = True
            value_pixels |= labels == comp
        elif in_any_corner(comp) and area < 0.45 * main_area:
            continue
        elif (
            not hugs_edge(comp)
            and area >= 0.08 * main_area
            # a small mark near the tile's edge (a corner label) is not part of the letter,
            # judged against the square too, since thin letters are small themselves
            and not ((area < 0.3 * main_area or area < 0.02 * size * size) and in_outer_band(comp))
        ):
            keep[comp] = True
    letter = keep[labels]
    carved = _merged_value_mark(labels, main, value_pixels, size)
    if carved is not None:
        letter = letter & ~carved
        value_pixels |= carved
    near_letter = cv2.dilate(letter.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    z0, z1 = round(size * 0.6), round(size * 0.92)
    for y_lo, y_hi in ((round(size * 0.58), z1), (round(size * 0.08), round(size * 0.42))):
        zone = np.zeros_like(letter)
        zone[y_lo:y_hi, z0:z1] = True
        faint = (raw_dist > max(10.0, 0.45 * thr)) & zone & ~near_letter
        if faint.sum() >= max(3, 0.004 * size * size):
            ys_f, xs_f = np.nonzero(faint)
            if np.ptp(ys_f) >= 2 and np.ptp(xs_f) >= 1:
                value = True
                value_pixels |= faint
    mx0, my0, mw, mh = stats[main, :4]
    lim = margin + 1
    touches = mx0 <= lim or my0 <= lim or mx0 + mw >= size - lim or my0 + mh >= size - lim
    if touches and thr_scale is None and retry:
        # a gray point value that joins the black letter pulls its outline to the edge
        for scale in (0.55, 0.7):
            again = extract_glyph(crop_bgr, background_lab, scale, lab=lab)
            if again is not None and not again.touches_edge:
                return again
    vec = mask_to_vec(letter)
    if vec is None:
        return None
    strongest = dist[letter]
    cut = np.percentile(strongest, 70)
    ink = median_over(lab[letter & (dist >= cut)])
    value_ink = None
    if value_pixels.sum() >= 3:
        strongest_v = raw_dist[value_pixels]
        cut_v = np.percentile(strongest_v, 60)
        value_ink = median_over(lab[value_pixels & (raw_dist >= cut_v)]).astype(np.float32)
    return Glyph(
        vec,
        ink.astype(np.float32),
        value,
        float(letter.mean()),
        value_ink,
        bool(touches),
        value_pixels if value_ink is not None else None,
        value_ink is not None and runs_off(lab, value_ink),
    )


@dataclass
class Blob:
    rect: tuple[int, int, int, int]
    crop: np.ndarray
    ring: np.ndarray


STRIP = 64
MEMO_BANDS = 3


def _near_mask(region: np.ndarray, tile_lab: np.ndarray, radius: float, entry: dict | None):
    """The pixels within radius of tile_lab, and whether any pixel differs from the last call.

    With an entry (kept by the caller between calls), only the strips of rows that changed
    since then are measured again; a pixel's color distance depends on that pixel alone."""

    def measure(part: np.ndarray) -> np.ndarray:
        return (lab_distance(to_lab(part), tile_lab) < radius).astype(np.uint8)

    if entry is None:
        return measure(region), True
    key = (region.shape, tile_lab.tobytes(), radius)
    if entry.get("key") != key:
        entry.clear()
        entry.update(key=key, region=region.copy(), near=measure(region))
        return entry["near"], True
    seen, near = entry["region"], entry["near"]
    changed = False
    for a in range(0, region.shape[0], STRIP):
        rows = slice(a, a + STRIP)
        if not np.array_equal(region[rows], seen[rows]):
            seen[rows] = region[rows]
            near[rows] = measure(region[rows])
            changed = True
    return near, changed


def find_tile_blobs(
    img: np.ndarray,
    band: tuple[int, int, int, int],
    tile_lab: np.ndarray,
    radius: float,
    size_range: tuple[float, float],
    native: float | None = None,
    memo: dict | None = None,
) -> list[Blob]:
    """Tile-colored squares inside `band` (x0, y0, x1, y1), left to right.

    memo is a dict the caller keeps between calls on frames of one source: what is unchanged
    in the band since the last call is not measured again."""
    x0, y0, x1, y1 = band
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return []
    region = img[y0:y1, x0:x1]
    entry = None
    if memo is not None:
        where = (x0, y0, x1, y1)
        entry = memo.pop(where, {})
        memo[where] = entry
        while len(memo) > MEMO_BANDS:
            memo.pop(next(iter(memo)))
    near, changed = _near_mask(region, tile_lab, radius, entry)
    args = (size_range, native)
    if entry is not None and not changed and entry.get("args") == args:
        return [Blob(b.rect, b.crop.copy(), b.ring.copy()) for b in entry["blobs"]]
    near = cv2.morphologyEx(near, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=4)
    lo, hi = size_range
    blobs = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        side = (w + h) / 2
        if not (lo <= side <= hi) or not (0.7 <= w / max(h, 1) <= 1.45):
            continue
        if area < 0.45 * w * h:
            continue
        rect = (int(x + x0), int(y + y0), int(w), int(h))
        tile = crop(img, rect)
        patch = cv2.resize(tile, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
        ring = patch_features(to_lab(patch))
        inner = crop(img, (rect[0] + round(w * 0.06), rect[1] + round(h * 0.06),
                           round(w * 0.88), round(h * 0.88)))  # fmt: skip
        if native:
            n_px = max(8, round(native * 0.88))
            inner = cv2.resize(inner, (n_px, n_px), interpolation=cv2.INTER_AREA)
        blobs.append(
            Blob(rect, cv2.resize(inner, (CROP, CROP), interpolation=cv2.INTER_AREA), ring)
        )
    blobs.sort(key=lambda b: b.rect[0])
    if entry is not None:
        entry["args"] = args
        entry["blobs"] = [Blob(b.rect, b.crop.copy(), b.ring.copy()) for b in blobs]
    return blobs


def corner_mark_ink(crop_bgr: np.ndarray, background_lab: np.ndarray) -> np.ndarray | None:
    """Color of a point-value mark in either right-hand corner, if there is one."""
    size = crop_bgr.shape[0]
    lab = to_lab(crop_bgr)
    dist = lab_distance(lab, background_lab)
    zone = np.zeros(dist.shape, bool)
    x0, x1 = round(size * 0.6), round(size * 0.94)
    zone[round(size * 0.06) : round(size * 0.42), x0:x1] = True
    zone[round(size * 0.58) : round(size * 0.94), x0:x1] = True
    marked = zone & (dist > 20)
    if marked.sum() < 3:
        return None
    return median_over(lab[marked]).astype(np.float32)
