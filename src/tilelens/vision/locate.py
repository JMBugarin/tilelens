"""Find the board in a frame from the colors of its empty squares.

Works when the board is zoomed, panned, partly off screen or covered by other interface
elements: the visible pattern of premium squares is registered against the profile's layout.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import cv2
import numpy as np

from tilelens.rules.profile import Profile
from tilelens.vision.cells import to_lab
from tilelens.vision.grid import Grid

COLOR_MATCH = 14.0
MIN_CELLS = 12


class BoardNotFound(RuntimeError):
    pass


@dataclass
class BoardView:
    grid: Grid
    visible: np.ndarray
    match_rate: float
    margin: float
    cells_used: int
    extent: tuple[int, int, int, int] | None = None  # first and last row and column of the board
    canvas: tuple[float, float, float, float] = (0.0, 0.0, 1e9, 1e9)
    span: tuple[int, int, int, int] | None = None  # the stretch of squares that was measured
    seen: tuple[int, int, int, int] | None = None  # and that of all measurements in this view
    stayed: bool = False  # the board is where it was in the last view

    @property
    def visible_count(self) -> int:
        return int(self.visible.sum())

    @property
    def full(self) -> bool:
        r0, c0, r1, c1 = self.extent or (0, 0, *(n - 1 for n in self.visible.shape))
        return bool(self.visible[r0 : r1 + 1, c0 : c1 + 1].all())


class Fit(NamedTuple):
    """One size and position of the squares in a frame, and how well the board fits there."""

    lines: float  # how well the grid lines fit
    pitch: float
    x0: float
    y0: float
    lattice: np.ndarray
    places: list[tuple[int, int]]  # layout index of the first square
    hits: float  # premium squares that fit
    premium: float  # and all of them
    margin: float
    home: tuple[int, int] | None  # its place if the board did not move

    @property
    def match_rate(self) -> float:
        return self.hits / self.premium

    @property
    def stayed(self) -> bool:
        return self.home in self.places

    @property
    def clear(self) -> bool:
        return self.match_rate >= 0.6 and self.margin >= 0.25

    @property
    def sure(self) -> bool:
        """Three of four squares fit somewhere by chance, so few squares must all fit."""
        return self.clear and (self.hits >= 5 or self.hits == self.premium or self.stayed)


def _drop_blocks(lattice: np.ndarray, layout: np.ndarray, plain: int) -> np.ndarray:
    """Premium-colored areas wider than one square are interface panels, not squares."""

    def same_neighbours(grid):
        g = np.pad(grid, 1, constant_values=-9)
        core = g[1:-1, 1:-1]
        return (
            (core == g[:-2, 1:-1]) | (core == g[2:, 1:-1]) | (core == g[1:-1, :-2])
            | (core == g[1:-1, 2:])
        ) & (core != plain) & (core >= 0)  # fmt: skip

    if same_neighbours(layout).any():
        return lattice
    out = lattice.copy()
    out[same_neighbours(lattice)] = -1
    return out


def _palette(profile: Profile):
    app = profile.appearance
    if app is None:
        raise BoardNotFound("the profile has no [appearance] section")
    keys = sorted(app.squares)
    bgr = np.array([app.squares[k] for k in keys], np.uint8).reshape(-1, 1, 3)
    lab = to_lab(bgr).reshape(-1, 3)
    return keys, lab


def _aliases(lab: np.ndarray) -> np.ndarray:
    """Squares whose colors cannot be told apart share one class."""
    alias = np.arange(len(lab))
    for i in range(len(lab)):
        for j in range(i):
            if alias[j] == j and np.linalg.norm(lab[i] - lab[j]) < COLOR_MATCH:
                alias[i] = j
                break
    return alias


def _layout_classes(profile: Profile, keys: list[str]) -> np.ndarray:
    index = {k: i for i, k in enumerate(keys)}
    legend_char = {}
    raw_layout = profile.layout_chars or profile.raw.get("board", {}).get("layout", [])
    out = np.full((profile.height, profile.width), index["."], np.int32)
    for r, line in enumerate(raw_layout):
        for c, ch in enumerate(line):
            legend_char[(r, c)] = ch
            out[r, c] = index.get(ch, index["."])
    return out


def _class_integral(cls: np.ndarray, n_classes: int) -> np.ndarray:
    """Integral image with one channel per class: pixel counts of any box by four lookups."""
    onehot = (cls[:, :, None] == np.arange(n_classes, dtype=cls.dtype)).astype(np.uint8)
    return cv2.integral(onehot)


def _cell_counts(integral, xs, ys, pitch, inset):
    """Per-class pixel counts in the inset box of every lattice cell."""
    xa = np.round(xs + inset * pitch).astype(int)
    xb = np.round(xs + (1 - inset) * pitch).astype(int)
    ya = np.round(ys + inset * pitch).astype(int)
    yb = np.round(ys + (1 - inset) * pitch).astype(int)
    ya_c, yb_c, xa_r, xb_r = ya[:, None], yb[:, None], xa[None, :], xb[None, :]
    counts = integral[yb_c, xb_r] - integral[ya_c, xb_r] - integral[yb_c, xa_r]
    counts += integral[ya_c, xa_r]
    area = np.maximum(1, (xb_r - xa_r) * (yb_c - ya_c))
    return counts.astype(np.float32), area.astype(np.float32)


def _lattice_score(integral, shape, pitch, fx, fy, inset=0.12):
    H, W = shape
    xs = np.arange(fx, W - pitch, pitch)
    ys = np.arange(fy, H - pitch, pitch)
    if len(xs) < 2 or len(ys) < 2:
        return -1.0, None, xs, ys
    counts, area = _cell_counts(integral, xs, ys, pitch, inset)
    purity = counts.max(axis=-1) / area
    pure = purity >= 0.85
    return float(pure.sum() + 0.1 * purity.sum()), (counts, area, pure), xs, ys


def _comb(fp: np.ndarray, grid: np.ndarray, pitch: float, phase: float) -> float:
    stop = len(fp) - 1
    on = np.interp(np.arange(phase, stop, pitch), grid, fp)
    off = np.interp(np.arange(phase + pitch / 2, stop, pitch), grid, fp)
    if len(on) and len(off):
        return float(np.add.reduce(on) / len(on) - np.add.reduce(off) / len(off))
    return 0.0


def _smooth(profile: np.ndarray, sigma: float) -> np.ndarray:
    k = max(1, int(sigma * 3))
    xs = np.arange(-k, k + 1, dtype=np.float32)
    kern = np.exp(-(xs**2) / (2 * max(0.7, sigma) ** 2))
    return np.convolve(profile, kern / kern.sum(), mode="same")


def _comb_estimates(fp: np.ndarray, slope: np.ndarray, pitch: float, phases: np.ndarray):
    """Comb scores of all phases at once, good to about 1e-11; _comb gives the exact values.

    None when a count of samples sits so close to a whole number that arange could count it
    the other way."""
    stop = len(fp) - 1
    starts = (phases, phases + pitch / 2)
    spans = [(stop - s) / pitch for s in starts]
    if any((np.abs(q - np.rint(q)) < 1e-9).any() for q in spans):
        return None
    counts = [np.ceil(q) for q in spans]
    width = int(max(c.max() for c in counts))
    if width <= 0:
        return np.zeros(len(phases))
    steps = np.arange(width) * pitch
    means = []
    for s, n in zip(starts, counts, strict=True):
        x = s[:, None] + steps[None, :]
        j = np.minimum(x.astype(np.intp), stop - 1)
        v = fp[j] + slope[j] * (x - j)
        v[np.arange(width)[None, :] >= n[:, None]] = 0.0
        means.append(v.sum(axis=1) / np.maximum(n, 1.0))
    both = (counts[0] > 0) & (counts[1] > 0)
    return np.where(both, means[0] - means[1], 0.0)


def _best_phase(profile: np.ndarray, pitch: float, step: float = 0.25) -> tuple[float, float]:
    """The phase with the strongest comb and its score; of equal scores, the last phase wins.

    All phases are estimated together; those within the estimate's error of the best are
    then scored exactly, so the result is the same as scoring every phase one by one."""
    sm = _smooth(profile, pitch * 0.05)
    phases = np.arange(0, pitch, step)
    fp = sm.astype(np.float64)
    if len(fp) < 3 or len(phases) < 2:
        grid = np.arange(len(fp), dtype=np.float64)
        best = max((_comb(fp, grid, pitch, ph), ph) for ph in phases)
        return best[1], best[0]
    slope = np.diff(fp)
    est = _comb_estimates(fp, slope, pitch, phases)
    grid = np.arange(len(fp), dtype=np.float64)
    if est is None:
        near = range(len(phases))
    else:
        tol = 1e-10 * (1.0 + float(np.abs(slope).max()) + float(np.abs(fp).max()))
        near = np.flatnonzero(est >= est.max() - tol)
    best = max((_comb(fp, grid, pitch, phases[i]), phases[i]) for i in near)
    return best[1], best[0]


def _fit_lattices(cls, n_classes, px, py, extent, known=None):
    """Lattice fits for the strongest grid rhythm and its multiples and fractions, and for the
    size that is known from the last look."""
    H, W = cls.shape
    integral = _class_integral(cls, n_classes)
    px = px / (px.mean() + 1e-6)
    py = py / (py.mean() + 1e-6)

    def evaluate(p):
        fx, cx = _best_phase(px, p, max(0.25, p / 40))
        fy, cy = _best_phase(py, p, max(0.25, p / 40))
        _, data, _, _ = _lattice_score(integral, (H, W), p, fx, fy, inset=0.1)
        if data is None:
            return -1.0, fx, fy
        return max(0.0, cx + cy) * (0.7 + 0.3 * float(data[2].mean())), fx, fy

    def refine(p, spread=0.03, n=25):
        return max(
            ((*evaluate(q), q) for q in p * (1 + np.linspace(-spread, spread, n))),
            key=lambda t: t[0],
        )

    # at least four whole squares must fit across the board area in view
    lo = 8.0
    hi = max(lo * 1.5, extent / 4.5)
    grid_p = np.exp(np.arange(np.log(lo), np.log(hi), 0.006))
    curve = []
    for p in grid_p:
        _, cx = _best_phase(px, p, max(0.5, p / 24))
        _, cy = _best_phase(py, p, max(0.5, p / 24))
        curve.append(cx + cy)
    curve = np.array(curve)
    peaks = [
        i for i in range(1, len(curve) - 1) if curve[i] >= curve[i - 1] and curve[i] >= curve[i + 1]
    ]
    if not peaks or curve[max(peaks, key=lambda i: curve[i])] <= 0:
        raise BoardNotFound("no grid found")
    # few lines fit at long periods, so chance alignments score high there; rank both ways
    weighted = curve * np.sqrt(extent / grid_p)
    order = (
        sorted(peaks, key=lambda i: -weighted[i])[:6] + sorted(peaks, key=lambda i: -curve[i])[:4]
    )
    pitches: list[float] = []
    for i in order:
        if curve[i] <= 0:
            continue
        # lines through the middle of each square show up as half the true period
        for q in (float(grid_p[i]), 2 * float(grid_p[i])):
            if q <= hi and all(abs(q - o) / o > 0.03 for o in pitches):
                pitches.append(q)
    fits = []
    for q in (*pitches, *([known] if known else [])):
        sc, fx, fy, p = refine(q, 0.008, 9)
        if sc <= 0:
            continue
        _, data, _, _ = _lattice_score(integral, (H, W), p, fx, fy, inset=0.25)
        if data is None:
            continue
        counts, area, _ = data
        purity = counts.max(axis=-1) / area
        lattice = np.where(purity >= 0.6, counts.argmax(axis=-1), -1).astype(np.int32)
        fits.append((sc, p, fx, fy, lattice))
    return fits


def _register(lattice, layout, plain, n_classes, period=None):
    """Offsets (layout index of lattice cell 0,0) that match the premium squares.

    With a repeating layout the same pattern fits at offsets one period apart. Those are
    returned together (best first) and the margin is measured against the best offset that is
    not one of them, so a repeating board is not mistaken for an unclear one. Also returned: how
    many premium squares fit, and of how many.
    """
    nrows, ncols = lattice.shape
    R, C = layout.shape
    pad_r, pad_c = nrows, ncols
    padded = np.full((R + 2 * pad_r, C + 2 * pad_c), -2, np.int32)
    padded[pad_r : pad_r + R, pad_c : pad_c + C] = layout
    inside = (padded >= 0).astype(np.float32)
    score = np.zeros((padded.shape[0] - nrows + 1, padded.shape[1] - ncols + 1), np.float32)
    premium_hits = np.zeros_like(score)
    premium_total = 0.0
    for k in range(n_classes):
        templ = (lattice == k).astype(np.float32)
        count = float(templ.sum())
        if count == 0:
            continue
        hit = cv2.matchTemplate((padded == k).astype(np.float32), templ, cv2.TM_CCORR)
        if k == plain:
            inside_hits = cv2.matchTemplate(inside, templ, cv2.TM_CCORR)
            score += hit - (inside_hits - hit)
        else:
            score += 3.0 * (hit - (count - hit))
            premium_hits += hit
            premium_total += count
    if premium_total < 4:
        return None
    # Binary masks give whole counts. Remove TM_CCORR roundoff before comparing offsets
    # or applying the match and margin thresholds.
    np.rint(score, out=score)
    np.rint(premium_hits, out=premium_hits)
    flat = score.ravel()
    best = int(np.argmax(flat))
    by, bx = np.unravel_index(best, score.shape)
    top = float(flat[best])
    candidates = [(int(by) - pad_r, int(bx) - pad_c)]
    if period is not None:
        pr, pc = period
        ys, xs = np.mgrid[0 : score.shape[0], 0 : score.shape[1]]
        same = ((ys - by) % pr == 0) & ((xs - bx) % pc == 0)
        near = same & (score >= top - 3.0)
        found = np.argwhere(near)
        candidates = [(int(y) - pad_r, int(x) - pad_c) for y, x in found]
        candidates.sort(key=lambda o: o != (int(by) - pad_r, int(bx) - pad_c))
        others = np.where(same, -np.inf, score).ravel()
    else:
        others = flat.copy()
        others[best] = -np.inf
    second = float(others.max()) if others.size else -np.inf
    margin = (top - second) / (3.0 * premium_total)
    return candidates, float(premium_hits[by, bx]), premium_total, margin


def classify_pixels(lab: np.ndarray, palette_lab: np.ndarray) -> np.ndarray:
    """Index of the nearest palette color per pixel, -1 where none is within COLOR_MATCH."""
    planes = [np.ascontiguousarray(lab[:, :, i]) for i in range(3)]
    best = np.full(lab.shape[:2], np.inf, np.float32)
    cls = np.zeros(lab.shape[:2], np.int32)
    d = np.empty_like(best)
    t = np.empty_like(best)
    for k, color in enumerate(palette_lab):
        # the same float32 operations in the same order as norm over the channel axis
        np.subtract(planes[0], color[0], out=d)
        np.multiply(d, d, out=d)
        np.subtract(planes[1], color[1], out=t)
        np.multiply(t, t, out=t)
        np.add(d, t, out=d)
        np.subtract(planes[2], color[2], out=t)
        np.multiply(t, t, out=t)
        np.add(d, t, out=d)
        np.sqrt(d, out=d)
        closer = d < best
        np.copyto(best, d, where=closer)
        cls[closer] = k
    cls[best > COLOR_MATCH] = -1
    return cls


@dataclass
class BoardHint:
    """What is already known about the board, to settle which copy of a repeating pattern a
    view shows: where tiles were last seen (layout indices), and where the board was."""

    tiles: frozenset = frozenset()
    grid: Grid | None = None


STRICT_PLAIN = 4.5  # Lab distance within which a square shows its own plain color
BACKGROUND = 6.0  # Lab distance within which a square shows the board's background
FLAT = 3.0  # spread of the lightness in a square that shows only background
DRAWN = 10.0  # and in one that shows a letter
STRICT_PREMIUM = 18.0  # premium squares carry a label, which shifts their average color
STAR_MIN, STAR_MAX = 0.03, 0.55


def _canvas(mask: np.ndarray, scale: float, W: int, H: int) -> tuple[float, float, float, float]:
    """Bounding box (full-frame pixels) of the area where board colors are common."""
    colfrac, rowfrac = mask.mean(axis=0), mask.mean(axis=1)
    # relative to the strongest line, so a beige video tile below the canvas is left out
    cols = colfrac > max(0.05, 0.35 * colfrac.max())
    rows = rowfrac > max(0.05, 0.35 * rowfrac.max())
    if not cols.any() or not rows.any():
        return 0.0, 0.0, float(W), float(H)
    xs, ys = np.nonzero(cols)[0], np.nonzero(rows)[0]
    return (
        float(xs.min()) / scale,
        float(ys.min()) / scale,
        float(xs.max() + 1) / scale,
        float(ys.max() + 1) / scale,
    )


def _lab_integrals(lab: np.ndarray) -> list[np.ndarray]:
    return [cv2.integral(lab[:, :, k].astype(np.float64)) for k in range(3)]


def _violet_integral(small: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    violet = ((hsv[:, :, 0] >= 118) & (hsv[:, :, 0] <= 158) & (hsv[:, :, 1] >= 70)
              & (hsv[:, :, 2] >= 90))  # fmt: skip
    return cv2.integral(violet.astype(np.float64))


def _survey(lab_ii, violet_ii, shape_px, palette_lab, plain, ox, oy, pitch, shape):
    """Per lattice cell: does it show an empty square's own color, and how violet is it."""
    rows, cols = shape
    H, W = shape_px
    xs = np.arange(ox, W - pitch, pitch)[:cols]
    ys = np.arange(oy, H - pitch, pitch)[:rows]
    inset = 0.15
    xa = np.round(xs + inset * pitch).astype(int)
    xb = np.round(xs + (1 - inset) * pitch).astype(int)
    ya = np.round(ys + inset * pitch).astype(int)
    yb = np.round(ys + (1 - inset) * pitch).astype(int)
    XA, YA = np.meshgrid(xa, ya)
    XB, YB = np.meshgrid(xb, yb)
    area = np.maximum(1, (XB - XA) * (YB - YA)).astype(np.float32)

    def mean_of(ii):
        return (ii[YB, XB] - ii[YA, XB] - ii[YB, XA] + ii[YA, XA]) / area

    mean = np.stack([mean_of(ii) for ii in lab_ii], axis=-1)
    d_all = np.linalg.norm(mean[:, :, None, :] - palette_lab[None, None, :, :], axis=3)
    nearest = d_all.argmin(axis=2)
    dist = d_all.min(axis=2)
    limit = np.where(nearest == plain, STRICT_PLAIN, STRICT_PREMIUM)
    return dist < limit, mean_of(violet_ii)


SPARSE = 2  # fewer squares than this in a line are strays
MIN_SHOWN = 3  # tiles of another game can be on fewer squares of known ones by chance


def _dense_run(counts: np.ndarray) -> tuple[int, int]:
    """The stretch of rows (or columns) that holds the board: where empty squares are common.

    A few stray squares elsewhere (a panel's plain-colored corner) do not extend it. A line
    with few squares (something covers part of it) belongs to the board, and so does a line
    with none if a dense one follows it within two lines; a sparse stretch that never gets
    dense again does not."""
    top = float(counts.max())
    peak = int(counts.argmax())
    sparse = max(SPARSE, 0.2 * top)
    dense = 0.5 * top

    def walk(step):
        edge, i = peak, peak + step
        while 0 <= i < len(counts):
            if counts[i] >= sparse:
                edge = i
            elif not any(
                0 <= i + k * step < len(counts) and counts[i + k * step] >= dense for k in (1, 2)
            ):
                break
            i += step
        return edge

    return walk(-1), walk(1)


def _star_cells(strict, frac):
    """Cells with a little violet that are not part of a large violet panel."""
    out = []
    big = frac >= 0.55
    near_big = cv2.dilate(big.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    for i, j in np.argwhere((frac >= STAR_MIN) & (frac <= STAR_MAX) & ~near_big):
        out.append((int(i), int(j)))
    return out


def _choose_offset(cands, strict, frac, drawn, profile, hint, board_box, home, last):
    """Among offsets that fit equally well because the pattern repeats, the one the board's
    content points to: tiles seen before, the star on the start square, a tile on it. The board
    stays where it was (home) unless squares that had tiles show there that they are empty. If
    nothing tells the offsets apart, the one nearest to the last place counts."""
    rows, cols = strict.shape
    row, col = last or ((profile.height - 1 - rows) / 2, (profile.width - 1 - cols) / 2)
    stars = _star_cells(strict, frac)
    starts = set(profile.start_squares)
    known = hint.tiles if hint is not None else frozenset()
    rmin, rmax, cmin, cmax = board_box
    best = None
    for r0, c0 in cands:
        if (
            r0 + rmin < 0
            or c0 + cmin < 0
            or r0 + rmax >= profile.height
            or c0 + cmax >= profile.width
        ):
            continue
        sc = 3.0 + len(known) if (r0, c0) == home else 0.0
        for r, c in known:
            i, j = r - r0, c - c0
            if not (0 <= i < rows and 0 <= j < cols) or strict[i, j] == drawn[i, j]:
                continue  # out of view, under a window, or a tile in the color of a square
            if strict[i, j]:
                sc -= 2.0
            elif rmin <= i <= rmax and cmin <= j <= cmax:  # not one of the signs around the board
                sc += 1.0
        if not known:
            for i, j in stars:
                sc += 6.0 if (i + r0, j + c0) in starts else -3.0
            for sr, scol in starts:
                i, j = sr - r0, scol - c0
                if 0 <= i < rows and 0 <= j < cols:
                    sc += 1.0 if not strict[i, j] else -1.0
        sc -= 0.001 * ((r0 - row) ** 2 + (c0 - col) ** 2)
        if best is None or sc > best[0]:
            best = (sc, (r0, c0))
    return best[1] if best else cands[0]


def _last_place(grid: Grid | None, x0, y0, pitch, shape) -> tuple[float, float] | None:
    """Row and column of a lattice's first square in the grid of the last look. They are compared
    in the middle, since the size of a few squares is not exact."""
    if grid is None:
        return None
    row, col = (
        (start + n / 2 * pitch - first) / size - n / 2
        for start, n, first, size in zip(
            (y0, x0), shape, (grid.y0, grid.x0), (grid.pitch_y, grid.pitch_x), strict=True
        )
    )
    return row, col


def _home(grid: Grid | None, x0, y0, pitch, shape) -> tuple[int, int] | None:
    """The place of a lattice if its squares are squares of this grid."""
    if grid is None or abs(grid.pitch_x - pitch) > 0.03 * pitch:
        return None
    r, c = _last_place(grid, x0, y0, pitch, shape)
    near = max(abs(r - round(r)), abs(c - round(c))) < 0.15
    return (round(r), round(c)) if near else None


def _periods_off(ends, profile: Profile, axis: int) -> int:
    """How far to move a place where the layout does not lie between these ends. A board only
    grows, so its edges are never inside its layout."""
    first, last = profile.expand, profile.expand + profile.core[axis] - 1
    short, over = last - ends[axis + 2], ends[axis] - first
    period = profile.period[axis]
    return -(-short // period) if short > 0 else min(0, -over // period)


def _measure(lab, scale, grid, canvas, profile, palette_lab, keys, lab_ii=None):
    """The board's extent (first and last row and column) from how squares look on screen.

    A square counts when its average color is its own empty color. The span is the dense stretch
    of such squares. A board without room to grow has the size of its layout. For one that can
    grow, a side of the span is the board's edge if the next line shows only background, and
    nothing beyond it looks like the board. Any other side is open: the board may go on there.
    """
    H, W = lab.shape[:2]
    rows, cols = profile.height, profile.width
    whole = (0, 0, rows - 1, cols - 1)
    pitch = grid.pitch_x * scale
    xs = (grid.x0 + np.arange(cols) * grid.pitch_x) * scale
    ys = (grid.y0 + np.arange(rows) * grid.pitch_y) * scale
    inset = 0.15
    xa, xb = (
        np.round(xs + inset * pitch).astype(int),
        np.round(xs + (1 - inset) * pitch).astype(int),
    )
    ya, yb = (
        np.round(ys + inset * pitch).astype(int),
        np.round(ys + (1 - inset) * pitch).astype(int),
    )
    cx0, cy0, cx1, cy1 = (v * scale for v in canvas)
    tol = 0.02 * pitch
    col_ok = (xa >= 0) & (xb <= W) & (xs >= cx0 - tol) & (xs + pitch <= cx1 + tol)
    row_ok = (ya >= 0) & (yb <= H) & (ys >= cy0 - tol) & (ys + pitch <= cy1 + tol)
    xa_c, xb_c = np.clip(xa, 0, W), np.clip(xb, 0, W)
    ya_c, yb_c = np.clip(ya, 0, H), np.clip(yb, 0, H)
    XA, YA = np.meshgrid(xa_c, ya_c)
    XB, YB = np.meshgrid(xb_c, yb_c)
    area = np.maximum(1, (XB - XA) * (YB - YA)).astype(np.float32)
    mean = np.zeros((rows, cols, 3), np.float32)
    for k, ii in enumerate(lab_ii if lab_ii is not None else _lab_integrals(lab)):
        mean[:, :, k] = (ii[YB, XB] - ii[YA, XB] - ii[YB, XA] + ii[YA, XA]) / area
    classes = _layout_classes(profile, keys)
    d = np.linalg.norm(mean - palette_lab[classes], axis=2)
    limit = np.where(classes == keys.index("."), STRICT_PLAIN, STRICT_PREMIUM)
    on_screen = row_ok[:, None] & col_ok[None, :]
    strict = (d < limit) & on_screen
    if not strict.any():
        return whole, whole
    in_row, in_col = strict.sum(axis=1), strict.sum(axis=0)
    rlo, rhi = _dense_run(in_row)
    clo, chi = _dense_run(in_col)
    span = (rlo, clo, rhi, chi)
    if not profile.expand:
        return whole, span
    # the background around the board: what the empty screen far outside it looks like
    rr, cc = np.mgrid[0:rows, 0:cols]
    flat = on_screen & ~strict & (_spread(lab[:, :, 0], xs, ys, pitch) < FLAT)
    far = flat & ((rr < rlo - 3) | (rr > rhi + 3) | (cc < clo - 3) | (cc > chi + 3))
    bg = np.median(mean[far], axis=0) if int(far.sum()) >= 12 else None

    def is_edge(cells, beyond):
        cells = cells & on_screen
        if bg is None or int(cells.sum()) < 3 or (beyond >= SPARSE).any():
            return False
        close = np.linalg.norm(mean[cells] - bg, axis=1) < BACKGROUND
        return float((close & flat[cells]).mean()) >= 0.6

    in_cols = (cc >= clo) & (cc <= chi)
    in_rows = (rr >= rlo) & (rr <= rhi)
    bounds = (
        rlo if is_edge(in_cols & (rr == rlo - 1), in_row[:rlo]) else 0,
        clo if is_edge(in_rows & (cc == clo - 1), in_col[:clo]) else 0,
        rhi if is_edge(in_cols & (rr == rhi + 1), in_row[rhi + 1 :]) else rows - 1,
        chi if is_edge(in_rows & (cc == chi + 1), in_col[chi + 1 :]) else cols - 1,
    )
    return bounds, span


def _spread(light: np.ndarray, xs: np.ndarray, ys: np.ndarray, pitch: float) -> np.ndarray:
    """How much the lightness varies in each square, up to its grid lines."""
    H, W = light.shape
    total, squares = cv2.integral2(light)
    xa, xb = (np.clip(np.round(xs + k * pitch).astype(int), 0, W) for k in (0.06, 0.94))
    ya, yb = (np.clip(np.round(ys + k * pitch).astype(int), 0, H) for k in (0.06, 0.94))
    XA, YA = np.meshgrid(xa, ya)
    XB, YB = np.meshgrid(xb, yb)
    area = np.maximum(1, (XB - XA) * (YB - YA))
    mean, power = (
        (ii[YB, XB] - ii[YA, XB] - ii[YB, XA] + ii[YA, XA]) / area for ii in (total, squares)
    )
    return np.sqrt(np.maximum(0, power - mean**2))


def measure_extent(frame: np.ndarray, profile: Profile, view: BoardView, work_width: int = 1200):
    """Re-measure the board's extent in a frame where it has not moved (it may have grown). A
    window that cut the canvas may be gone, so the canvas is measured again too."""
    keys, palette_lab = _palette(profile)
    H, W = frame.shape[:2]
    s = min(1.0, work_width / W)
    small = cv2.resize(frame, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    lab, canvas = to_lab(small), view.canvas
    if _cuts(canvas, view, W, H):
        canvas = _canvas(classify_pixels(lab, palette_lab) >= 0, s, W, H)
    return *_measure(lab, s, view.grid, canvas, profile, palette_lab, keys), canvas


def _cuts(canvas, view: BoardView, W: int, H: int) -> bool:
    """A part of the board is on the screen but not on the canvas."""
    r0, c0, r1, c1 = view.extent
    (x0, y0, w, h), (x1, y1, _, _) = view.grid.cell_rect(r0, c0), view.grid.cell_rect(r1, c1)
    return bool(
        canvas[0] > max(0, x0) + w / 2
        or canvas[1] > max(0, y0) + h / 2
        or canvas[2] < min(W, x1 + w) - w / 2
        or canvas[3] < min(H, y1 + h) - h / 2
    )


def with_extent(view: BoardView, measured, profile: Profile) -> BoardView:
    """The same view with its visible squares recomputed for a new measurement.

    Only squares in the stretch where empty squares were found are read; the bounds say where
    the board ends, which can lie beyond what is visible. In one view a board only grows: an edge
    holds until squares show beyond it, and one inside the squares seen before is a window's."""
    extent, span, canvas = measured
    seen = view.seen or span
    if view.extent is not None:
        ends = (0, 0, profile.height - 1, profile.width - 1)
        out = (-1, -1, 1, 1)
        extent = tuple(
            old if (old != end and way * now <= way * old) or way * new < way * was else new
            for way, end, old, new, now, was in zip(
                out, ends, view.extent, extent, span, seen, strict=True
            )
        )
    seen = (*map(min, seen[:2], span[:2]), *map(max, seen[2:], span[2:]))
    grid = view.grid
    cx0, cy0, cx1, cy1 = canvas
    tol = 0.02 * grid.pitch_x
    visible = np.zeros((profile.height, profile.width), bool)
    for r in range(span[0], span[2] + 1):
        for c in range(span[1], span[3] + 1):
            x, y, w, h = grid.cell_rect(r, c)
            visible[r, c] = (
                x >= cx0 - tol and y >= cy0 - tol and x + w <= cx1 + tol and y + h <= cy1 + tol
            )
    return replace(view, visible=visible, extent=extent, canvas=canvas, span=tuple(span), seen=seen)


def locate_board(
    frame: np.ndarray, profile: Profile, work_width: int = 1200, hint: BoardHint | None = None
) -> BoardView:
    keys, palette_lab = _palette(profile)
    H, W = frame.shape[:2]
    s = min(1.0, work_width / W)
    small = cv2.resize(frame, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    lab = to_lab(small)
    H_s, W_s = lab.shape[:2]
    alias = _aliases(palette_lab)
    cls = classify_pixels(lab, palette_lab)
    cls = np.where(cls >= 0, alias[np.maximum(cls, 0)], -1).astype(np.int32)
    mask = cls >= 0
    if mask.mean() < 0.03:
        raise BoardNotFound("no board colors in view")

    ys, xs = np.nonzero(mask)
    y0, y1 = np.percentile(ys, [1, 99]).astype(int)
    x0, x1 = np.percentile(xs, [1, 99]).astype(int)
    chroma = np.hypot(lab[:, :, 1], lab[:, :, 2])
    white = ((lab[:, :, 0] > 93) & (chroma < 7)).astype(np.float32)
    region = np.zeros_like(white)
    region[y0 : y1 + 1, x0 : x1 + 1] = 1
    near_board = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    lines = white * near_board * region
    px = lines.sum(axis=0) / max(1, y1 - y0)
    py = lines.sum(axis=1) / max(1, x1 - x0)
    if px.max() < 0.2 or py.max() < 0.2:
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        px = (np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) * mask)[y0 : y1 + 1].sum(axis=0)
        py = (np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)) * mask)[:, x0 : x1 + 1].sum(axis=1)
    layout = alias[_layout_classes(profile, keys)].astype(np.int32)
    plain = int(alias[keys.index(".")])
    plain_key = keys.index(".")
    fits = []
    lab_ii = _lab_integrals(lab)
    violet_ii = _violet_integral(small)
    grid = hint.grid if hint is not None else None
    for score, pitch_c, fx, fy, lattice in _fit_lattices(
        cls, len(keys), px, py, min(x1 - x0, y1 - y0), grid and grid.pitch_x * s
    ):
        if int((lattice >= 0).sum()) < MIN_CELLS:
            continue
        # only squares that show an empty square's own color take part: the background around
        # the board and anything lying over it must not be matched against the layout
        strict, _ = _survey(
            lab_ii, violet_ii, (H_s, W_s), palette_lab, plain_key, fx, fy, pitch_c, lattice.shape
        )
        # plain squares must show the plain color exactly (the background around the board
        # looks almost the same); premium squares are recognised by their own color
        lattice = np.where(strict | (lattice != plain), lattice, -1)
        if int((lattice >= 0).sum()) < MIN_CELLS:
            continue
        lattice = _drop_blocks(lattice, layout, plain)
        reg = _register(lattice, layout, plain, len(keys), profile.period)
        if reg is None:
            continue
        home = _home(grid, fx / s, fy / s, pitch_c / s, lattice.shape)
        fits.append(Fit(score, pitch_c, fx, fy, lattice, *reg, home))
    if not fits:
        raise BoardNotFound("too few board squares visible")
    best = max(fits, key=lambda f: f.match_rate + f.margin + 0.5 * f.stayed)
    if not best.clear:
        raise BoardNotFound(
            f"board pattern not recognized (match {best.match_rate:.2f}, margin {best.margin:.2f})"
        )
    if not best.sure:
        raise BoardNotFound("too few board squares visible")
    # squares a few percent too small or large can fit as well: the grid lines decide
    near = (0.04 if best.stayed else 0.12) * best.pitch
    best = max(
        (f for f in fits if f.sure and abs(f.pitch - best.pitch) <= near), key=lambda f: f.lines
    )
    pitch, ox, oy, lattice, home = best.pitch, best.x0, best.y0, best.lattice, best.home
    match_rate, margin, used = best.match_rate, best.margin, int((lattice >= 0).sum())
    strict, frac = _survey(
        lab_ii, violet_ii, (H_s, W_s), palette_lab, plain_key, ox, oy, pitch, lattice.shape
    )
    if strict.any():
        rlo, rhi = _dense_run(strict.sum(axis=1))
        clo, chi = _dense_run(strict.sum(axis=0))
        box = (rlo, rhi, clo, chi)
    else:
        box = (0, lattice.shape[0] - 1, 0, lattice.shape[1] - 1)
    xs, ys = ox + np.arange(strict.shape[1]) * pitch, oy + np.arange(strict.shape[0]) * pitch
    drawn = _spread(lab[:, :, 0], xs, ys, pitch) > DRAWN
    last = _last_place(grid, ox / s, oy / s, pitch / s, lattice.shape)
    r0, c0 = _choose_offset(best.places, strict, frac, drawn, profile, hint, box, home, last)
    canvas = _canvas(mask, s, W, H)

    grid = Grid(
        (ox - c0 * pitch) / s,
        (oy - r0 * pitch) / s,
        pitch / s,
        pitch / s,
        profile.height,
        profile.width,
        match_rate,
    )

    # the board's extent: measured on the squares themselves, so a board that has grown, or
    # that is hidden in part, is judged by what is there rather than by the layout alone
    def measure(grid):
        return _measure(lab, s, grid, canvas, profile, palette_lab, keys, lab_ii)

    (extent, span), stayed = measure(grid), (r0, c0) == home
    known = hint.tiles if hint is not None else ()
    shown = sum((r0 + i, c0 + j) in known for i, j in np.argwhere(drawn))
    for axis in (0, 1) if profile.expand else ():
        by = _periods_off(span, profile, axis) * profile.period[axis]
        if not by or _periods_off([end + by for end in span], profile, axis):
            continue
        # A whole layout is in view, but this place cuts it. So the board did not grow that far,
        # unless its tiles are here, and even then its edges cannot be inside the layout.
        y, x = (0, by) if axis else (by, 0)
        other = replace(grid, x0=grid.x0 - x * grid.pitch_x, y0=grid.y0 - y * grid.pitch_y)
        there = measure(other)
        edges = [end - by for end in there[0]]
        if not (stayed or shown >= MIN_SHOWN) or _periods_off(edges, profile, axis):
            grid, (extent, span), stayed = other, there, False
    hidden = np.zeros((profile.height, profile.width), bool)
    base = BoardView(grid, hidden, match_rate, margin, used, stayed=stayed)
    return with_extent(base, (extent, span, canvas), profile)
