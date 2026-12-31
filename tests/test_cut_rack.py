"""Covers from each side over one to seven rack tiles.

The claim for each cut tile: it is out of the rack, or it asks, or it shows its right letter and the
cover hides at most 2 % of the ink of that letter. No tile beside the cover gets a wrong letter.
If the reader saw the whole rack before and the cover hides at most 90 % of each tile, it counts at
least as many tiles as are out. At the first look nothing tells how many tiles there are
when most of them are cut, and a letter that the calibration never saw can be wrong if the cover
takes only a thin line of every tile."""

import copy
import functools
import random
from dataclasses import dataclass, replace

import cv2
import gameui
import numpy as np
import pytest
from test_covered_rack import drawn
from test_game_interface import covered as cover_part
from test_game_interface import new_reader, scanned
from test_not_a_tile import rack_screen

from tilelens.synth.scenes import random_scene
from tilelens.synth.views import ViewSpec, _rack_strip, render_view
from tilelens.vision.autoread import _covered_by
from tilelens.vision.cells import lab_distance, to_lab
from tilelens.vision.grid import Grid
from tilelens.vision.locate import BoardView
from tilelens.vision.recognizer import Reading

THEMES = ("slate", "apricot", "meadow", "ember", "harbor", "mosaic")
WORDS = ("AEIRTSN", "QGCEBRP", "HIJKLMN", "OSTUVWX", "YZADFEQ")
SIZES = (20, 21, 23, 26, 29, 32, 36, 41, 47, 54, 62, 72, 84, 98, 115)
SHARES = (5, 7, 10, 12, 15, 18, *range(20, 96, 5))
SIDES = ("left", "right", "top", "bottom")
COLORS = ("tile", "board", "contrast")
HISTORIES = ("first", "after", "kept")


@dataclass(frozen=True)
class Cover:
    theme: str
    word: str
    size: int
    slots: tuple[int, ...]
    side: str
    share: int
    color: str
    past: int  # how far it goes past the edge of the tile, in hundredths
    history: str


def random_cover(rng: random.Random, themes=THEMES) -> Cover:
    count = rng.randint(1, 7)
    first = rng.randint(0, 7 - count)
    return Cover(
        rng.choice(themes),
        rng.choice(WORDS),
        rng.choice(SIZES),
        tuple(range(first, first + count)),
        rng.choice(SIDES),
        rng.choice(SHARES),
        rng.choice(COLORS),
        rng.choice((0, 5, 9)),
        rng.choice(HISTORIES),
    )


@functools.lru_cache(maxsize=512)
def picture(theme: str, word: str, size: int):
    """A picture, the places and letters of its tiles, the ink of each letter, and the readers."""
    if theme == "real":
        word, f = "ANJAIKW", size / 99
        how = cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR
        img = cv2.resize(gameui.screen(bag_at=None), None, fx=f, fy=f, interpolation=how)
        base, first = new_reader(), new_reader()
        view = base.locate(img)
    else:
        scene = random_scene(5, theme=theme, cell=48, tentative=False, min_turn=8)
        scene.rack = list(word)
        img, labels = render_view(
            scene, ViewSpec((1500, 1000), 1.4, (0.5, 0.45), [], round(size * 1.31) / 1000)
        )
        base, first, at = scanned_copy(theme), scanned_copy(theme), labels["view"]
        grid = Grid(at["x0"], at["y0"], at["pitch"], at["pitch"], 15, 15)
        view = BoardView(grid, np.array(at["visible"]), 1.0, 1.0, 100)
    rack = [base._read_rack(img, view) for _ in range(2)][-1]
    slots = [t.rect for t in rack] if theme == "real" else [tuple(r) for r in at["rack_slots"]]
    kept = copy.copy(base)
    kept.keep_rack(Reading([], rack, view.grid, True, 0.0), img.shape[1::-1])
    readers = {"first": first, "after": base, "kept": kept}
    return img, slots, word, [ink_of(img, r) for r in slots], readers, (view, rack)


@functools.cache
def _scanned(theme):
    return scanned(theme)


def scanned_copy(theme):
    return copy.deepcopy(_scanned(theme))


def ink_of(img, rect):
    x, y, w, h = rect
    lab = to_lab(img[y : y + h, x : x + w])
    far = lab_distance(lab, lab[h // 2, round(0.11 * w)]) > 25
    _, labels, stats, centers = cv2.connectedComponentsWithStats(far.astype(np.uint8))
    middle = [
        i
        for i, at in enumerate(centers)
        if i and stats[i, 2] < 0.8 * w and np.all(np.abs(at / (w, h) - 0.5) < 0.2)
    ]
    full = np.zeros(img.shape[:2], bool)
    full[y : y + h, x : x + w] = np.isin(labels, middle)
    return full


def covered(case: Cover):
    """The picture with the cover, and the share of the ink of each cut letter that it hides."""
    img, slots, _, inks, *_ = picture(case.theme, case.word, case.size)
    x, y, w, h = slots[0]
    past = max(2, round(case.past * h / 100)) if case.past else 0
    color = {
        "tile": img[y + h // 2, x + round(0.11 * w)],
        "board": img[y + h // 2, (x + w + slots[1][0]) // 2],
        "contrast": np.array((60, 60, 60) if case.theme != "slate" else (60, 60, 200)),
    }[case.color]
    out, hidden = img.copy(), np.zeros(img.shape[:2], bool)
    for k in case.slots:
        x, y, w, h = slots[k]
        d = max(1, round(case.share * (w if case.side in ("left", "right") else h) / 100))
        x0, y0, x1, y1 = x - past, y - past, x + w + past, y + h + past
        if case.side == "left":
            x1 = x + d
        elif case.side == "right":
            x0 = x + w - d
        elif case.side == "top":
            y1 = y + d
        else:
            y0 = y + h - d
        if case.side in ("top", "bottom") and k + 1 in case.slots:
            x1 = slots[k + 1][0]
        hidden[y0:y1, x0:x1] = True
    out[hidden] = color
    return out, {k: (inks[k] & hidden).sum() / max(1, inks[k].sum()) for k in case.slots}


def at_slot(tile, slot) -> bool:
    return all(
        abs(tile.rect[i] + tile.rect[i + 2] / 2 - slot[i] - slot[i + 2] / 2) < slot[2] / 2
        for i in (0, 1)
    )


KINDS = ("out", "asked", "right", "right_cut", "wrong", "old", "absent")
BESIDE = ("lost", "other_wrong", "other_old", "other_absent")


def judge(case: Cover) -> dict[str, int]:
    """What became of the tiles in this picture, judged by the letters that were drawn. An old
    mistake is one that the reader also makes in the whole picture. An absent tile is one that it
    finds in neither."""
    _, slots, word, _, readers, (view, whole) = picture(case.theme, case.word, case.size)
    img, hidden = covered(case)
    reader = copy.copy(readers[case.history])
    rack = reader._read_rack(img, view)
    n = dict.fromkeys((*KINDS, *BESIDE), 0)
    for k in range(7):
        now, before = (next((t for t in at if at_slot(t, slots[k])), None) for at in (rack, whole))
        clear = now is not None and not now.uncertain
        wrong = clear and now.letter != word[k]
        old = wrong and before and (before.letter, before.uncertain) == (now.letter, False)
        if k not in hidden:
            if now is None:
                n["lost" if before else "other_absent"] += 1
            elif wrong:
                n["other_old" if old else "other_wrong"] += 1
        elif now is None:
            n["out" if before else "absent"] += 1
        elif not clear:
            n["asked"] += 1
        elif wrong:
            n["old" if old else "wrong"] += 1
        else:
            n["right_cut" if hidden[k] > 0.02 else "right"] += 1
    n["elsewhere"] = sum(not any(at_slot(t, slot) for slot in slots) for t in rack)
    n["counted"] = int(reader.last_rack_covered)
    return n


def answers(n: dict[str, int]) -> bool:
    return not (n["wrong"] or n["right_cut"] or n["other_wrong"] or n["old"])


@pytest.mark.parametrize("theme", [*THEMES, "real"])
def test_no_cut_tile_gives_a_wrong_letter(theme):
    rng = random.Random(theme)
    kinds = [(rng.choice(WORDS), size) for size in rng.sample(SIZES[:8], 3) + rng.sample(SIZES, 2)]
    cases = [replace(random_cover(rng, (theme,)), word=w, size=s) for w, s in kinds * 24]
    results = [(case, judge(case)) for case in cases]
    assert [(case, n) for case, n in results if not answers(n)] == []
    seen = [(case, n) for case, n in results if case.history != "first" and case.share <= 90]
    seen = [(case, n) for case, n in seen if n["out"]]
    assert len(seen) > 45
    assert [(case, n) for case, n in seen if n["counted"] < n["out"]] == []
    # a whole tile that is left out beside the cover is counted too
    assert [(case, n) for case, n in seen if n["counted"] > n["out"] + n["lost"] + 1] == []


def cover(theme, word, size, slots, side, share, color="contrast", past=5, history="after"):
    return Cover(theme, word, size, tuple(slots), side, share, color, past, history)


@pytest.mark.parametrize("theme,size", [("real", 99), ("harbor", 41), ("slate", 72)])
@pytest.mark.parametrize("slots", [range(4), range(7)])
@pytest.mark.parametrize("side", ["top", "bottom"])
@pytest.mark.parametrize("share", [6, 10, 15])
def test_a_bar_over_most_of_the_rack(theme, size, slots, side, share):
    n = judge(cover(theme, "HIJKLMN", size, slots, side, share))
    assert (n["out"], n["counted"], n["lost"]) == (len(slots), len(slots), 0)


@pytest.mark.parametrize("slots", [(0, 1), range(4), range(7)])
@pytest.mark.parametrize("share", [8, 12])
def test_a_bar_at_the_first_look(slots, share):
    n = judge(cover("slate", "AEIRTSN", 54, slots, "top", share, history="first"))
    assert (n["out"], n["counted"]) == (len(slots), len(slots))


@pytest.mark.parametrize(
    "case",
    [
        *(cover("apricot", "AEIRTSN", 26, (k,), "left", 50, "tile") for k in (3, 6)),
        *(
            cover("apricot", "OSTUVWX", 26, (k,), "top", s, "tile")
            for k in (1, 4)
            for s in (70, 90)
        ),
        cover("harbor", "HIJKLMN", 21, range(7), "bottom", 75, "tile"),
        cover("harbor", "HIJKLMN", 21, (4,), "bottom", 75, "tile", 0),
        cover("harbor", "AEIRTSN", 21, (3,), "right", 60, "tile", 0, "first"),
        cover("harbor", "YZADFEQ", 21, range(7), "right", 90, "tile", 0),
        cover("apricot", "AEIRTSN", 23, range(7), "left", 95, "tile", 0, "first"),
        cover("slate", "YZADFEQ", 41, range(7), "right", 95, "tile", 0, "first"),
    ],
)
def test_a_cover_in_the_color_of_small_tiles(case):
    n = judge(case)
    assert n["out"] + n["asked"] == len(case.slots) and answers(n)


def look(reader, img, slots, view):
    """The places without a tile in the rack, and the number of tiles that the panel names."""
    rack = reader._read_rack(img, view)
    out = [k for k, slot in enumerate(slots) if not any(at_slot(t, slot) for t in rack)]
    return out, reader.last_rack_covered


@pytest.mark.parametrize(
    "case",
    [
        cover("real", "HIJKLMN", 29, range(3, 7), "bottom", 30, "tile"),
        cover("real", "HIJKLMN", 29, range(1, 7), "bottom", 15, "tile", 0),
        *(cover("meadow", "AEIRTSN", 23, range(7), "left", s, "tile", 9) for s in (25, 60)),
        *(cover("slate", "OSTUVWX", 62, range(6), "top", s, "tile", 9) for s in (10, 45)),
    ],
)
def test_one_bar_that_joins_the_tiles_counts_each_of_them(case):
    for history in ("after", "kept"):
        n = judge(replace(case, history=history))
        assert n["out"] == len(case.slots) and n["counted"] == n["out"] + n["lost"]


@pytest.mark.parametrize("theme,size", [("real", 62), ("slate", 47), ("harbor", 84)])
@pytest.mark.parametrize("color", COLORS)
def test_a_wide_bar_that_slides_over_the_rack_and_away(theme, size, color):
    img, slots, *_, readers, (view, _) = picture(theme, "AEIRTSN", size)
    reader = copy.copy(readers["after"])
    x, y, w, h = slots[0]
    paint = {
        "tile": img[y + h // 2, x + round(0.11 * w)],
        "board": img[y + h // 2, (x + w + slots[1][0]) // 2],
        "contrast": (60, 60, 200),
    }[color]
    end = slots[6][0] + w
    for step in range(15):
        left = round(x - 2.3 * w + step * (end - x + 2.4 * w) / 14)
        frame, hidden = img.copy(), np.zeros(img.shape[1], bool)
        hidden[max(0, left) : max(0, left + round(2.2 * w))] = True
        frame[y - 9 : y + h + 9, hidden] = paint
        out, counted = look(reader, frame, slots, view)
        share = [hidden[a : a + b].mean() for a, _, b, _ in slots]
        assert counted >= sum(0 < share[k] <= 0.9 for k in out), step
        assert counted <= len(out), step
        assert color == "tile" or all(share[k] for k in out), step
    assert (out, counted) == ([], 0)


@pytest.mark.parametrize("theme", ["slate", "meadow", "harbor"])
@pytest.mark.parametrize("color", COLORS)
def test_a_tile_that_was_cut_from_the_first_look_is_counted_with_the_others(theme, color):
    """One is cut at first, and then a bar comes over it and three whole ones."""
    first = cover(theme, "AEIRTSN", 62, (1,), "top", 15, color)
    _, slots, *_, readers, (view, _) = picture(theme, first.word, first.size)
    reader = copy.copy(readers["first"])
    assert look(reader, covered(first)[0], slots, view) == ([1], 1)
    for share in (15, 35, 60):
        img, _ = covered(replace(first, slots=(1, 2, 3, 4), share=share))
        out, counted = look(reader, img, slots, view)
        assert set(out) >= {1, 2, 3, 4} and counted == len(out), share


def test_a_place_without_a_tile_is_not_counted_when_something_covers_it():
    img, slots = drawn("slate", 5, range(7), (1500, 1000), zoom=1.4, center=(0.5, 0.45))
    now, _ = drawn("slate", 5, (0, 1, 3, 6), (1500, 1000), zoom=1.4, center=(0.5, 0.45))
    reader = scanned("slate")
    view = reader.read(img).view
    for frame in (img, now):
        out, counted = look(reader, frame, slots, view)
        assert counted == 0
    assert out == [2, 4, 5]
    x, y, w, h = slots[2]
    paint = now[slots[0][1] + h // 2, slots[0][0] + round(0.11 * w)]
    now[y + h // 2 : y + h + 9, x : slots[3][0] + w + 3] = paint
    out, counted = look(reader, now, slots, view)
    assert (out, counted) == ([2, 3, 4, 5], 1)


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("keep", [(3,), (0, 6), (0, 1, 2)])
def test_a_rack_of_few_tiles_is_counted(theme, keep):
    img, slots = drawn(
        theme, 5, keep, (1500, 1000), zoom=1.4, center=(0.5, 0.45), rack_height=0.082
    )
    reader = scanned(theme)
    view = reader.read(img).view
    assert len(reader.read(img).rack) == len(keep)
    for side in SIDES:
        for share in (0.12, 0.35, 0.7):
            look = copy.copy(reader)
            rack = look._read_rack(cover_part(img, slots[keep[-1]], side, share), view)
            assert (len(rack), look.last_rack_covered) == (len(keep) - 1, 1), (side, share)


@pytest.mark.parametrize("theme", ["slate", "meadow"])
@pytest.mark.parametrize("share", [0.06, 0.12, 0.2])
def test_a_played_tile_level_with_a_covered_rack_is_not_in_it(theme, share):
    img, slots = drawn(theme, 5, (1, 2, 4, 5), (1500, 1000))
    reader = scanned(theme)
    assert len(reader.read(img).rack) == 4
    for slot in (1, 2, 4, 5):
        img = cover_part(img, slots[slot], "top", share)
    reading = reader.read(img)
    assert (reading.rack, reading.rack_covered) == ([], 4)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("slot", [1, 3, 6])
def test_a_covered_sign_stays_no_tile(side, slot):
    img, reader = rack_screen(slot=slot), new_reader()
    first = reader.read(img)
    reader.learn(img, first, {}, {slot: ""})
    for share in (0.05, 0.2, 0.35, 0.5, 0.7, 0.9):
        frame = cover_part(img, first.rack[slot].rect, side, share)
        look = copy.copy(reader)
        rack = look._read_rack(frame, first.view)
        assert (len(rack), look.last_rack_covered) == (6, 0), share


@pytest.mark.parametrize("theme", ["ember", "meadow", "slate", "harbor"])
def test_no_free_square_beside_the_rack_is_hidden(theme):
    """The rack lies over the edge of the board, and what is beside the board can have the color of
    its backing. A quarter of a tile is the margin where the backing can not be told from that."""
    for i, keep in enumerate([(0, 1, 2), (2, 3), (0, 6), (1, 3, 5, 6), range(7)] * 6):
        rng = random.Random(f"{theme}-{i}")
        size = rng.choice([(960, 640), (1100, 800), (1280, 720), (1500, 1000)])
        center = rng.uniform(0.1, 0.9), rng.uniform(0.6, 1.0)
        spec = ViewSpec(size, rng.uniform(0.8, 1.3), center, [], rng.randint(34, 100) / size[1])
        scene = random_scene(9000 + i, theme=theme, cell=48, tentative=False, min_turn=8)
        scene.rack = ["E" if k in keep else None for k in range(7)]
        img, labels = render_view(scene, spec)
        strip = _rack_strip(scene)
        high = max(8, round(size[1] * spec.rack_height))
        wide = round(strip.shape[1] * high / strip.shape[0])
        left, top = (size[0] - wide) // 2, size[1] - high - round(size[1] * 0.02)
        view = labels["view"]
        x0, y0, pitch = view["x0"], view["y0"], view["pitch"]
        rects = [tuple(map(int, view["rack_slots"][k])) for k in keep]
        past = 0
        for r, c in np.argwhere(
            _covered_by(img, Grid(x0, y0, pitch, pitch, 15, 15), 15, 15, rects)
        ):
            x, y = x0 + c * pitch, y0 + r * pitch
            past = max(past, x - left - wide, left - x - pitch, top - y - pitch)
        assert past <= 0.25 * rects[0][3], i
