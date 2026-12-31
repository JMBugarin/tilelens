"""The game draws its own things over the board and beside the rack: the bag of tiles with its
number and its speech bubble, in the color of a rack tile. They never become a question, and
never a letter."""

import copy
import random

import cv2
import gameui
import numpy as np
import pytest

from tilelens.capture.source import CallableSource
from tilelens.rules.profile import demo_profile, load_profile
from tilelens.state.controller import LiveController
from tilelens.synth.render import TENTATIVE, render
from tilelens.synth.scenes import random_scene
from tilelens.synth.themes import THEMES
from tilelens.synth.views import ViewSpec, random_view, render_view, with_appearance
from tilelens.vision.autoread import ViewReader, calibrate_auto
from tilelens.vision.cells import lies_across
from tilelens.vision.evaluate import calibrate_on, truth_rack
from tilelens.vision.recognizer import UNSEEN, Calibration, Recognizer

LOOKS = {
    "as the game draws it": {},
    "moving": {"turn": 9},
    "small": {"scale": 1.0},
    "large": {"scale": 2.3},
}
VIEWS = ((1.0, 0, 150), (1.7, -600, -350), (0.8, 60, 250), (0.65, 300, 300))


class NoSearch:
    def submit(self, *a, **k): ...
    def cancel(self): ...
    def poll(self):
        return []


def new_reader():
    profile = load_profile(gameui.FIXTURES / "growing-profile.toml")
    return ViewReader(Calibration.load(gameui.FIXTURES / "calibration.json"), profile)


def rack_of(reading):
    return "".join(("*" if t.uncertain else "") + (t.letter or "?") for t in reading.rack)


def tiles(reading, clean):
    """The letters that are read, and the squares that are not clear, numbered as in the clean
    picture. A large board repeats, so a view of a part of it can get other numbers."""
    first, letters, unclear = clean.grid, {}, set()
    for r, row in enumerate(reading.cells):
        for c, cell in enumerate(row):
            x, y = reading.grid.cell_center(r, c)
            square = int((y - first.y0) // first.pitch_y), int((x - first.x0) // first.pitch_x)
            if cell.uncertain:
                unclear.add(square)
            elif cell.letter:
                letters[square] = cell.letter
    return letters, unclear


def watch(reader, frames):
    """Run the live loop over frames of 0.1 s; return all that it asked, and the loop."""
    now, asked = [0.0], []
    shown = [None]
    loop = LiveController(
        CallableSource(lambda: shown[0]),
        reader,
        NoSearch(),
        reader.profile,
        "words",
        clock=lambda: now[0],
        on_update=lambda snap: asked.extend(snap.unsure),
    )
    for frame in frames:
        shown[0] = frame
        now[0] += 0.1
        loop.tick()
    return asked, loop


@pytest.mark.parametrize("taken", [(), (0, 1), (1, 2, 4, 5, 6), (0, 1, 2, 3, 4, 5), range(7)])
def test_the_bag_beside_the_board_is_not_in_the_rack(taken):
    """With few tiles in the rack, the bag is the largest thing in a rack tile's color."""
    screen = gameui.screen(taken=taken)
    asked, loop = watch(new_reader(), [screen] * 12)
    left = "".join(ch for i, ch in enumerate("ANJAIKW") if i not in taken)
    assert rack_of(loop.last_reading) == left
    assert asked == []


@pytest.mark.parametrize("taken", [(0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 5), range(7)])
def test_the_last_tiles_are_found_when_the_game_changes_its_size(taken):
    """The game gets smaller in a capture of the same size, or the player zooms: the bag is still
    no tile."""
    whole = gameui.screen()
    h, w = whole.shape[:2]
    left = "".join(ch for i, ch in enumerate("ANJAIKW") if i not in taken)
    for change in (0.85, 0.7, "zoom"):
        reader = new_reader()
        assert rack_of(reader.read(whole)) == "ANJAIKW"
        assert rack_of(reader.read(gameui.screen(taken=taken))) == left
        if change == "zoom":
            screen = gameui.screen(*VIEWS[2], taken=taken)
        else:
            small = cv2.resize(gameui.screen(taken=taken), None, fx=change, fy=change)
            screen = np.zeros_like(whole)
            y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
            screen[y : y + small.shape[0], x : x + small.shape[1]] = small
        for _ in range(3):
            assert rack_of(reader.read(screen)) == left, change


@pytest.mark.parametrize("taken", [(0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 5)])
def test_a_tile_is_larger_under_the_pointer(taken):
    reader = new_reader()
    reader.read(gameui.screen())
    screen = gameui.screen(taken=taken)
    x, y = gameui.RACK_AT[0] + 24 + round(6 * 112.8), gameui.RACK_AT[1] + 14
    tile = cv2.resize(screen[y : y + 112, x - 3 : x + 104], None, fx=1.15, fy=1.15)
    h, w = tile.shape[:2]
    top, side = y + 56 - h // 2, x + 50 - w // 2
    screen[top : top + h, side : side + w] = tile
    left = "".join(ch for i, ch in enumerate("ANJAIKW") if i not in taken)
    assert rack_of(reader.read(screen)) == left


@pytest.mark.parametrize("at", [(1000, 1500), (860, 1420), (1200, 1560), (1500, 1470)])
def test_the_bag_over_the_rack_hides_tiles_but_is_none(at):
    reader = new_reader()
    reader.read(gameui.screen(bag_at=None))
    for look in LOOKS.values():
        for taken in ((), (0, 3, 5), (2, 3, 4, 5, 6)):
            screen = gameui.screen(bag_at=at, look=gameui.bag(**look), taken=taken)
            tiles = rack_of(reader.read(screen))
            left = [ch for i, ch in enumerate("ANJAIKW") if i not in taken]
            assert "*" not in tiles and all(ch in left for ch in tiles), (look, taken, tiles)


def scanned(theme):
    profile = with_appearance(demo_profile("demo_garden"), theme)
    first = random_scene(1000, theme=theme, cell=40, tentative=False, min_turn=8)
    img, labels = render_view(first, ViewSpec())
    return ViewReader(calibrate_auto(img, profile, truth_rack(labels)), profile)


def test_the_panel_says_that_a_rack_tile_is_covered():
    """The bag lies over J and A, and its bubble hides the feet of K and W. A panel covers a corner
    of P and the top of Q."""
    reader = new_reader()
    reader.read(gameui.screen(bag_at=None))
    asked, loop = watch(reader, [gameui.screen(bag_at=(1200, 1560))] * 12)
    assert rack_of(loop.last_reading) == "ANI" and asked == []
    assert loop.snapshot.notice == "4 rack tiles are partly covered; plays leave them out."

    scene = random_scene(5610, theme="apricot", cell=44, tentative=False, min_turn=6)
    img, labels = render_view(scene, random_view(random.Random(5610), (1600, 1000)))
    _, loop = watch(scanned("apricot"), [img] * 12)
    assert "Q" in truth_rack(labels) and "Q" not in rack_of(loop.last_reading)
    assert "2 rack tiles are partly covered" in loop.snapshot.notice


def covered(img, tile, side, share):
    """Something gray lies over a part of a rack tile, from one of its sides."""
    x, y, w, h = tile
    d = round(share * h)
    part = {
        "left": np.s_[y - 8 : y + h + 8, x - 9 : x + d],
        "right": np.s_[y - 8 : y + h + 8, x + w - d : x + w + 9],
        "top": np.s_[y - 60 : y + d, x - 6 : x + w + 6],
        "bottom": np.s_[y + h - d : y + h + 60, x - 6 : x + w + 6],
    }
    img = img.copy()
    img[part[side]] = 60
    return img


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
def test_no_rack_tile_that_is_covered_in_part_is_left_out_without_a_word(side):
    reader, clean = new_reader(), gameui.screen(bag_at=None)
    places = [t.rect for t in reader.read(clean).rack]
    for slot in (0, 3, 6):
        for share in (0.12, 0.2, 0.3, 0.6):
            reading = reader.read(covered(clean, places[slot], side, share))
            assert len(reading.rack) + reading.rack_covered == 7, (slot, share, rack_of(reading))


def test_a_cover_that_moves_a_little_does_not_stop_the_plays():
    """The smaller cover leaves enough of the N to see that something lies over it, and the larger
    one does not. The rack is AJAIKW both times."""
    clean = gameui.screen(bag_at=None)
    tile = new_reader().read(clean).rack[1].rect
    looks = [covered(clean, tile, "right", share) for share in (0.18, 0.21)]
    assert {rack_of(new_reader().read(look)) for look in looks} == {"AJAIKW"}
    _, loop = watch(new_reader(), looks * 10)
    assert loop.searches_started and "covered" in loop.snapshot.notice


@pytest.mark.parametrize("look", LOOKS)
@pytest.mark.parametrize("view", VIEWS, ids=lambda v: f"zoom {v[0]}")
def test_the_bag_over_the_board_is_no_tile(view, look):
    clean = new_reader().read(gameui.screen(*view, bag_at=None))
    truth, _ = tiles(clean, clean)
    reader = new_reader()
    for at in gameui.spots(8, 7, *view):
        reading = reader.read(gameui.screen(*view, bag_at=at, look=gameui.bag(**LOOKS[look])))
        letters, unclear = tiles(reading, clean)
        assert letters.items() <= truth.items(), at
        assert unclear <= truth.keys(), at


def test_the_bag_over_a_board_that_moves_is_no_question():
    """The bag stays in its place on the screen while the player pans and zooms."""
    reader, look = new_reader(), gameui.bag(1.2)
    for step in range(12):
        view = (1.0 + 0.04 * step, -30 * step, 150 + 4 * step)
        clean = new_reader().read(gameui.screen(*view, bag_at=None))
        truth, _ = tiles(clean, clean)
        frame = gameui.screen(*view, bag_at=(560, 620), look=look)
        for _ in range(2):
            letters, unclear = tiles(reader.read(frame), clean)
            assert letters.items() <= truth.items() and unclear <= truth.keys()
    questions, loop = watch(new_reader(), [frame] * 12)
    assert loop.last_reading.visible and questions == []


def test_a_label_that_shows_through_a_tile_is_no_part_of_its_letter():
    """The "2W" of a square stays visible on a played tile. At some sizes it joined the letter,
    and all the suggested letters were wrong."""
    clean = new_reader().read(gameui.screen(0.65, 300, 300, bag_at=None))
    truth, _ = tiles(clean, clean)
    for at in ((773, 626), (871, 746)):
        reading = new_reader().read(gameui.screen(0.65, 300, 300, bag_at=at))
        letters, unclear = tiles(reading, clean)
        assert letters.items() <= truth.items() and not unclear


def drawn(theme, seed):
    scene = random_scene(seed, theme=theme, cell=44, tentative=False, min_turn=8)
    for scan in ("by hand", "automatic"):
        if scan == "by hand":
            profile = demo_profile("demo_garden")
            reader = Recognizer(calibrate_on(theme, [1000, 1001], 44), profile)
            yield (*render(scene), reader)
        elif theme in ("slate", "harbor", "mosaic", "apricot"):
            profile = with_appearance(demo_profile("demo_garden"), theme)
            first = random_scene(1000, theme=theme, cell=40, tentative=False, min_turn=8)
            img, labels = render_view(first, ViewSpec())
            reader = ViewReader(calibrate_auto(img, profile, truth_rack(labels)), profile)
            yield (*render_view(scene, ViewSpec()), reader)


@pytest.mark.parametrize("theme", THEMES)
def test_a_bag_on_a_drawn_board_is_no_tile(theme):
    """In the color of the drawn tiles, with both readers."""
    rng, asked = random.Random(theme), []
    for img, labels, reader in drawn(theme, 1):
        grid = reader.read(img).grid
        for size in (0.8, 1.2, 1.9) * 3:
            look = gameui.bag(size * grid.pitch_x / 60, THEMES[theme].tile, bubble=False)
            x = rng.uniform(grid.x0 - look.shape[1] / 2, grid.x0 + grid.pitch_x * grid.cols - 20)
            y = rng.uniform(grid.y0, grid.y0 + grid.pitch_y * grid.rows - 20)
            screen = img.copy()
            gameui.lay(screen, look, (round(x), round(y)))
            for r, row in enumerate(reader.read(screen).cells):
                for c, cell in enumerate(row):
                    tile = labels["board"][r][c]
                    if cell.uncertain:
                        asked += [] if tile else [(type(reader), x, y, r, c, cell)]
                    elif cell.letter:
                        assert tile and cell.letter == tile["letter"], (x, y, r, c, cell)
    # by hand, a square's own label beside the bag can look like a blank tile
    assert len(asked) <= 1 and all(reader is Recognizer for reader, *_ in asked), asked


def test_a_row_of_played_tiles_is_not_the_rack():
    """On a zoomed board the played tiles are larger than the rack, and in the same color."""
    profile = with_appearance(demo_profile("demo_garden"), "slate")
    first = random_scene(1000, theme="slate", cell=40, tentative=False, min_turn=8)
    img, labels = render_view(first, ViewSpec())
    cal = calibrate_auto(img, profile, truth_rack(labels))
    for seed in (*range(6), 103, 104, 106, 107):
        scene = random_scene(seed, theme="slate", cell=48, tentative=False, min_turn=8)
        size = ((700, 470), (960, 640))[seed % 2]
        img, labels = render_view(scene, random_view(random.Random(seed), size))
        slots = labels["view"]["rack_slots"]
        for tile in ViewReader(copy.deepcopy(cal), profile).read(img).rack:
            x, y = tile.rect[0] + tile.rect[2] / 2, tile.rect[1] + tile.rect[3] / 2
            assert any(a <= x <= a + w and b <= y <= b + h for a, b, w, h in slots), (seed, tile)


@pytest.mark.parametrize("theme", ["slate", "harbor"])
def test_small_rack_tiles_with_round_corners_are_tiles(theme):
    """They fill less of their box than large ones, but more than the bag does."""
    img, labels = render(random_scene(21, theme=theme, cell=24))
    reader = Recognizer(calibrate_on(theme, [1000, 1001, 1002], 24), demo_profile("demo_garden"))
    assert "".join(t.letter or "?" for t in reader.read(img).rack) == truth_rack(labels)


def test_tiles_that_touch_do_not_lie_over_each_other():
    """Tiles that were just placed are larger than their squares, so they touch. Some themes draw
    an outline around them."""
    pairs = 0
    sizes = {"mosaic": 36, "apricot": 36, "candy": 48, "ember": 52, "harbor": 44, "meadow": 44}
    for theme, size in sizes.items():
        reader = Recognizer(calibrate_on(theme, [1000, 1001], size), demo_profile("demo_garden"))
        for seed in (1, 2, 3):
            scene = random_scene(seed, theme=theme, cell=size, tentative=True)
            img, labels = render(scene)
            reading = reader.read(img)
            placed = {
                (r, c)
                for r, row in enumerate(labels["board"])
                for c, tile in enumerate(row)
                if tile and tile["state"] == TENTATIVE
            }
            pairs += sum((r, c + 1) in placed or (r + 1, c) in placed for r, c in placed)
            for r, c in placed:
                assert lies_across(img, reading.grid.cell_rect(r, c)) is None
                assert reading.cells[r][c].letter == labels["board"][r][c]["letter"]
    assert pairs >= 12


@pytest.mark.parametrize(
    "theme, seed, size, square",
    [("apricot", 8002, (480, 340), (5, 0)), ("apricot", 8003, (480, 340), (10, 0)),
     ("meadow", 8001, (700, 470), (1, 10)), ("meadow", 8002, (700, 470), (5, 1))],
)  # fmt: skip
def test_the_border_and_the_next_tile_do_not_lie_over_a_tile(theme, seed, size, square):
    """White tiles beside the white border, and tiles where the squares are found a little beside
    them: nothing hides them, so they are read or asked about."""
    scene = random_scene(seed, theme=theme, cell=48, tentative=False, min_turn=10)
    img, labels = render_view(scene, ViewSpec(size))
    asked, loop = watch(scanned(theme), [img] * 12)
    assert labels["view"]["visible"][square[0]][square[1]]
    letter = labels["board"][square[0]][square[1]]["letter"]
    known = loop.snapshot.board.cells[square[0]][square[1]]
    assert ("cell", square) in [q[:2] for q in asked] or known == (letter, False)


def test_a_calibration_by_hand_reads_the_tiles_at_the_border():
    reader = Recognizer(calibrate_on("mosaic", [1100, 1101, 1102], 24), demo_profile("demo_garden"))
    for seed in (8000, 8003):
        img, labels = render(
            random_scene(seed, theme="mosaic", cell=24, tentative=False, min_turn=10)
        )
        for row, truth in zip(reader.read(img).cells, labels["board"], strict=True):
            for cell, tile in zip(row, truth, strict=True):
                assert not tile or cell.uncertain or cell.letter == tile["letter"]


def test_a_letter_that_looks_unlike_every_font_is_asked_about():
    """Slanted, or with a corner of its label: it is on the color of a tile, or it has a value."""
    for seed, square, blank in ((8001, (5, 12), False), (8002, (8, 9), True)):
        scene = random_scene(seed, theme="ember", cell=48, tentative=False, min_turn=10)
        img, labels = render_view(scene, ViewSpec((640, 440)))
        tile = labels["board"][square[0]][square[1]]
        assert (tile["letter"], tile["blank"]) == ("A", blank)
        asked, _ = watch(scanned("ember"), [img] * 12)
        assert ("cell", square) in [q[:2] for q in asked]
    reader = Recognizer(calibrate_on("mosaic", [1100, 1101, 1102], 24), demo_profile("demo_garden"))
    scene = random_scene(8001, theme="mosaic", cell=24, tentative=False, min_turn=10)
    img, labels = render(scene)
    assert labels["board"][3][9]["letter"] == "T" and reader.read(img).cells[3][9].uncertain


def test_a_covered_tile_is_a_wall_and_a_known_one_stays_known():
    """The bag comes to lie over a tile: the tile was read before, so nothing is asked."""
    clear, covered = gameui.screen(bag_at=None), gameui.screen(bag_at=(900, 560))
    asked, loop = watch(new_reader(), [clear] * 12 + [covered] * 12)
    hidden = loop.last_reading.covered_cells
    assert hidden and asked == []
    for r, c in hidden:
        assert loop.snapshot.board.cells[r][c] == loop.memory.tiles[r, c][:2]
    _, late = watch(new_reader(), [covered] * 12)
    hidden = late.last_reading.covered_cells
    assert hidden and all(late.snapshot.board.is_unknown(r, c) for r, c in hidden)


def test_a_popup_in_the_color_of_the_square_hides_the_tile_under_it():
    """It looks like an empty square, but its color goes on across the edges."""
    profile = with_appearance(demo_profile("demo_garden"), "meadow")
    first = random_scene(1000, theme="meadow", cell=40, tentative=False, min_turn=8)
    img, labels = render_view(first, ViewSpec())
    cal = calibrate_auto(img, profile, truth_rack(labels))
    scene = random_scene(40, theme="meadow", cell=48, tentative=False, min_turn=8)
    img, labels = render_view(scene, random_view(random.Random(40), (960, 640)))
    assert labels["board"][7][3]
    assert ViewReader(cal, profile).read(img).cells[7][3].state == UNSEEN


def test_the_fixture_shows_the_bag():
    bag = cv2.imread(str(gameui.FIXTURES / "bag.png"), cv2.IMREAD_UNCHANGED)
    assert bag.shape[2] == 4 and 0 < (bag[:, :, 3] == 0).mean() < 0.9
