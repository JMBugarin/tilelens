import random
from dataclasses import replace

import numpy as np
import pytest

from tilelens.capture.source import CallableSource
from tilelens.rules.profile import demo_profile
from tilelens.state.controller import LiveController
from tilelens.synth.game import FakeGame
from tilelens.synth.render import RECENT
from tilelens.synth.scenes import demo_engine, random_scene
from tilelens.synth.views import ViewSpec, random_view, render_view, with_appearance
from tilelens.vision.autoread import ViewReader, add_screen, calibrate_auto
from tilelens.vision.locate import BoardNotFound, locate_board
from tilelens.vision.recognizer import UNSEEN, CalibrationError

THEME = "apricot"


@pytest.fixture(scope="module")
def profile():
    return with_appearance(demo_profile("demo_garden"), THEME)


def rack_text(labels):
    return "".join("?" if t["blank"] else t["letter"] for t in labels["rack"] if t)


@pytest.fixture(scope="module")
def calibration(profile):
    first = None
    for seed in (1000, 1001, 1002, 1003, 1004, 1005):
        scene = random_scene(seed, theme=THEME, cell=40, tentative=False, min_turn=8)
        img, labels = render_view(scene, ViewSpec())
        if first is None:
            first = calibrate_auto(img, profile, rack_text(labels))
        else:
            add_screen(first, img, profile, rack_text(labels))
    return first


def test_appearance_from_theme(profile):
    assert profile.appearance.squares["."] is not None
    assert len(profile.appearance.squares) == 1 + len(profile.raw["board"]["legend"])


@pytest.mark.parametrize("seed", range(24))
def test_locate_partial_views(profile, seed):
    rng = random.Random(seed)
    scene = random_scene(seed, theme=THEME, cell=40, tentative=False)
    img, labels = render_view(scene, random_view(rng))
    truth = labels["view"]
    try:
        view = locate_board(img, profile)
    except BoardNotFound:
        assert np.array(truth["visible"]).sum() < 40
        return
    assert abs(view.grid.pitch_x - truth["pitch"]) / truth["pitch"] < 0.02
    assert abs(view.grid.x0 - truth["x0"]) < 0.15 * truth["pitch"]
    assert abs(view.grid.y0 - truth["y0"]) < 0.15 * truth["pitch"]


def test_light_letters_are_not_taken_for_blanks():
    profile = with_appearance(demo_profile("demo_garden"), "harbor")
    img, labels = render_view(
        random_scene(1000, theme="harbor", cell=40, tentative=False, min_turn=8), ViewSpec()
    )
    reader = ViewReader(calibrate_auto(img, profile, rack_text(labels)), profile)
    normal = 0
    for seed in range(1, 11):
        scene = random_scene(seed, theme="harbor", cell=48, tentative=False, min_turn=8)
        img, labels = render_view(scene, ViewSpec())
        for row, truths in zip(reader.read(img).cells, labels["board"], strict=True):
            for cell, truth in zip(row, truths, strict=True):
                if truth and cell.letter and not cell.blank_unsure:
                    assert cell.blank == truth["blank"]
                    normal += not truth["blank"]
    assert normal >= 8


class NoSearch:
    def submit(self, *position) -> None: ...

    def cancel(self) -> None: ...

    def poll(self) -> list:
        return []


@pytest.mark.parametrize(
    ("theme", "seed", "width"),
    [("ember", 1, 463), ("ember", 12, 463), ("ember", 16, 555), ("ember", 34, 463)],
)
def test_the_label_of_a_square_is_no_letter_with_a_value(theme, seed, width):
    """A "2L" or "3L" on an empty square: the L is not the value of a tile with a Z or an I."""
    profile = with_appearance(demo_profile("demo_garden"), theme)
    scene = random_scene(seed, theme=theme, cell=40, tentative=False, min_turn=8)
    img, labels = render_view(scene, ViewSpec((width, round(1.1 * width))))
    empty = [(r, c) for r in range(13) for c in range(13) if labels["board"][r][c] is None]
    calibration = calibrate_auto(img, profile, rack_text(labels))
    reading = ViewReader(calibration, profile).read(img)
    assert not [(sq, cell) for sq in empty if (cell := reading.cells[sq[0]][sq[1]]).letter]
    now, lexicon = [0.0], demo_engine("demo_garden")[1]
    loop = LiveController(
        CallableSource(lambda: img),
        ViewReader(calibration, profile),
        NoSearch(),
        profile,
        lexicon.version,
        clock=lambda: now[0],
        lexicon=lexicon,
    )
    for _ in range(12):
        now[0] += 0.1
        loop.tick()
    board = loop.snapshot.board
    assert not [sq for sq in empty if board.get(*sq) and not board.is_unknown(*sq)]


@pytest.mark.parametrize("width", [360, 520])
def test_a_blank_on_a_green_tile_is_not_a_normal_tile(profile, width):
    """The purple 0 of a blank mixes with the green to a gray, like the value of a normal tile."""
    blanks = 0
    for seed in range(8):
        scene = random_scene(seed, theme=THEME, cell=40, tentative=False, min_turn=8)
        laid = {at: (ch, True, how) for at, (ch, _, how) in scene.tiles.items() if how == RECENT}
        scene = replace(scene, tiles=scene.tiles | laid)
        img, labels = render_view(scene, ViewSpec((width, round(1.1 * width))))
        reading = ViewReader(calibrate_auto(img, profile, rack_text(labels)), profile).read(img)
        for r, c in laid:
            cell = reading.cells[r][c]
            assert cell.blank or cell.uncertain or cell.state == UNSEEN, (seed, r, c, cell)
            blanks += cell.blank
    assert blanks >= 10


def test_no_board_in_view(profile):
    with pytest.raises(BoardNotFound):
        locate_board(np.full((400, 600, 3), 40, np.uint8), profile)


def test_auto_calibration_learns_rack_and_labels(calibration):
    assert len(calibration.rack_templates) >= 10
    assert calibration.auto and calibration.empty_glyphs


def test_auto_calibration_rejects_wrong_rack(profile):
    scene = random_scene(1000, theme=THEME, cell=40, tentative=False, min_turn=8)
    img, labels = render_view(scene, ViewSpec())
    with pytest.raises(CalibrationError, match="rack tiles"):
        calibrate_auto(img, profile, rack_text(labels) + "Z")


@pytest.mark.parametrize("seed", range(16))
def test_reading_partial_views_never_guesses(profile, calibration, seed):
    rng = random.Random(100 + seed)
    scene = random_scene(seed, theme=THEME, cell=40, tentative=False)
    img, labels = render_view(scene, random_view(rng))
    reader = ViewReader(calibration, profile)
    reading = reader.read(img)
    truth_visible = np.array(labels["view"]["visible"])
    if not reading.visible:
        assert truth_visible.sum() < 40
        return
    silent = []
    seen = correct = 0
    for r, row in enumerate(labels["board"]):
        for c, truth in enumerate(row):
            got = reading.cells[r][c]
            if got.state == UNSEEN or got.uncertain:
                continue
            seen += 1
            if truth is None:
                ok = got.letter is None
            else:
                ok = got.letter == truth["letter"] and got.blank == truth["blank"]
            if ok:
                correct += 1
            else:
                silent.append((r, c, truth, got.letter, got.blank))
    assert not silent, silent
    assert seen > 0
    for t, got in zip([t for t in labels["rack"] if t], reading.rack, strict=False):
        if not got.uncertain:
            assert got.blank == t["blank"] and (t["blank"] or got.letter == t["letter"])


def test_a_board_with_many_tiles_is_searched_for_once():
    game = FakeGame(seed=1, theme="meadow", cell=36)
    profile = with_appearance(game.profile, "meadow")
    reader = ViewReader(calibrate_auto(game.frame(), profile, "".join(game.rack)), profile)
    for _ in range(6):
        for _ in (*game.place_best(), *game.submit(), *game.opponent_move()):
            pass
    bonus = [(r, c) for r in range(13) for c in range(13) if profile.premium_at(r, c)]
    assert sum(game.board.occupied(*square) for square in bonus) > 0.4 * len(bonus)
    for _ in range(4):
        reader.read(game.frame())
    assert reader.locates == 1


@pytest.mark.parametrize("seed", range(1100, 1112))
def test_unaided_calibration_is_right_or_asks(profile, seed):
    from tilelens.vision.autoread import NeedsLetters, calibrate_unaided

    scene = random_scene(seed, theme=THEME, cell=40, tentative=False, min_turn=8)
    img, labels = render_view(scene, ViewSpec())
    truth = rack_text(labels)
    try:
        cal = calibrate_unaided(img, profile)
    except NeedsLetters as exc:
        assert len(exc.guess) == len(truth) and exc.unsure
        return
    got = ViewReader(cal, profile).read(img)
    assert "".join("?" if t.blank else t.letter for t in got.rack) == truth
