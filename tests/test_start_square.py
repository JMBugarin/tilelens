"""Before the first word, the start square shows a sign of the game and no tile."""

from dataclasses import replace

import pytest

from tilelens.capture.source import CallableSource
from tilelens.rules.profile import demo_profile
from tilelens.state.controller import NO_TILE, LiveController, Status
from tilelens.state.worker import InlineSolver
from tilelens.synth.render import render
from tilelens.synth.scenes import demo_engine, random_scene
from tilelens.synth.views import with_appearance
from tilelens.vision.autoread import ViewReader, calibrate_auto
from tilelens.vision.evaluate import calibrate_on
from tilelens.vision.recognizer import COMMITTED, UNSEEN, CellRead, Recognizer, open_starts


def reader_of(kind, theme, img):
    if kind == "found":
        profile = with_appearance(demo_profile("demo_garden"), theme)
        return ViewReader(calibrate_auto(img, profile, "WHISTLE"), profile)
    return Recognizer(calibrate_on(theme, [1000, 1001, 1002], 44), demo_profile("demo_garden"))


@pytest.mark.parametrize(
    "kind,theme",
    [
        *[("found", x) for x in ("meadow", "apricot", "slate", "mosaic")],
        *[("calibrated", x) for x in ("meadow", "slate", "candy")],
    ],
)
def test_the_first_move_has_plays(kind, theme):
    loop = first_move(kind, theme)
    (start,) = loop.recognizer.profile.start_squares
    assert loop.snapshot.status == Status.READY and loop.snapshot.board.get(*start) is None
    assert loop.snapshot.result.moves
    assert all(
        tuple(start) in {(t.row, t.col) for t in m.tiles} for m in loop.snapshot.result.moves
    )


@pytest.mark.parametrize("theme", ["apricot", "mosaic"])
def test_a_start_square_in_the_color_of_a_tile_is_asked_about(theme):
    """A word was on that square at the calibration by hand, so its color is not known. Without
    an answer there is no play at all."""
    loop = first_move("calibrated", theme)
    (start,) = loop.recognizer.profile.start_squares
    assert ("cell", tuple(start)) in [question[:2] for question in loop.snapshot.unsure]
    assert loop.confirm_tile("cell", tuple(start), NO_TILE)
    for _ in range(5):
        loop.tick()
    assert loop.snapshot.board.get(*start) is None and loop.snapshot.result.moves


def first_move(kind, theme):
    scene = random_scene(5, theme=theme, cell=44, tentative=False, min_turn=6)
    img, _ = render(replace(scene, tiles={}, rack=list("WHISTLE")))
    reader = reader_of(kind, theme, img)
    _, lexicon, engine = demo_engine("demo_garden")
    now = [0.0]
    loop = LiveController(
        CallableSource(lambda: img),
        reader,
        InlineSolver(engine),
        reader.profile,
        "words",
        clock=lambda: now[0],
        lexicon=lexicon,
        soft=True,
    )
    for _ in range(20):
        now[0] += 0.1
        loop.tick()
    return loop


@pytest.mark.parametrize(
    "own,tile,opens", [(True, False, True), (True, True, False), (False, False, False)]
)
def test_a_start_square_opens_only_on_a_board_without_a_tile(own, tile, opens):
    cells = [[CellRead(), CellRead(state=UNSEEN, under=True)]]
    if tile:
        cells[0][0] = CellRead("A", False, COMMITTED)
    open_starts(cells, {(0, 1)}, lambda r, c: own, lambda x: x.letter)
    assert (cells[0][1] == CellRead()) == opens
