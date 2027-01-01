import copy
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tilelens.capture.source import CallableSource
from tilelens.rules.board import Tile
from tilelens.rules.lexicon import Lexicon
from tilelens.rules.profile import demo_profile
from tilelens.solver.movegen import MoveGenerator
from tilelens.state.controller import HELD, WAITING, LiveController, Status
from tilelens.state.worker import InlineSolver
from tilelens.synth.game import FakeGame
from tilelens.synth.render import layout
from tilelens.synth.views import with_appearance
from tilelens.vision.autoread import ViewReader, calibrate_auto
from tilelens.vision.grid import Grid
from tilelens.vision.recognizer import (
    COMMITTED,
    OTHER_COLOR,
    RECENT,
    TENTATIVE,
    UNKNOWN,
    UNSEEN,
    CellRead,
    RackRead,
    Reading,
)

PROFILE = demo_profile("demo_garden")
LEX = Lexicon.from_words(["CAT", "ACT", "TAC", "AT", "TA", "CATS", "SCAT", "CAST", "COT", "TO"])
W, H = PROFILE.width, PROFILE.height
GRID = Grid(0, 0, 10, 10, H, W)


def reading(rack, board=None, uncertain_rack=(), maybe=("A", "O")):
    cells = [[CellRead() for _ in range(W)] for _ in range(H)]
    for (r, c), ch in (board or {}).items():
        cells[r][c] = CellRead(ch, False, COMMITTED, False, "", 0.99)
    tiles = [
        RackRead(ch, False, i in uncertain_rack, "unclear" if i in uncertain_rack else "",
                 (i * 12, 0, 10, 10), 0.99, maybe)
        for i, ch in enumerate(rack)
    ]  # fmt: skip
    return Reading(cells, tiles, GRID, True, 0.0)


class Recog:
    tracks_view = True
    cal = None

    def __init__(self):
        self.current = reading("CATSO")
        self.locates = 0

    def read(self, frame):
        return copy.deepcopy(self.current)

    def learn_from_corrections(self, *a, **k):
        pass


class Source:
    n = 0

    def grab(self):
        Source.n += 1
        return np.full((100, 100, 3), Source.n % 250, np.uint8)  # always "changed"


def make(rack_text="CATSO"):
    rec = Recog()
    rec.current = reading(rack_text)
    clock = [100.0]
    gen = MoveGenerator(PROFILE, LEX, use_cache=False)
    ctrl = LiveController(
        Source(), rec, InlineSolver(gen), PROFILE, LEX.version, clock=lambda: clock[0], lexicon=LEX
    )

    def tick(n=1):
        for _ in range(n):
            clock[0] += 0.1
            ctrl.tick()

    return rec, ctrl, tick


def test_clicking_a_suggestion_holds_it_until_the_rack_refills():
    rec, ctrl, tick = make("CATSO")
    tick(8)
    assert ctrl.snapshot.status == Status.READY
    shown = ctrl.snapshot.result
    assert ctrl.hold_move(0)
    assert ctrl.snapshot.detail == HELD and ctrl.snapshot.held == 0
    # tiles leave the rack as they are placed: nothing is recomputed, the ghost stays
    rec.current = reading("CA")
    tick(6)
    assert ctrl.snapshot.result is shown and ctrl.snapshot.held == 0
    assert ctrl.hold.seen_short
    # the rack refills with new letters: tracking resumes on its own
    rec.current = reading("CAOTR")
    tick(12)
    assert ctrl.hold is None and ctrl.snapshot.held is None
    assert ctrl.snapshot.status in (Status.READY, Status.SOLVING, Status.READING)


def test_a_flicker_of_the_rack_does_not_release_the_hold():
    rec, ctrl, tick = make("CATSO")
    tick(8)
    ctrl.hold_move(0)
    rec.current = reading("CATS")
    tick(1)
    rec.current = reading("CATSO")
    tick(8)
    assert ctrl.hold is not None


def test_shuffle_keeps_the_hold():
    rec, ctrl, tick = make("CATSO")
    tick(8)
    ctrl.hold_move(1)
    rec.current = reading("OSTAC")
    tick(10)
    assert ctrl.hold is not None and ctrl.snapshot.held == 1


def test_unsure_rack_tile_does_not_stop_suggestions():
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", uncertain_rack=(4,))
    tick(ctrl.stable_frames - 1)
    assert not ctrl.snapshot.unsure
    tick()
    snap = ctrl.snapshot
    assert snap.status == Status.READY and snap.result is not None
    assert snap.unsure and snap.unsure[0][0] == "rack" and "tile 5" in snap.notice
    assert ctrl.confirm_tile("rack", 4, "O")
    assert not ctrl.snapshot.unsure
    assert not ctrl.confirm_tile("rack", 4, "O")


@pytest.mark.parametrize("size", [(200, 100), (100, 200), (40, 60)])
def test_every_part_of_a_frame_of_another_size_is_watched(size):
    rec, ctrl, tick = make("CATSO")
    frame = [np.zeros((100, 100, 3), np.uint8)]
    ctrl.source = CallableSource(lambda: frame[0])
    tick(8)
    frame[0] = np.zeros((*size, 3), np.uint8)
    tick(30)
    rec.current = reading("CATSO", {(6, 6): "A", (6, 7): "T"})
    frame[0] = frame[0].copy()
    frame[0][-20:, -20:] = 255
    tick(8)
    assert ctrl.snapshot.status == Status.READY and ctrl.snapshot.board.get(6, 7)


@pytest.mark.parametrize("frames, asks", [(2, False), (3, False), (8, False), (12, True)])
def test_the_plays_stay_while_a_known_rack_tile_is_unclear_for_a_moment(frames, asks):
    rec, ctrl, tick = make("CATSO")
    tick(8)
    shown, seen = ctrl.snapshot.result, []
    ctrl.on_update = seen.append
    rec.current = reading("CATSO", uncertain_rack=(4,))
    tick(frames)
    assert bool(ctrl.snapshot.unsure) == asks and bool(seen) == asks
    rec.current = reading("CATSO")
    tick(4)
    assert ctrl.snapshot.result is shown and not ctrl.snapshot.unsure


@pytest.mark.parametrize("before", ["nothing", "label", "question"])
@pytest.mark.parametrize("clear", [1, 5, 20])
@pytest.mark.parametrize("where", ["rack", "board"])
def test_the_plays_stay_each_time_that_a_known_tile_is_unclear_for_a_moment(where, clear, before):
    rec, ctrl, tick = make("CATSO")
    rec.current = view = reading("CATSO", {(6, 5): "C", (6, 6): "A", (6, 7): "T"})
    if before == "label":
        view.cells[9][9] = X_OR_K
    tick(12)
    if before == "question":
        rec.current = copy.deepcopy(view)
        rec.current.rack[4].uncertain = True
        tick(12)
        assert ctrl.snapshot.unsure
        rec.current = view
        tick(12)
    shown, seen = ctrl.snapshot.result, []
    ctrl.on_update = seen.append
    for _ in range(4):
        rec.current = copy.deepcopy(view)
        if where == "rack":
            rec.current.rack[4].uncertain = True
        else:
            rec.current.cells[6][7] = X_OR_K
        tick(4)
        rec.current = view
        tick(clear)
    assert all(snap.result is shown and not snap.unsure for snap in [*seen, ctrl.snapshot])
    rec.current = copy.deepcopy(view)
    rec.current.rack[4].uncertain = True
    tick(12)
    assert ctrl.snapshot.unsure  # it does not pass


@pytest.mark.parametrize("before", [(), (4,)])
def test_a_new_clear_tile_ends_the_old_plays_although_another_is_unclear(before):
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", uncertain_rack=before)
    tick(12)
    rec.current = reading("CATXO", uncertain_rack=(4,))
    tick()
    assert ctrl.snapshot.result is None
    tick(2)
    snap = ctrl.snapshot
    assert snap.status == Status.READY and snap.unsure and snap.rack == Counter("CATX")


def test_a_changed_tile_ends_the_old_plays_at_the_first_look():
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", {(6, 5): "C", (6, 6): "A", (6, 7): "T"})
    tick(12)
    assert ctrl.snapshot.result.moves
    rec.current = reading("CATSO", {(6, 5): "C", (6, 6): "O", (6, 7): "T"})
    tick()
    assert ctrl.snapshot.result is None


@pytest.mark.parametrize("moved", [False, True])
def test_an_answer_counts_at_once_only_while_the_picture_stays(moved):
    rec, ctrl, tick = make("CATSO")
    picture = np.zeros((100, 100, 3), np.uint8)
    ctrl.source = CallableSource(lambda: picture)

    def two_unclear(rack=()):
        r = reading("CATSO", board={(4, 4): "T"}, uncertain_rack=rack)
        r.cells[4][5] = CellRead("S", False, COMMITTED, True, "unclear", 0.5, ("X", "S"))
        return r

    rec.current = two_unclear(rack=(4,))
    tick(10)
    assert [kind for kind, *_ in ctrl.snapshot.unsure] == ["rack", "cell"]
    assert ctrl.confirm_tile("rack", 4, "O")
    rec.current = two_unclear()
    if moved:
        picture = np.full((100, 100, 3), 200, np.uint8)
        tick(8)
        assert ctrl.snapshot.status == Status.READING
        tick(2)
    else:
        tick()
    snap = ctrl.snapshot
    assert snap.status == Status.READY and snap.rack["O"] == 1
    assert [kind for kind, *_ in snap.unsure] == ["cell"]


def test_unsure_board_square_becomes_a_wall_and_suggestions_continue():
    rec, ctrl, tick = make("CATSO")
    r = reading("CATSO", board={(4, 4): "T"})
    r.cells[4][5] = CellRead("S", False, COMMITTED, True, "unclear", 0.5, ("X", "S"))
    rec.current = r
    tick(10)
    snap = ctrl.snapshot
    assert snap.status == Status.READY
    assert snap.board.is_unknown(4, 5)
    assert snap.unsure[0][0] == "cell"


@pytest.mark.parametrize("answer, tile", [("A", ("A", False)), ("a", ("A", True))])
def test_a_possible_blank_is_asked_about_once(answer, tile):
    rec, ctrl, tick = make("CATSO")
    r = reading("CATSO", board={(4, 3): "C", (4, 5): "T"})
    r.cells[4][4] = CellRead(
        "A", True, COMMITTED, True, "possible blank", 0.99, ("A", "O"), blank_unsure=True
    )
    rec.current = r  # and it reads the same after the answer
    tick(10)
    snap = ctrl.snapshot
    assert snap.board.is_unknown(4, 4) and "may be a blank" in snap.notice
    assert snap.unsure == (("cell", (4, 4), "A", ("A", "a")),)
    assert ctrl.confirm_tile("cell", (4, 4), answer)
    tick(10)
    snap = ctrl.snapshot
    assert snap.status == Status.READY and not snap.unsure
    assert snap.board.get(4, 4) == tile


def test_an_unclear_letter_on_a_certain_blank_is_answered_as_a_blank():
    rec, ctrl, tick = make("CATSO")
    r = reading("CATSO", board={(4, 4): "T"})
    r.cells[4][5] = CellRead("S", True, COMMITTED, True, "letter is unclear", 0.5, ("X", "S"))
    rec.current = r
    tick(10)
    assert ctrl.snapshot.unsure == (("cell", (4, 5), "s", ("s", "x")),)


def test_word_list_settles_the_letter_without_asking():
    rec, ctrl, tick = make("CATSO")
    r = reading("CATSO", board={(4, 3): "C", (4, 5): "T"})
    r.cells[4][4] = CellRead("S", False, COMMITTED, True, "unclear", 0.5, ("S", "A"))
    rec.current = r
    tick(10)
    snap = ctrl.snapshot
    assert snap.status == Status.READY and not snap.unsure
    assert snap.board.letter(4, 4) == "A"
    assert "A" in snap.notice


def test_unclear_square_with_no_tile_beside_it_is_ignored_silently():
    rec, ctrl, tick = make("CATSO")
    r = reading("CATSO", board={(4, 4): "T"})
    r.cells[9][9] = CellRead("J", False, COMMITTED, True, "unclear", 0.5, ("J", "L"))
    rec.current = r
    tick(10)
    snap = ctrl.snapshot
    assert snap.status == Status.READY and not snap.unsure and snap.notice == ""


def test_misread_rack_while_holding_does_not_release():
    rec, ctrl, tick = make("CATSO")
    tick(8)
    ctrl.hold_move(0)
    rec.current = reading("CATSX")  # a hover or a bad frame, rack never seen short
    tick(12)
    assert ctrl.hold is not None


def test_recalling_every_tile_does_not_release():
    rec, ctrl, tick = make("CATSO")
    tick(8)
    ctrl.hold_move(0)
    rec.current = reading("CA")
    tick(6)
    rec.current = reading("CATSO")  # tiles taken back: same letters
    tick(12)
    assert ctrl.hold is not None


def test_board_hidden_briefly_keeps_the_alignment():
    rec, ctrl, tick = make("CATSO")
    tick(8)
    ctrl.hold_move(0)
    tick(2)
    grid = ctrl.last_grid
    hidden = reading("CATSO")
    hidden.visible = False
    rec.current = hidden
    tick(10)
    assert ctrl.last_grid is grid and ctrl.hold is not None


def test_an_unclear_rack_tile_is_left_out_of_the_search():
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", uncertain_rack=(4,))
    tick(10)
    snap = ctrl.snapshot
    assert snap.status == Status.READY
    assert sum(snap.rack.values()) == 4 and "leave it out" in snap.notice
    assert all("O" not in [t.letter for t in m.tiles] for m in snap.result.moves)


def played(letter, **kw):
    kw = {"letter_score": 0.99, "candidates": (letter, "O" if letter != "O" else "C"), **kw}
    return CellRead(letter, **{"state": COMMITTED, **kw})


def fresh_plays(rec):
    """What a new controller shows for the view of rec."""
    other, ctrl, tick = make()
    other.current = rec.current
    tick(12)
    return [(m.tiles, m.score) for m in ctrl.snapshot.result.moves]


@pytest.mark.parametrize("late", [False, True])
def test_a_new_game_does_not_inherit_an_answered_blank(late):
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", board={(6, 5): "C", (6, 7): "T"})
    rec.current.cells[6][6] = played("A", blank=True, uncertain=True, blank_unsure=True)
    tick(12)
    assert ctrl.snapshot.unsure == (("cell", (6, 6), "A", ("A", "a")),)
    new = reading("SOAXT", board={(6, 7): "T"})
    new.cells[6][6] = played("A")
    if late:
        rec.current = new
        tick(2)
        assert not ctrl.snapshot.unsure
        assert not ctrl.confirm_tile("cell", (6, 6), "a")
    else:
        assert ctrl.confirm_tile("cell", (6, 6), "a")
        tick(12)
        assert ctrl.snapshot.board.get(6, 6) == ("A", True)
        rec.current = new
    tick(12)
    snap = ctrl.snapshot
    assert snap.board.get(6, 6) == ("A", False) and not snap.unsure
    assert [(m.tiles, m.score) for m in snap.result.moves] == fresh_plays(rec)


def test_the_reader_forgets_its_answers_when_another_game_starts():
    """The readers keep an answer with its square, so they must hear of the new game too."""
    rec, ctrl, tick = game_with_an_answered_blank(6)
    answers, read = {(6, 6): "A"}, rec.read

    def with_answers(frame):
        out = read(frame)
        for (r, c), letter in answers.items():
            out.cells[r][c] = played(letter, blank=True)
        return out

    rec.read, rec.new_game = with_answers, answers.clear
    rec.current = reading("SOAXT", board={(6, 6): "A", (6, 7): "T"})
    tick(12)
    assert not answers and ctrl.snapshot.board.get(6, 6) == ("A", False)


def test_a_known_tile_does_not_replace_a_shape_that_it_cannot_be():
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", board={(6, 5): "C", (6, 6): "A", (6, 7): "T"})
    tick(12)
    # another game, which happens to have a T on the same square
    rec.current = reading("SOAXT", board={(6, 7): "T"})
    rec.current.cells[6][5] = CellRead(state="unseen")
    rec.current.cells[6][6] = played("X", uncertain=True, letter_score=0.5, candidates=("X", "K"))
    tick(12)
    assert ctrl.snapshot.board.is_unknown(6, 6)
    assert [where for _, where, *_ in ctrl.snapshot.unsure] == [(6, 6)]


def maybe_blank(letter, *others):
    doubt = {"uncertain": True, "blank_unsure": True, "only_blank": True}
    return played(letter, blank=True, letter_score=0.97, candidates=(letter, *others), **doubt)


@pytest.mark.parametrize(
    "size, shown, asked",
    [(10, None, [("cell", (6, 7), "T", ("T", "t"))]), (20, ("S", False), [])],
)
def test_only_another_zoom_makes_two_letters_one_tile(size, shown, asked):
    """A tile that may be a blank has a certain letter, so it can be another tile."""
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", board={(6, 5): "C", (6, 6): "A", (6, 7): "S"})
    tick(12)
    rec.current = zoomed("CATSO", {(6, 5): "C", (6, 6): "A"}, size)
    rec.current.cells[6][7] = maybe_blank("T", "S")
    tick(12)
    snap = ctrl.snapshot
    assert snap.board.is_unknown(6, 7) == (shown is None)
    assert shown in (None, snap.board.get(6, 7)) and list(snap.unsure) == asked


@pytest.mark.parametrize("odd, answer", [(True, None), (True, "A"), (False, None)])
def test_a_tile_whose_number_gets_an_odd_color_is_asked_about(odd, answer):
    """A blank that fades in shows a normal number at first. A sign beside a number is no proof."""
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", board={(6, 5): "C", (6, 6): "A", (6, 7): "T"})
    tick(12)
    assert ctrl.snapshot.board.get(6, 6) == ("A", False)
    doubt = replace(maybe_blank("A"), odd_value=odd)
    for size in (10, 20, 10):
        rec.current = zoomed("CATSO", {(6, 5): "C", (6, 7): "T"}, size)
        rec.current.cells[6][6] = doubt
        tick(12)
        assert ctrl.snapshot.board.is_unknown(6, 6) == odd
        assert [where for _, where, *_ in ctrl.snapshot.unsure] == [(6, 6)] * odd
    if answer:
        assert ctrl.confirm_tile("cell", (6, 6), answer)
        tick(12)
        assert ctrl.snapshot.board.get(6, 6) == ("A", False) and not ctrl.snapshot.unsure


def test_a_blank_that_fades_in_is_no_normal_tile():
    game = FakeGame(seed=5, theme="apricot", cell=44)
    profile = with_appearance(game.profile, "apricot")
    calibration = calibrate_auto(game.frame(), profile, "".join(game.rack))
    game.cell, game.geometry = 38, layout(game.profile, 38)
    clock = [100.0]
    ctrl = LiveController(
        CallableSource(game.frame),
        ViewReader(calibration, profile),
        InlineSolver(game.gen),
        profile,
        "words",
        clock=lambda: clock[0],
        soft=True,
    )

    def tick(n):
        for _ in range(n):
            clock[0] += 0.1
            ctrl.tick()

    tick(12)
    blank = Tile(4, 5, "R", True)
    game.board, game.recent = game.board.with_tiles((blank,)), (blank,)
    game.fade = {(4, 5): 0.8}
    tick(15)
    assert ctrl.snapshot.board.get(4, 5) != ("R", False)
    game.fade = {}
    tick(30)
    snap = ctrl.snapshot
    assert snap.board.is_unknown(4, 5) and (4, 5) in [where for _, where, *_ in snap.unsure]


@pytest.mark.parametrize("rack, stays", [("CATSO", False), ("CATO", True)])
def test_a_hold_ends_when_a_tile_shows_another_letter_that_may_be_a_blank(rack, stays):
    """Unless a tile is in the player's hand, which can lie there."""
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", board={(6, 6): "A", (6, 7): "T"})
    tick(12)
    assert ctrl.hold_move(0)
    rec.current = reading(rack, board={(6, 6): "A"})
    rec.current.cells[6][7] = maybe_blank("S", "T")
    tick(70)
    assert (ctrl.hold is not None) == stays


@pytest.mark.parametrize("unclear", [(), (3,)])
@pytest.mark.parametrize("new", [played("C"), played("C", blank=True)])
def test_an_opponents_move_is_not_taken_for_a_lifted_tile(new, unclear):
    """Also not if a tile that stays in the rack is unclear."""
    rec, ctrl, tick = make("TAXEL")
    look = {"board": {(6, 6): "A", (6, 7): "T"}, "uncertain_rack": unclear, "maybe": ("E", "F")}
    rec.current = reading("TAXEL", **look)
    tick(12)
    shown = ctrl.snapshot.result
    rec.current = reading("TAXE", **look)
    tick(6)
    assert ctrl.snapshot.result is shown and ctrl.snapshot.detail == WAITING
    rec.current = reading("TAXE", **look)
    rec.current.cells[6][5] = new
    tick()
    assert ctrl.snapshot.result is None
    tick(11)
    snap = ctrl.snapshot
    assert snap.status == Status.READY and snap.rack == Counter("TAX" if unclear else "TAXE")
    assert snap.board.get(6, 5) == ("C", new.blank)


@pytest.mark.parametrize(
    "lifted, new",
    [
        ("L", played("L")),
        ("L", maybe_blank("L", "O")),
        ("?", maybe_blank("C", "L")),
        ("?", played("C", blank=True)),
        ("?", played("C")),  # a game can draw a placed blank like any tile
        ("unclear", played("C")),
        ("L", played("I", uncertain=True, letter_score=0.5, candidates=("I", "T"))),
    ],
)
def test_the_plays_stay_while_the_new_tile_can_be_the_lifted_one(lifted, new):
    rec, ctrl, tick = make("TAXEL")
    rec.current = reading("TAXEL", board={(6, 6): "A", (6, 7): "T"})
    if lifted == "?":
        rec.current.rack[4] = RackRead(None, True)
    elif lifted == "unclear":
        rec.current.rack[4].uncertain = True
    tick(12)
    shown = ctrl.snapshot.result
    rec.current = reading("TAXE", board={(6, 6): "A", (6, 7): "T"})
    rec.current.cells[6][8] = new
    tick(80)
    assert ctrl.snapshot.result is shown and ctrl.snapshot.detail == WAITING


@pytest.mark.parametrize("looks, stays", [(1, True), (2, True), (3, False)])
def test_a_hold_ends_only_if_the_other_position_lasts(looks, stays):
    rec, ctrl, tick = make("CATSO")
    held = rec.current = reading("CATSO", board={(6, 6): "A", (6, 7): "T"})
    tick(12)
    assert ctrl.hold_move(0)
    tick(2)
    rec.current = reading("CATSO", board={(6, 6): "A", (6, 7): "T", (6, 8): "S"})
    tick(looks)
    rec.current = held
    tick(1)
    assert (ctrl.hold is not None) == stays


def test_a_new_tile_that_is_clear_in_turns_ends_a_held_play():
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", board={(6, 6): "A", (6, 7): "T"})
    tick(12)
    assert ctrl.hold_move(0)
    for look in played("S"), X_OR_K, played("S"), X_OR_K:
        rec.current = reading("CATSO", board={(6, 6): "A", (6, 7): "T"})
        rec.current.cells[6][8] = look
        tick()
    assert ctrl.hold is None


@pytest.mark.parametrize("equal_frames", [False, True])
def test_a_held_play_ends_after_its_tiles_are_replaced(equal_frames):
    rec, ctrl, tick = make("CATSO")
    picture = [0]
    if equal_frames:
        ctrl.source = CallableSource(lambda: np.full((100, 100, 3), picture[0], np.uint8))
    tick(8)
    assert ctrl.hold_move(0)
    board = {(6, 5): "C", (6, 6): "A", (6, 7): "T"}
    for rack, looks in (("SO", 10), ("SOXYZ", 40)):
        picture[0] += 60
        rec.current = reading(rack, board=board)
        tick(looks)
    snap = ctrl.snapshot
    assert ctrl.hold is None and snap.held is None
    assert snap.status == Status.READY and snap.rack == Counter("SOXYZ")


@pytest.mark.parametrize("equal_frames", [False, True])
@pytest.mark.parametrize(
    "board, rack",
    [
        ({(3, 3): "T", (3, 4): "O"}, "CATSO"),  # another game with the same letters in the rack
        ({(6, 6): "A", (6, 7): "T", (6, 5): "C"}, "CATSO"),  # someone else's move
        ({(6, 6): "A", (6, 7): "T"}, "XEATS"),  # an exchange
    ],
)
def test_a_held_play_ends_when_another_position_is_on_the_board(board, rack, equal_frames):
    rec, ctrl, tick = make("CATSO")
    picture = [0]
    if equal_frames:
        ctrl.source = CallableSource(lambda: np.full((100, 100, 3), picture[0], np.uint8))
    rec.current = reading("CATSO", board={(6, 6): "A", (6, 7): "T"})
    tick(12)
    assert ctrl.hold_move(0)
    picture[0] = 60
    rec.current = reading(rack, board=board)
    tick(12)
    snap = ctrl.snapshot
    assert ctrl.hold is None and snap.status == Status.READY and snap.rack == Counter(rack)
    assert {(t.row, t.col): t.letter for t in snap.board.tiles()} == board


def test_a_hold_that_starts_on_another_view_ends():
    rec, ctrl, tick = make("CATSO")
    picture = [0]
    ctrl.source = CallableSource(lambda: np.full((100, 100, 3), picture[0], np.uint8))
    tick(12)
    picture[0] = 60
    rec.current = reading("CATSO", uncertain_rack=(4,))
    rec.current.rack.append(RackRead("E", False, True, "unclear", (60, 0, 10, 10), 0.5, ("E", "F")))
    tick()
    assert ctrl.hold_move(0)
    tick(80)
    assert ctrl.hold is None


def test_an_unclear_tile_beside_a_placed_one_is_no_label():
    """The player placed an S and an unclear tile. The unclear one after C A T is an opponent's."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    assert ctrl.hold_move(0)
    rec.current = with_labels("CAT", 0)
    rec.current.cells[6][8] = X_OR_K
    rec.current.cells[7][5] = CellRead("S", state=TENTATIVE, letter_score=0.99)
    rec.current.cells[8][5] = replace(X_OR_K, state=TENTATIVE)
    tick(70)
    assert ctrl.hold is None


@pytest.mark.parametrize("letter, stays", [("K", True), ("Z", False)])
def test_an_unclear_tile_of_the_held_rack_becomes_clear(letter, stays):
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSX", uncertain_rack=(4,), maybe=("X", "K"))
    tick(12)
    assert ctrl.hold_move(0)
    rec.current = reading("CATS" + letter)
    tick(40)
    assert ctrl.hold is not None
    tick(40)
    assert (ctrl.hold is not None) == stays


@pytest.mark.parametrize("seen, stays", [(("O", "Q"), True), (("X", "K"), False)])
def test_an_unclear_rack_tile_ends_a_hold_only_if_it_is_another_letter(seen, stays):
    rec, ctrl, tick = make("CATSO")
    tick(8)
    assert ctrl.hold_move(0)
    rec.current = reading("CATSO", uncertain_rack=(4,))
    rec.current.rack[4].letter, rec.current.rack[4].candidates = seen[0], seen
    tick(40)
    assert ctrl.hold is not None
    tick(40)
    assert (ctrl.hold is not None) == stays


def test_a_hold_stays_while_the_panel_offers_other_letters():
    """The offered letters are the likeliest ones. The reader can name another one."""
    rec, ctrl, tick = make("CATSO")
    rec.likeness_at = lambda *_: {ch: 0.9 - 0.1 * i for i, ch in enumerate("QJVWZX")}
    rec.current = reading("CATSX", uncertain_rack=(4,), maybe=("X", "K"))
    tick(12)
    assert "X" not in ctrl.snapshot.unsure[0][3]
    assert ctrl.hold_move(0)
    tick(80)
    assert ctrl.hold is not None


@pytest.mark.parametrize("unclear", [(), (0,)])
def test_a_new_tile_ends_a_hold_although_another_is_unclear(unclear):
    rec, ctrl, tick = make("CATSO")
    for rack, looks in (("CATSO", 12), ("CATS", 6), ("CATSX", 5)):
        rec.current = reading(rack, uncertain_rack=unclear, maybe=("C", "G"))
        tick(looks)
        assert rack != "CATSO" or ctrl.hold_move(0)
    assert ctrl.hold is None


@pytest.mark.parametrize("was, tile, now", [("OQ", 3, "SZ"), ("OC", 0, "CO")])
def test_a_hold_stays_when_another_rack_tile_becomes_the_unclear_one(was, tile, now):
    """The unclear O is lifted and put back. It reads well then, and the S or the C does not. The C
    can look like the O."""
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", uncertain_rack=(4,), maybe=(*was,))
    tick(12)
    assert ctrl.hold_move(0)
    rec.current = reading("CATS")
    tick(6)
    rec.current = reading("CATSO", uncertain_rack=(tile,), maybe=(*now,))
    tick(70)
    assert ctrl.hold is not None


def with_labels(rack, count, new=(), **look):
    """C A T, and labels of empty squares that look a little like a letter."""
    view = reading(rack, {(6, 5): "C", (6, 6): "A", (6, 7): "T", **dict(new)})
    for r, c in ((12, 12), (1, 2))[:count]:
        view.cells[r][c] = replace(X_OR_K, **look)
    return view


CLEAR = {"uncertain": False, "letter_score": 0.99}


@pytest.mark.parametrize("rack", ["CATSO", "CATS"])
@pytest.mark.parametrize(
    "before, after, look",
    [
        (1, 1, {}),
        (2, 2, {}),
        (0, 2, {}),
        (0, 2, {"state": UNKNOWN}),
        (0, 1, {"state": UNKNOWN, "reason": OTHER_COLOR}),
        (0, 1, {"state": TENTATIVE}),
    ],
)
def test_a_label_does_not_end_a_held_play(before, after, look, rack):
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", before, **look)
    tick(12)
    assert ctrl.hold_move(0)
    rec.current = with_labels(rack, after, **look)
    tick(70)
    assert ctrl.hold is not None


@pytest.mark.parametrize("state", [COMMITTED, TENTATIVE])
@pytest.mark.parametrize("tiles", [{}, {(6, 5): "C", (6, 6): "A", (6, 7): "T"}])
def test_a_clear_label_in_any_color_does_not_end_a_held_play(tiles, state):
    """Also not on an empty board, where a tile can be the only one."""
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", board=tiles)
    tick(12)
    assert ctrl.hold_move(0)
    for rack in "CATSO", "CATS":
        rec.current = reading(rack, board=tiles)
        rec.current.cells[12][12] = replace(played("K"), state=state)
        tick(70)
        assert ctrl.hold is not None


@pytest.mark.parametrize("letter", "KC")
@pytest.mark.parametrize("before", [0, 1], ids=["new", "unclear before"])
def test_a_label_with_a_certain_letter_does_not_end_a_held_play(before, letter):
    """The loop leaves it out of the position, so the position is the same."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", before)
    tick(12)
    assert ctrl.hold_move(0)
    placed = {square: replace(played(ch), state=TENTATIVE) for square, ch in ABOVE_T.items()}
    for rack, new in ("CATSO", {}), ("TO", placed), ("CATSO", {}):
        rec.current = with_labels(rack, 1, letter=letter, **CLEAR)
        for (r, c), cell in new.items():
            rec.current.cells[r][c] = cell
        tick(70)
        assert ctrl.hold is not None
    rec.current.cells[12][11] = played("O")  # a word that somebody else played
    tick(4)
    assert ctrl.hold is None


@pytest.mark.parametrize("rack, stays", [("CATSO", False), ("CATS", True)])
def test_a_shape_at_the_edge_of_a_near_view_can_belong_to_a_word(rack, stays):
    """While a tile is out of the rack, it can also be that one, or a label."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    assert ctrl.hold_move(0)
    rec.current = with_labels(rack, 0)
    rec.current.cells[9][9] = X_OR_K
    for row in rec.current.cells[10:]:
        row[:] = [CellRead(state=UNSEEN)] * len(row)
    tick(70)
    assert (ctrl.hold is not None) == stays


@pytest.mark.parametrize(
    "look",
    [
        {"state": TENTATIVE},
        {"state": UNKNOWN},
        {"state": UNKNOWN, "letter": "K", "reason": OTHER_COLOR},
    ],
    ids=["unclear", "of an unknown color", "a K of an unknown color"],
)
def test_a_label_does_not_end_the_plays_while_tiles_are_placed(look):
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    plays = ctrl.snapshot.result
    for labels in 0, 2:
        rec.current = with_labels("TO", labels, **look)
        for (r, c), letter in ABOVE_T.items():
            rec.current.cells[r][c] = replace(of_another_color(letter), state=look["state"])
        tick(70)
        assert ctrl.snapshot.result is plays and ctrl.snapshot.detail == WAITING


def test_the_plays_stay_while_a_label_appears():
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    plays = ctrl.snapshot.result
    rec.current = with_labels("CATSO", 1, state=UNKNOWN)
    for _ in range(5):
        tick()
        assert ctrl.snapshot.result is plays


def of_another_color(letter, only=False):
    """A tile that is not submitted, in a color that the calibration did not show. No other letter
    can be there if `only` is set."""
    look = {"candidates": (letter,)} if only else {}
    return played(letter, state=UNKNOWN, uncertain=True, reason=OTHER_COLOR, **look)


ABOVE_T = {(5, 7): "S", (4, 7): "A", (3, 7): "C"}  # CAST, down to the T of C A T


@pytest.mark.parametrize("held", [True, False])
@pytest.mark.parametrize(
    "move, unclear",
    [
        ({}, ()),
        ({(7, 5): "A", (8, 5): "S"}, ()),
        ({(7, 5): "A", (8, 5): "S"}, ((8, 5),)),
        ({(7, 6): "S"}, ()),
        ({(7, 6): "S"}, ((7, 6),)),
        ({(7, 5): "O"}, ()),
    ],
    ids=["none", "the same letters", "unclear", "one letter", "one unclear", "another letter"],
)
def test_a_move_counts_while_tiles_of_an_unknown_color_are_placed(move, unclear, held):
    """The opponent plays, and the player's tiles are still on the board. So a held play ends,
    and the loop does not search without the tiles or ask about them."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    plays = ctrl.snapshot.result
    assert not held or ctrl.hold_move(0)
    for new in {}, move:
        rec.current = with_labels("TO", 0, new)
        for (r, c), letter in ABOVE_T.items():
            rec.current.cells[r][c] = of_another_color(letter)
        for r, c in unclear if new else ():
            rec.current.cells[r][c] = X_OR_K
        tick(70)
        snap = ctrl.snapshot
        assert (ctrl.hold is not None) == (held and not new)
        assert not snap.unsure and snap.result is (None if new else plays)
        assert snap.detail == (HELD if held and not new else WAITING)


def test_a_move_counts_while_the_placed_tiles_are_unclear():
    """The letters cannot tell them from the tiles of a move, so their number has to."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    assert ctrl.hold_move(0)
    for move in (), ((7, 5), (8, 5)):
        rec.current = with_labels("TO", 0)
        for r, c in ABOVE_T:
            rec.current.cells[r][c] = replace(X_OR_K, state=UNKNOWN)
        for r, c in move:
            rec.current.cells[r][c] = X_OR_K
        tick(70)
        assert (ctrl.hold is None) == bool(move)


def test_a_tile_that_is_placed_on_a_label_counts():
    """Then the opponent plays the same letter, which is one A too many for the rack."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 1)
    tick(12)
    assert ctrl.hold_move(0)
    for move in {}, {(7, 5): "A"}:
        rec.current = with_labels("CTO", 0, move)
        for col, letter in (11, "S"), (12, "A"):
            rec.current.cells[12][col] = of_another_color(letter)
        tick(70)
        assert (ctrl.hold is None) == bool(move)


@pytest.mark.parametrize("letters, stays", [("SAC", True), ("KAC", False)])
def test_placed_tiles_of_an_unknown_color_come_from_the_rack_of_the_held_play(letters, stays):
    """With another letter, the tiles were exchanged while the loop could not see it."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    assert ctrl.hold_move(0)
    rec.current = with_labels("TO", 0)
    for (r, c), letter in zip(ABOVE_T, letters, strict=True):
        rec.current.cells[r][c] = of_another_color(letter)
    tick(70)
    assert (ctrl.hold is not None) == stays


@pytest.mark.parametrize("letters, stays", [("SXX", True), ("SS", False), ("SSX", False)])
def test_a_tile_in_the_hand_shows_its_letter_on_one_square_at_most(letters, stays):
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    assert ctrl.hold_move(0)
    rec.current = with_labels("CATO", 0)
    for (r, c), letter in zip(FOUR, letters, strict=False):
        look = of_another_color(letter) if letter == "S" else replace(X_OR_K, state=UNKNOWN)
        rec.current.cells[r][c] = look
    tick(70)
    assert (ctrl.hold is not None) == stays


def test_a_label_does_not_end_the_hold_of_a_first_play():
    """The tiles of the first word look like those that are not submitted, and so does a label."""
    rack = "CATSOTE"[: PROFILE.rack_size]
    rec, ctrl, tick = make(rack)
    tick(12)
    assert ctrl.hold_move(0)
    rec.current = reading(rack[3:], {(6, 5): "C", (6, 6): "A", (6, 7): "T"})
    rec.current.cells[12][12] = replace(X_OR_K, state=TENTATIVE)
    for c in (5, 6, 7):
        rec.current.cells[6][c].state = TENTATIVE
    tick(70)
    assert ctrl.hold is not None


FOUR = (8, 8), (8, 9), (9, 8), (9, 9)


@pytest.mark.parametrize(
    "rack, unclear, stays",
    [
        ("CATS", FOUR, True),
        ("CATS", FOUR[1:], True),
        ("CAT", (*FOUR, (6, 8)), True),  # one tile in the hand, and one after C A T
        ("CATS", (*FOUR[:3], (6, 8)), False),  # one tile cannot be at both places
        ("CATS", ((7, 5), (8, 5), (9, 5)), False),  # a word that somebody else played
    ],
)
@pytest.mark.parametrize("first", ["unclear", "clear"])
def test_a_tile_in_the_hand_over_empty_squares_does_not_end_a_held_play(
    rack, unclear, stays, first
):
    """Most of it can be on one square, which then shows its letter."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    assert ctrl.hold_move(0)
    rec.current = with_labels(rack, 0)
    for r, c in unclear:
        rec.current.cells[r][c] = X_OR_K
    if first == "clear":
        rec.current.cells[unclear[0][0]][unclear[0][1]] = played("O")
    tick(70)
    assert (ctrl.hold is not None) == stays


@pytest.mark.parametrize("placed", [0, 2])
def test_a_tile_that_lies_still_in_the_hand_keeps_the_plays(placed):
    """Its color is not known, and it makes four squares unclear: more than the rack misses."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    plays = ctrl.snapshot.result
    rec.current = with_labels("ATSO" if not placed else "TO", 0)
    for (r, c), letter in list(ABOVE_T.items())[:placed]:
        rec.current.cells[r][c] = of_another_color(letter)
    for r, c in FOUR:
        rec.current.cells[r][c] = replace(X_OR_K, state=UNKNOWN)
    tick(70)
    snap = ctrl.snapshot
    assert snap.result is plays and snap.detail == WAITING and not snap.unsure


@pytest.mark.parametrize("held", [True, False])
def test_a_rack_tile_that_the_hand_covers_in_part_is_no_new_one(held):
    """The S is in the hand and lies over the O, which looks like another S."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    plays = ctrl.snapshot.result
    assert not held or ctrl.hold_move(0)
    rec.current.rack = reading("CATS", uncertain_rack=(3,), maybe=("S", "X")).rack
    rec.current.cells[7][7] = of_another_color("S", only=True)
    tick(30)
    assert ctrl.snapshot.result is plays and (ctrl.hold is not None) == held


@pytest.mark.parametrize("held", [True, False])
@pytest.mark.parametrize("beside, stays", [((8, 8), True), ((7, 8), True), ((3, 3), False)])
def test_what_the_hand_leaves_of_a_square_is_no_proof_of_another_letter(beside, stays, held):
    """The tile leaves a strip of a square in view that looks like an I. That can only be if it
    makes a square beside it unclear."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    plays = ctrl.snapshot.result
    assert not held or ctrl.hold_move(0)
    rec.current = with_labels("CATS", 0)
    rec.current.cells[7][7] = of_another_color("I", only=True)
    rec.current.cells[beside[0]][beside[1]] = replace(X_OR_K, state=UNKNOWN)
    tick(12)
    assert (ctrl.snapshot.result is plays) == (stays or held)
    tick(50)
    assert (ctrl.snapshot.result is plays) == stays
    assert (ctrl.hold is not None) == (stays and held)


@pytest.mark.parametrize("letters, stays", [("I", True), ("IT", False)])
def test_a_tile_in_the_hand_looks_like_one_clear_letter_at_most(letters, stays):
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    plays = ctrl.snapshot.result
    rec.current = with_labels("CATS", 0, dict(zip([(7, 7), (7, 8)], letters, strict=False)))
    rec.current.cells[8][7] = X_OR_K
    tick(12)
    assert (ctrl.snapshot.result is plays) == stays


@pytest.mark.parametrize(
    "new, unclear",
    [
        ({(6, 8): "S", (9, 8): "S"}, ((9, 9),)),  # the S in the hand shows its letter
        ({}, ((6, 8), (6, 9), (6, 10), (6, 11), (6, 12))),
    ],
    ids=["one S too many", "five squares"],
)
def test_a_tile_in_the_hand_does_not_hide_a_move_of_somebody_else(new, unclear):
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    plays = ctrl.snapshot.result
    rec.current = with_labels("CATO", 0, new)
    for r, c in unclear:
        rec.current.cells[r][c] = X_OR_K
    tick()
    assert ctrl.snapshot.result is not plays


@pytest.mark.parametrize("equal_frames", [False, True])
def test_a_tile_in_the_hand_can_lie_over_a_played_one_and_an_empty_square(equal_frames):
    """It leaves an unclear part of the T in view, and a strip of the empty square. An equal frame
    is not read again, and the T is a known tile from the first look on."""
    rec, ctrl, tick = make("CATSO")
    rec.tracks_view, picture = False, [0]
    size = (0, 0, 100, 100)
    rec.cal = SimpleNamespace(image_size=size[2:], grid=GRID, rack_band=size, masks=[])
    if equal_frames:
        ctrl.source = CallableSource(lambda: np.full((100, 100, 3), picture[0], np.uint8))
    rec.current = with_labels("CATSO", 0)
    tick(12)
    plays = ctrl.snapshot.result
    rec.current, picture[0] = with_labels("CATS", 0), 60
    rec.current.cells[6][7] = replace(X_OR_K, candidates=("X", "T"))
    rec.current.cells[7][7] = of_another_color("I", only=True)
    for _ in range(30):
        tick()
        assert ctrl.snapshot.result is plays


@pytest.mark.parametrize("rack, known", [("CATSO", True), ("CATSOTE", False)])
def test_a_label_with_a_certain_letter_does_not_stop_the_plays(rack, known):
    """It has the color of tiles that are not submitted, but no tile left the rack."""
    rec, ctrl, tick = make(rack)
    rec.current = with_labels(rack, 0)
    tick(12 if known else 0)
    rec.current = with_labels(rack, 1, state=TENTATIVE, **CLEAR)
    tick(20)
    assert ctrl.snapshot.status == Status.READY


@pytest.mark.parametrize("known", [True, False])
def test_a_label_does_not_stop_the_plays_when_the_bag_is_empty(known):
    """It has the color of tiles that are not submitted, and none of the player's tiles is out."""
    rec, ctrl, tick = make("CATO")
    rec.current = with_labels("CATO", 0)
    tick(12 if known else 0)
    for new in {}, {(5, 6): "C"}:
        rec.current = with_labels("CATO", 1, new, state=TENTATIVE)
        tick(20)
        assert ctrl.snapshot.status == Status.READY and ctrl.snapshot.rack == Counter("CATO")


def test_an_unclear_tile_of_a_move_does_not_stop_the_plays_when_the_bag_is_empty():
    """The rack is not full, but none of the player's tiles is out."""
    rec, ctrl, tick = make("CATO")
    for c, look in (5, played("C")), (4, replace(X_OR_K, state=UNKNOWN)):
        rec.current.cells[6][c] = look
        tick(12)
    assert ctrl.snapshot.status == Status.READY and ctrl.snapshot.unsure


@pytest.mark.parametrize("state", [TENTATIVE, UNKNOWN])
@pytest.mark.parametrize("highlight", [True, False])
def test_a_label_does_not_hide_that_the_last_move_is_complete(state, highlight):
    """With an empty bag the rack stays short. A label that appeared meanwhile is not one of the
    tiles that left it, because all of them are played."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    rec.current = with_labels("TO", 1, ABOVE_T, state=state)
    for r, c in ABOVE_T if highlight else ():
        rec.current.cells[r][c].state = RECENT
    tick(12)
    assert (ctrl.snapshot.rack == Counter("TO")) == highlight
    rec.current = with_labels("TO", 1, {**ABOVE_T, (7, 5): "O", (8, 5): "T"}, state=state)
    tick(12)
    assert ctrl.snapshot.status == Status.READY and ctrl.snapshot.rack == Counter("TO")


@pytest.mark.parametrize("star", [True, False])
def test_a_lone_unclear_tile_of_the_first_look_counts_before_the_first_play(star):
    rec, ctrl, tick = make("CATO")
    rec.current.cells[6][6] = replace(X_OR_K, state=TENTATIVE)
    rec.current.start_open = star
    tick(20)
    assert (ctrl.snapshot.detail == WAITING) == star


@pytest.mark.parametrize("squares, waits", [([(9, 9), (9, 10)], True), ([(9, 9), (3, 3)], False)])
def test_unclear_tiles_of_the_first_look_that_touch_are_no_labels(squares, waits):
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CAT", 0)
    for r, c in squares:
        rec.current.cells[r][c] = replace(X_OR_K, state=TENTATIVE)
    tick(20)
    assert (ctrl.snapshot.detail == WAITING) == waits


@pytest.mark.parametrize("labels", [1, 2])
@pytest.mark.parametrize("rack", ["CATS", "CAT"])
def test_a_label_does_not_keep_a_short_rack_waiting(rack, labels):
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", labels)
    tick(12)
    rec.current = with_labels(rack, labels)
    tick(60)
    assert ctrl.snapshot.status == Status.READY and ctrl.snapshot.rack == Counter(rack)


def test_a_label_on_an_empty_board_does_not_end_a_held_play():
    rec, ctrl, tick = make("CATSO")
    tick(12)
    assert ctrl.hold_move(0)
    rec.current.cells[12][12] = X_OR_K
    tick(70)
    assert ctrl.hold is not None


def test_a_label_that_was_out_of_view_is_known():
    """The loop confirms a view without the label. Then a tile is lifted, and the label is back."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 1)
    tick(12)
    rec.current = with_labels("CATSO", 0)
    rec.current.cells[12] = [OUT_OF_VIEW] * W
    tick(12)
    rec.current = with_labels("CATS", 1)
    tick(70)
    assert not ctrl.snapshot.detail and ctrl.snapshot.rack == Counter("CATS")


def test_a_label_does_not_submit_a_placed_tile():
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 1)
    tick(12)
    rec.current = with_labels("CATO", 1, {(6, 8): "S"})
    tick(70)
    assert ctrl.snapshot.detail == WAITING and ctrl.snapshot.board.get(6, 8) is None


@pytest.mark.parametrize("labels", [(0,), (1, 0)])
def test_a_lone_unclear_tile_from_the_rack_waits_for_the_submit(labels):
    """The player can put down the last letter of a word first, also where a label was."""
    rec, ctrl, tick = make("CATSO")
    for count in labels:
        rec.current = with_labels("CATSO", count)
        tick(12)
    rec.current = with_labels("CATS", 1)
    tick(70)
    assert ctrl.snapshot.detail == WAITING and ctrl.snapshot.rack == Counter("CATSO")


@pytest.mark.parametrize("rack, looks", [("CATSO", 12), ("CATS", 70)])
def test_a_lone_letter_is_a_tile_as_soon_as_another_one_joins_it(rack, looks):
    """With a tile out of the rack, both squares can be under the player's hand for 5 seconds."""
    rec, ctrl, tick = make("CATSO")
    word = {(6, 5): "C", (6, 6): "A", (6, 7): "T", (6, 9): "S"}
    rec.current = reading("CATSO", word)  # the opponent puts down the last letter first
    tick(12)
    assert ctrl.snapshot.board.get(6, 7) and not ctrl.snapshot.board.get(6, 9)
    rec.current = reading(rack, word)
    rec.current.cells[6][8] = X_OR_K
    tick(looks)
    assert ctrl.snapshot.board.get(6, 9) and ctrl.snapshot.unsure[0][:2] == ("cell", (6, 8))


@pytest.mark.parametrize("label", [False, True])
def test_a_letter_that_may_be_a_blank_is_a_tile_beside_another_one(label):
    """The bag is empty. An S that joins the O is a second new tile, so the O is not only the
    player's. An unclear shape beside it can be a label."""
    rec, ctrl, tick = make("CATSO")
    for rack, new in ("CATSO", {}), ("CATS", {(6, 8): "O"}):
        rec.current = with_labels(rack, 0, new)
        rec.current.cells[6][9] = X_OR_K if label else maybe_blank("S")
        tick(70)
    assert (ctrl.snapshot.detail == WAITING) == label
    assert ctrl.snapshot.rack == Counter("CATSO" if label else "CATS")


@pytest.mark.parametrize("calibrated", [False, True])
@pytest.mark.parametrize("letter, stays", [("S", True), ("O", False), ("O?", False)])
def test_a_letter_that_the_word_list_corrected_does_not_end_a_held_play(letter, stays, calibrated):
    """CST is no word, so the S is an A. The view shows an S all the time, or an O later."""
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", {(6, 5): "C", (6, 7): "T"})
    rec.current.cells[6][6] = weak = played("S", letter_score=0.9, candidates=("S", "A"))
    if calibrated:
        ctrl.soft = False
        rec.current.cells[7][5] = X_OR_K
        tick(12)
        rec.current.cells[7][5] = CellRead()
        assert ctrl.apply_corrections({(7, 5): None})
    tick(12)
    assert ctrl.snapshot.board.letter(6, 6) == "A" and ctrl.hold_move(0)
    rec.current = copy.deepcopy(rec.current)
    rec.current.cells[6][6] = maybe_blank("O") if "?" in letter else replace(weak, letter=letter)
    tick(70)
    assert (ctrl.hold is not None) == stays


def test_the_ghost_leaves_a_board_that_stays_hidden_and_still():
    rec, ctrl, tick = make("CATSO")
    picture = [0]
    ctrl.source = CallableSource(lambda: np.full((100, 100, 3), picture[0], np.uint8))
    tick(8)
    assert ctrl.hold_move(0)
    tick(2)
    picture[0], rec.current.visible = 60, False
    tick(10)
    assert ctrl.last_grid is not None
    tick(40)
    assert ctrl.last_grid is None and ctrl.hold is not None


def test_a_new_unclear_tile_is_never_played_over():
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", board={(4, 4): "A", (4, 5): "T"})
    tick(12)
    rec.current = reading("CATSO", board={(4, 4): "A", (4, 5): "T"})
    rec.current.cells[4][6] = played("X", uncertain=True, letter_score=0.5, candidates=("X", "K"))
    tick(12)
    snap = ctrl.snapshot
    assert snap.status == Status.READY and snap.board.is_unknown(4, 6)
    assert [where for _, where, *_ in snap.unsure] == [(4, 6)]
    assert all((t.row, t.col) != (4, 6) for m in snap.result.moves for t in m.tiles)


def test_a_question_follows_its_rack_tile():
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", uncertain_rack=(4,))
    tick(10)
    assert ctrl.snapshot.unsure[0][:2] == ("rack", 4)
    rec.current = reading("OCATS", uncertain_rack=(0,))
    tick(10)
    assert ctrl.snapshot.unsure[0][:2] == ("rack", 0) and "tile 1" in ctrl.snapshot.notice


@pytest.mark.parametrize("leave", ["rescan", "release_hold", "pause"])
def test_a_question_goes_at_once_when_its_position_is_left(leave):
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", uncertain_rack=(4,))
    tick(10)
    assert ctrl.snapshot.unsure and ctrl.hold_move(0)
    getattr(ctrl, leave)()
    assert not ctrl.snapshot.unsure and not ctrl.snapshot.notice
    assert not ctrl.confirm_tile("rack", 4, "O")


def test_a_guessed_letter_is_looked_at_again():
    rec, ctrl, tick = make("CATSO")

    def look(best, other, right):
        r = reading("CATSO", board={(4, 3): "C", (4, 5): right})
        r.cells[4][4] = played(best, uncertain=True, letter_score=0.5, candidates=(best, other))
        return r

    rec.current = look("S", "A", "T")
    tick(12)
    assert ctrl.snapshot.board.letter(4, 4) == "A"
    rec.current = look("S", "O", "T")  # the shape is clearer now, and it is not an A
    tick(12)
    assert ctrl.snapshot.board.letter(4, 4) == "O"


def test_an_open_view_is_full_after_a_partial_one():
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", board={(4, 4): "A", (4, 5): "T"})
    whole = copy.deepcopy(rec.current)
    for row in rec.current.cells[8:]:
        row[:] = [CellRead(state="unseen") for _ in row]
    tick(12)
    assert ctrl.snapshot.coverage == "partial"
    rec.current = whole
    tick(12)
    assert ctrl.snapshot.coverage == "full" and not ctrl.snapshot.board.has_unknown()


def test_a_changed_number_ends_the_old_plays():
    rec, ctrl, tick = make("CATSO")

    def numbered(value):
        r = reading("CATSO", board={(4, 4): "A"})
        r.cells[4][5] = played("T", value=value)
        return r

    rec.current = numbered(3)
    tick(12)
    assert ctrl.snapshot.board.stamps == {(4, 5): 3}
    rec.current = numbered(9)
    tick()
    assert ctrl.snapshot.result is None
    tick(11)
    assert ctrl.snapshot.board.stamps == {(4, 5): 9}
    assert [(m.tiles, m.score) for m in ctrl.snapshot.result.moves] == fresh_plays(rec)


@pytest.mark.parametrize("value, stays", [(3, True), (1, False)])
def test_a_learned_letter_value_is_not_another_number(value, stays):
    """The T shows a 3. That becomes its letter's own value, or the T shows a 1 instead."""
    rec, ctrl, tick = game_with_an_answered_blank(6)
    rec.current = reading("CATSO", board={(6, 5): "C", (6, 7): "T", (6, 8): "S"})
    rec.current.cells[6][6] = maybe_blank("A")
    rec.current.cells[6][7] = played("T", value=3)
    tick(12)
    assert ctrl.snapshot.board.stamps == {(6, 7): 3} and ctrl.hold_move(0)
    rec.current = copy.deepcopy(rec.current)
    rec.current.base_values = {"T": value}
    rec.current.cells[6][7] = played("T", own_value=True)
    tick(12)
    assert (ctrl.hold is not None) == stays
    ctrl.release_hold()
    tick(12)
    assert (ctrl.snapshot.board.get(6, 6) == ("A", True)) == stays


def slow_search(ctrl):
    """The answers of the solver wait in the list until its poll returns them."""
    late, poll = [], ctrl.solver.poll
    ctrl.solver.poll = lambda: late.extend(poll()) or []
    return late


@pytest.mark.parametrize("taken_back", [False, True])
def test_a_search_ends_after_the_player_placed_a_tile(taken_back):
    """It counts if it is for the position before that tile, and not for an older one."""
    rec, ctrl, tick = make("CATSO")
    first, second = {(6, 6): "A", (6, 7): "T"}, {(6, 6): "A", (6, 7): "T", (6, 5): "C"}
    rec.current = reading("CATSO", first)
    tick(12)
    plays = ctrl.snapshot.result
    rec.current = reading("CATSO", second)
    tick(12)
    late = slow_search(ctrl)
    rec.current = reading("CATSO", second)
    rec.current.cells[6][5] = played("C", value=9)  # its number can be read now
    tick(6)
    assert ctrl.snapshot.detail == "Updating" and late
    board = first if taken_back else second
    if taken_back:
        rec.current = reading("CATSO", first)
        tick(12)
        assert ctrl.snapshot.result is plays
    rec.current = reading("CATS", {**board, (7, 7): "O"})
    tick(3)
    assert ctrl.snapshot.detail == WAITING and not ctrl.snapshot.board.stamps
    ctrl.solver.poll = lambda: late
    tick()
    snap = ctrl.snapshot
    assert snap.detail == WAITING and snap.rack == Counter("CATSO")
    assert (snap.result is plays) == taken_back
    assert snap.board.stamps == ({} if taken_back else {(6, 5): 9})


@pytest.mark.parametrize("doubt", [{}, {"uncertain": True, "candidates": ("A", "O")}])
def test_a_tile_that_covers_a_played_one_does_not_wait_forever(doubt):
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", board={(6, 7): "T"})
    rec.current.cells[6][6] = played("A", **doubt)
    tick(40)
    assert ctrl.snapshot.board.letter(6, 6) == "A"
    rec.current = reading("CATS", board={(6, 6): "O", (6, 7): "T"})
    tick(40)
    assert ctrl.snapshot.detail == WAITING
    tick(30)
    snap = ctrl.snapshot
    assert snap.status == Status.READY and not snap.detail and snap.rack == Counter("CATS")
    assert snap.board.letter(6, 6) == "O"


def zoomed(rack, board, size):
    r = reading(rack, board=board)
    r.grid = Grid(0, 0, size, size, H, W)
    return r


def game_with_an_answered_blank(row, size=10):
    """C A T S in one row, where the player named the A a blank."""
    rec, ctrl, tick = make("CATSO")
    rec.current = zoomed("CATSO", {(row, 5): "C", (row, 7): "T", (row, 8): "S"}, size)
    rec.current.cells[row][6] = played("A", blank=True, uncertain=True, blank_unsure=True)
    tick(12)
    assert ctrl.confirm_tile("cell", (row, 6), "a")
    tick(12)
    assert ctrl.snapshot.board.get(row, 6) == ("A", True)
    return rec, ctrl, tick


I_NOT_T = played("I", letter_score=0.995, candidates=("I", "T"))


@pytest.mark.parametrize(
    "sizes, changed, lasts",
    [
        ((20, 10), {7: I_NOT_T}, True),
        ((20, 10), {7: played("I", candidates=("I", "L"))}, True),
        ((20, 10), {7: maybe_blank("I", "L")}, True),
        ((20, 10), {7: I_NOT_T, 5: played("G")}, False),  # most of the tiles are other ones
        ((20, 20), {7: I_NOT_T}, False),
        ((10, 20), {7: I_NOT_T}, False),  # the nearer view is right
    ],
)
def test_a_letter_that_looks_like_another_from_afar_ends_a_hold_late(sizes, changed, lasts):
    rec, ctrl, tick = make("CATSO")
    word = {(6, 5): "C", (6, 6): "A", (6, 7): "T"}
    rec.current = zoomed("CATSO", word, sizes[0])
    tick(12)
    assert ctrl.hold_move(0)
    rec.current = zoomed("CATSO", word, sizes[1])
    for c, tile in changed.items():
        rec.current.cells[6][c] = tile
    tick(45)
    assert (ctrl.hold is not None) == lasts
    tick(10)
    assert ctrl.hold is None


@pytest.mark.parametrize("may_be_blank", [False, True])
def test_a_letter_that_only_a_near_view_reads_right_is_not_another_game(may_be_blank):
    rec, ctrl, tick = game_with_an_answered_blank(6)
    near = zoomed("CATSO", {(6, 5): "C", (6, 7): "T", (6, 8): "S"}, 20)
    near.cells[6][6] = played("A", blank=True, uncertain=True, blank_unsure=True)
    tile = maybe_blank("I", "T") if may_be_blank else played("I", candidates=("I", "T"))
    near.cells[6][7] = replace(tile, letter_score=0.999)
    rec.current = near
    tick(12)
    snap = ctrl.snapshot
    assert snap.board.get(6, 6) == ("A", True)
    if may_be_blank:
        assert snap.board.is_unknown(6, 7)
        assert list(snap.unsure) == [("cell", (6, 7), "I", ("I", "i", "T", "t"))]
    else:
        assert snap.board.letter(6, 7) == "I" and not snap.unsure


def test_a_possible_blank_with_another_letter_shows_another_game():
    rec, ctrl, tick = game_with_an_answered_blank(6)
    rec.current = reading("CATSO", board={(6, 5): "C", (6, 7): "T"})
    rec.current.cells[6][6], rec.current.cells[6][8] = maybe_blank("A"), maybe_blank("T", "S")
    tick(12)
    assert [where for _, where, *_ in ctrl.snapshot.unsure] == [(6, 6), (6, 8)]


def test_an_old_answer_is_not_used_where_another_tile_cannot_be_the_old_one():
    rec, ctrl, tick = game_with_an_answered_blank(6)
    new = zoomed("SOAXT", {(6, 6): "A"}, 20)
    new.cells[6][5], new.cells[6][8] = CellRead(state="unseen"), CellRead(state="unseen")
    new.cells[6][7] = played("X", uncertain=True, letter_score=0.5, candidates=("X", "K"))
    rec.current = new
    tick(12)
    assert ctrl.snapshot.board.get(6, 6) == ("A", False)


@pytest.mark.parametrize(
    "rack, placed, unclear",
    [
        ("CATSO", (5, 6, 7), ()),
        ("CATSO", (5, 6, 7), (6,)),
        ("CATSO", (5, 6, 7), (5, 6)),
        ("CATO", (7,), (7,)),
        ("ATO", (5, 7), (5, 7)),
    ],
)
def test_tiles_that_are_not_submitted_are_never_left_out_of_the_board(rack, placed, unclear):
    """No play may be shown for a board without tiles that are in view."""
    rec, ctrl, tick = make("CATSO")
    rec.current = reading(rack, board={(6, 5): "C", (6, 6): "A", (6, 7): "T"})
    for c in placed:
        cell, doubt = rec.current.cells[6][c], c in unclear
        rec.current.cells[6][c] = replace(cell, state=TENTATIVE, uncertain=doubt)
    for _ in range(30):
        tick()
        assert ctrl.snapshot.result is None
    assert (ctrl.snapshot.status, ctrl.snapshot.detail) == (Status.READING, WAITING)


def test_unclear_tiles_that_are_not_submitted_count_also_after_another_move():
    rec, ctrl, tick = make("CATSO")
    word = {(6, 6): "A", (6, 7): "T"}
    rec.current = reading("CATSO", word)
    tick(12)
    rec.current = reading("ATO", {**word, (7, 7): "O"})  # the opponent made TO
    for c in (5, 8):
        rec.current.cells[6][c] = replace(X_OR_K, state=TENTATIVE)
    tick(70)
    assert (ctrl.snapshot.status, ctrl.snapshot.detail) == (Status.READING, WAITING)


@pytest.mark.parametrize(
    "look, move",
    [({"letter": "S", **CLEAR}, "O"), ({"letter": "S", **CLEAR}, "S"), ({}, "O")],
    ids=["clear", "clear, and the same letter", "unclear"],
)
def test_a_lone_tile_that_is_not_submitted_counts_after_another_move(look, move):
    """The player puts down the last letter of a word first, and an opponent plays."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    rec.current = with_labels("CATO", 1, {(7, 7): move}, state=TENTATIVE, **look)
    tick(70)
    assert (ctrl.snapshot.status, ctrl.snapshot.detail) == (Status.READING, WAITING)


def test_a_placed_tile_that_may_be_a_blank_counts_although_none_left_the_rack():
    """The loop saw this rack for the first time when the tile was in the player's hand."""
    rec, ctrl, tick = make("CATO")
    rec.current = with_labels("CATO", 0)
    tick(12)
    rec.current.cells[6][8] = replace(maybe_blank("S"), state=TENTATIVE)
    tick(30)
    assert (ctrl.snapshot.status, ctrl.snapshot.detail) == (Status.READING, WAITING)


@pytest.mark.parametrize(
    "placed, label, under",
    [
        ((2, 2), None, ((9, 9), (9, 10), (10, 9), (10, 10))),
        ((6, 8), (2, 2), ((9, 9), (9, 10), (10, 9), (10, 10))),
        ((2, 2), None, ((9, 9), (10, 10))),
        ((9, 9), None, ((9, 9), (9, 10), (10, 9), (10, 10))),
    ],
)
def test_a_placed_tile_counts_beside_the_next_one_in_the_hand(placed, label, under):
    """An opponent played, so no plays are left to wait with. The S is on the board, alone, beside
    the T or under the O, which lies over up to four squares."""
    word = {(6, 6): "A", (6, 7): "T"}
    rec, ctrl, tick = make("CATSOTE")
    rec.current = reading("CATSOTE", word)
    tick(12)
    rec.current = reading("CATTE", {**word, (7, 7): "N"})
    for r, c in (placed, label or placed, *under):
        rec.current.cells[r][c] = replace(X_OR_K, state=UNKNOWN)
    tick(70)
    assert (ctrl.snapshot.status, ctrl.snapshot.detail) == (Status.READING, WAITING)


@pytest.mark.parametrize(
    "unclear, waits",
    [(((9, 9), (9, 10)), False), (((6, 8), (2, 2)), True)],
    ids=["in the hand", "placed, and a label"],
)
def test_a_tile_counts_after_a_move_of_somebody_else_only_if_it_was_placed(unclear, waits):
    """The rack misses one tile. In the hand, it lies over two empty squares."""
    word = {(6, 6): "A", (6, 7): "T"}
    rec, ctrl, tick = make("CATSOTE")
    rec.current = reading("CATSOTE", word)
    tick(12)
    rec.current = reading("CATSTE", {**word, (7, 7): "N"})
    for r, c in unclear:
        rec.current.cells[r][c] = replace(X_OR_K, state=UNKNOWN)
    tick(70)
    assert (ctrl.snapshot.detail == WAITING) == waits
    assert waits or ctrl.snapshot.board.get(7, 7) == ("N", False)


@pytest.mark.parametrize("label", [True, False])
def test_before_the_first_play_not_every_shape_is_a_tile_that_is_not_submitted(label):
    """The reader marks all of them so. A label is there while the rack is full. A tile in the hand
    can lie over two squares, and then the plays for all tiles stay."""
    rack = "CATSOTE"[: PROFILE.rack_size]
    rec, ctrl, tick = make(rack)
    for tiles, looks in ((rack, 12), (rack[:-1], 60)):
        rec.current = reading(tiles)
        for r, c in ((9, 9),) if label else ((8, 8), (8, 9))[: 2 * (tiles != rack)]:
            rec.current.cells[r][c] = replace(X_OR_K, state=TENTATIVE)
        tick(looks)
        assert ctrl.snapshot.status == Status.READY
        assert ctrl.snapshot.rack == Counter(tiles if label else rack)


def test_known_tiles_under_a_lifted_one_are_not_another_game():
    """The opponent plays at the same time, so the view does not fit the last position."""
    rec, ctrl, tick = game_with_an_answered_blank(6)
    board = {(6, 5): "C", (6, 7): "T", (6, 8): "S", (7, 7): "O"}
    rec.current = reading("CTSO", board)
    for r, c in ((5, 5), (5, 6), (6, 5), (6, 6)):
        look = {"letter_score": 0.5, "candidates": ("X", "K")}
        rec.current.cells[r][c] = played("X", uncertain=True, **look)
    tick(12)
    rec.current = reading("CATSO", board)
    rec.current.cells[6][6] = played("A", blank=True, uncertain=True, blank_unsure=True)
    tick(12)
    snap = ctrl.snapshot
    assert snap.board.get(6, 6) == ("A", True) and not snap.unsure


def test_a_tile_can_be_in_the_hand_although_the_rack_is_as_it_was_confirmed():
    """An opponent played while the O was lifted, so the rack was confirmed without it."""
    rec, ctrl, tick = game_with_an_answered_blank(6)
    board = {(6, 5): "C", (6, 7): "T", (6, 8): "S", (7, 7): "A"}
    blank = played("A", blank=True, uncertain=True, blank_unsure=True)
    rec.current = reading("CATS", board)
    rec.current.cells[6][6] = blank
    tick(12)
    assert ctrl.snapshot.rack == Counter("CATS")
    rec.current = reading("CTSO", board)  # the O is back, and the A is over the board
    for r, c in ((6, 6), (6, 7), (7, 6), (7, 7)):
        look = {"letter_score": 0.5, "candidates": ("X", "K")}
        rec.current.cells[r][c] = played("X", uncertain=True, **look)
    tick(12)
    rec.current = reading("CATSO", board)
    rec.current.cells[6][6] = blank
    tick(12)
    snap = ctrl.snapshot
    assert snap.board.get(6, 6) == ("A", True) and not snap.unsure


X_OR_K = played("X", uncertain=True, letter_score=0.5, candidates=("X", "K"))
OUT_OF_VIEW = CellRead(state="unseen")


@pytest.mark.parametrize(
    "rack, was, now, first, asked_again",
    [
        ("CATSO", X_OR_K, played("T"), OUT_OF_VIEW, True),
        ("CATSO", X_OR_K, CellRead(), OUT_OF_VIEW, False),  # something else than a tile was there
        ("CATSO", X_OR_K, CellRead(), X_OR_K, True),  # but not if a known tile changed too
        ("CATSO", maybe_blank("T", "S"), played("S"), OUT_OF_VIEW, True),
        ("CATSO", X_OR_K, played("X"), OUT_OF_VIEW, False),  # the same tile is clear by now
        ("CATSO", X_OR_K, played("X"), X_OR_K, False),  # so two tiles fit, and only the C does not
        ("CATS", X_OR_K, CellRead(), OUT_OF_VIEW, False),  # it was in the player's hand
    ],
)
def test_an_unclear_tile_can_tell_two_games_apart(rack, was, now, first, asked_again):
    """The answered blank fits the new board too, and no other clear tile is in view."""
    rec, ctrl, tick = game_with_an_answered_blank(6)

    def beside_the_blank(rack, cell, first=OUT_OF_VIEW):
        rec.current = reading(rack)
        rec.current.cells[6][5:9] = first, maybe_blank("A"), cell, OUT_OF_VIEW

    ctrl.memory.tiles.pop((6, 7))  # its T was never clear
    beside_the_blank(rack, was)
    tick(70)
    assert ctrl.snapshot.board.get(6, 6) == ("A", True)
    beside_the_blank("CATSO", now, first)
    tick(12)
    assert (ctrl.snapshot.board.get(6, 6) != ("A", True)) == asked_again


@pytest.mark.parametrize("now, asked_again", [(CellRead(), True), (X_OR_K, False)])
def test_a_shape_that_went_is_a_sign_beside_another_one(now, asked_again):
    """The A and the T are as before. The C looks like another tile."""
    rec, ctrl, tick = game_with_an_answered_blank(6)
    rec.current = copy.deepcopy(rec.current)
    rec.current.cells[7][6] = X_OR_K
    tick(12)
    rec.current = copy.deepcopy(rec.current)
    rec.current.cells[6][5], rec.current.cells[6][8] = X_OR_K, OUT_OF_VIEW
    rec.current.cells[7][6] = now
    tick(70)
    assert (ctrl.snapshot.board.get(6, 6) != ("A", True)) == asked_again


@pytest.mark.parametrize("seconds", [0.5, 1.5, 7])
def test_what_passes_over_empty_squares_does_not_show_another_game(seconds):
    """A badge or an animation can look like some unclear letters."""
    rec, ctrl, tick = game_with_an_answered_blank(6)
    without = rec.current
    rec.current = copy.deepcopy(without)
    for r, c in ((5, 6), (5, 7), (4, 6), (4, 7)):
        rec.current.cells[r][c] = X_OR_K
    tick(int(10 * seconds))
    rec.current = without
    tick(12)
    snap = ctrl.snapshot
    assert snap.board.get(6, 6) == ("A", True) and not snap.unsure


def test_a_tile_that_became_clear_does_not_show_another_game():
    rec, ctrl, tick = game_with_an_answered_blank(6)
    row = {(6, 5): "C", (6, 7): "T", (6, 8): "S"}
    alone = reading("CATSO", {(7, 7): "O"})
    alone.cells[6][5:9] = [OUT_OF_VIEW] * 4
    for view, new in (reading("CATSO", row), X_OR_K), (reading("CATSO", row), played("O")):
        view.cells[6][6], view.cells[7][7] = maybe_blank("A"), new
        rec.current = view
        tick(12)
    rec.current = alone
    tick(12)
    rec.current = view
    tick(12)
    assert ctrl.snapshot.board.get(6, 6) == ("A", True) and not ctrl.snapshot.unsure


def from_afar(unseen, middle):
    """The view of a row C A T S from another zoom, with some of its squares out of view and a
    new tile."""
    row = {(6, 5): "C", (6, 6): "A", (6, 7): "T", (6, 8): "S"}
    view = zoomed("CATSO", {**row, (7, 7): "O"}, 10)
    view.cells[6][6] = middle
    for c in unseen:
        view.cells[6][c] = CellRead(state="unseen")
    return view


CLEAR_A = played("A", letter_score=0.95, candidates=("A", "O"))
CLEAR_O = played("O", letter_score=0.95, candidates=("O", "A"))


@pytest.mark.parametrize(
    "named, shown, unseen, choices",
    [
        ("a", CLEAR_A, (5, 8), ("A", "a")),
        ("A", CLEAR_O, (5, 8), ("O", "A")),
        ("a", CLEAR_O, (5, 8), ("O", "o", "A", "a")),
        ("a", CLEAR_A, (8,), None),  # two tiles look as before
        ("A", CLEAR_O, (8,), None),
    ],
)
def test_a_known_tile_needs_others_to_replace_a_clear_one(named, shown, unseen, choices):
    """Another zoom can explain the difference, but so can another game."""
    rec, ctrl, tick = game_with_an_answered_blank(6, 20)
    assert ctrl.memory.tiles[(6, 6)][:2] == ("A", True)
    ctrl.memory.remember(6, 6, ("A", named == "a"), 20)
    rec.current = from_afar(unseen, shown)
    for _ in range(3):  # it stays so
        tick(12)
        snap = ctrl.snapshot
        if choices is None:
            assert snap.board.get(6, 6) == ("A", named == "a") and not snap.unsure
        else:
            assert snap.board.is_unknown(6, 6)
            assert [(where, ways) for _, where, _, ways in snap.unsure] == [((6, 6), choices)]
    for answer in choices or ():
        assert ctrl.confirm_tile("cell", (6, 6), answer) == (answer == choices[0])
    if choices:
        tick(12)
        assert ctrl.snapshot.board.get(6, 6) == (choices[0], False) and not ctrl.snapshot.unsure


@pytest.mark.parametrize("shows", ["O", "I"])
@pytest.mark.parametrize("opponent", [False, True])
@pytest.mark.parametrize("seconds", [1, 4, 8])
def test_a_tile_in_the_hand_covers_a_played_one(seconds, opponent, shows):
    """The O of the rack lies over the T for a while, or over a part of it and the square above.
    That is no other game, and the T is there all the time."""
    rec, ctrl, tick = game_with_an_answered_blank(6)
    row = {(6, 5): "C", (6, 7): "T", (6, 8): "S"} | ({(7, 7): "A"} if opponent else {})
    for rack, over in (("CATS", {(6, 7): shows}), ("CATSO", {})):
        rec.current = reading(rack, row | over)
        rec.current.cells[6][6] = maybe_blank("A", "O")
        if over and shows == "I":
            rec.current.cells[5][7] = X_OR_K
        for _ in range(10 * seconds):
            tick()
            board = ctrl.snapshot.board
            assert board is None or (board.get(6, 6), board.letter(6, 7)) == (("A", True), "T")
    snap = ctrl.snapshot
    assert snap.status == Status.READY and not snap.unsure and snap.rack == Counter("CATSO")


@pytest.mark.parametrize("rack", ["CATO", "CATSO"])
def test_a_part_of_the_tile_in_the_hand_is_not_remembered(rack):
    """An opponent plays while the S lies over two squares and the T. On a third one, its edge
    looks like an I. That goes with the S, and it does not show another game. With all tiles in
    the rack, the I would be a played one."""
    rec, ctrl, tick = make("CATSO")
    games = []
    rec.new_game = lambda: games.append(1)
    board = {(6, 5): "C", (6, 6): "A", (6, 7): "T"}
    rec.current = reading("CATSO", board)
    tick(12)
    board |= {(4, 9): "A", (4, 10): "T"}
    rec.current = reading(rack, board | {(6, 8): "I"})
    rec.current.cells[5][7] = rec.current.cells[5][8] = X_OR_K
    tick(12)
    whole = rack == "CATSO"
    assert ctrl.memory.tiles.keys() == board.keys() | ({(6, 8)} if whole else set())
    rec.current = reading("CATSO", board)
    tick(12)
    assert bool(games) == whole
    assert {(t.row, t.col): t.letter for t in ctrl.snapshot.board.tiles()} == board


def test_a_label_over_a_known_tile_does_not_change_it():
    """A score lies over a part of the A. What is left looks like an O, and COT is a word too."""
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", {(6, 5): "C", (6, 6): "A", (6, 7): "T"})
    tick(12)
    plays = ctrl.snapshot.result
    rec.current = copy.deepcopy(rec.current)
    rec.current.cells[6][6] = played("O", uncertain=True, letter_score=0.3, candidates=("O", "C"))
    for _ in range(30):
        tick()
        assert ctrl.snapshot.result is plays and ctrl.snapshot.board.letter(6, 6) == "A"
        assert not ctrl.snapshot.unsure and not ctrl.snapshot.notice


@pytest.mark.parametrize("held", [False, True])
def test_a_tile_in_the_hand_covers_the_number_of_a_played_one(held):
    """The T of the rack has its letter's own value, and the played T under it shows a 3."""
    rec, ctrl, tick = make("CATSO")
    rec.current = reading("CATSO", {(6, 5): "C", (6, 6): "A", (6, 8): "S"})
    rec.current.cells[6][7] = played("T", value=3)
    rec.current.base_values = {"T": 1}
    tick(12)
    assert not held or ctrl.hold_move(0)
    rec.current = copy.deepcopy(rec.current)
    rec.current.rack = reading("CASO").rack
    rec.current.cells[6][7] = played("T", own_value=True)
    tick(70)
    assert ctrl.snapshot.board.stamps == {(6, 7): 3}
    assert (ctrl.hold is not None) == held and ctrl.memory.tiles[(6, 7)].stamp == 3


@pytest.mark.parametrize("letter, unclear", [("X", ()), ("X", (0,)), ("O", ())])
def test_a_new_game_is_seen_although_a_tile_left_the_rack(letter, unclear):
    """The O of the rack can lie over one square, but not over two. It does not look like an X,
    and a tile that is still in the rack lies nowhere else."""
    rec, ctrl, tick = game_with_an_answered_blank(6)
    look = {"uncertain_rack": unclear, "maybe": ("C", "G")}
    rec.current.rack = reading("CATSO", **look).rack
    tick(12)
    rec.current = reading("CATS", {(6, 5): letter, (6, 7): "T", (6, 8): "S"}, **look)
    rec.current.cells[6][6] = maybe_blank("A") if letter == "X" else played("O")
    tick(12)
    snap = ctrl.snapshot
    assert snap.status == Status.READY and snap.board.letter(6, 5) == letter
    assert ((6, 6) in [where for _, where, *_ in snap.unsure]) == (letter == "X")


def test_a_new_tile_in_a_short_rack_shows_that_none_is_in_the_hand():
    """The bag is empty: an X came for the S and the O. The next game can be told apart then."""
    rec, ctrl, tick = game_with_an_answered_blank(6)
    look = {"uncertain_rack": (0,), "maybe": ("C", "G")}
    for rack in ("CATSO", "CATX"):
        rec.current = copy.deepcopy(rec.current)
        rec.current.rack = reading(rack, **look).rack
        tick(60)
    rec.current = copy.deepcopy(rec.current)
    rec.current.cells[6][5] = rec.current.cells[6][7] = X_OR_K
    rec.current.cells[6][8] = OUT_OF_VIEW
    tick(12)
    assert ctrl.snapshot.board.get(6, 6) != ("A", True)


@pytest.mark.parametrize("square, under, away", [((6, 7), "T", (5, 8)), ((6, 9), "E", (5, 7, 8))])
def test_a_tile_from_a_new_rack_can_be_in_the_hand(square, under, away):
    """The full new rack was in view for less than three looks. The tile lies over one on the
    board."""
    rec, ctrl, tick = game_with_an_answered_blank(6)
    for rack, shows in ("XEKS", X_OR_K), ("XEKSO", played(under)):
        rec.current = copy.deepcopy(rec.current)
        rec.current.rack = reading(rack).rack
        for col in away:
            rec.current.cells[6][col] = OUT_OF_VIEW
        rec.current.cells[square[0]][square[1]] = shows
        tick(12)
    assert ctrl.snapshot.board.get(6, 6) == ("A", True)


def test_a_tile_in_the_hand_does_not_cover_two_tiles():
    """The unclear tile in the rack is a new one, so both the C and the O left the rack."""
    rec, ctrl, tick = game_with_an_answered_blank(6)
    board = {(6, 5): "O", (6, 6): "C", (6, 7): "T", (6, 8): "S"}
    rec.current = reading("XATS", board, uncertain_rack=(0,), maybe=("X", "K"))
    tick(70)
    assert ctrl.snapshot.board.letter(6, 5) == "O" and ctrl.snapshot.board.letter(6, 6) == "C"


def test_a_tile_that_was_played_is_not_in_the_hand():
    """The bag is empty, so the rack stays short. The next game has an O in place of the T."""
    rec, ctrl, tick = game_with_an_answered_blank(6)
    rec.current = copy.deepcopy(rec.current)
    rec.current.rack = reading("CATS").rack
    rec.current.cells[7][7] = CellRead("O", state=RECENT, letter_score=0.99)
    tick(70)
    assert ctrl.snapshot.board.get(7, 7) and ctrl.snapshot.rack == Counter("CATS")
    rec.current = copy.deepcopy(rec.current)
    rec.current.cells[6][7] = played("O")
    tick(12)
    assert ctrl.snapshot.board.letter(6, 7) == "O"


def test_a_new_game_has_the_grid_of_its_own_look():
    """The reader goes back to the last sure place for it, so its squares can be elsewhere than in
    the look that showed another game."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    there = replace(GRID, x0=40)
    rec.new_game = lambda: setattr(rec.current, "grid", there)
    rec.current = reading("CATSO", {(6, 5): "T", (6, 6): "O", (6, 7): "O"})
    for _ in range(12):
        tick()
        assert ctrl.last_grid == rec.current.grid
    assert rec.current.grid == there and ctrl.snapshot.status == Status.READY


def test_the_tiles_of_a_new_game_with_a_short_rack_are_known():
    """No tile left that rack, so what lies beside an unclear tile is no part of one in the hand."""
    rec, ctrl, tick = make("CATSO")
    rec.current = with_labels("CATSO", 0)
    tick(12)
    board = {(6, 5): "T", (6, 6): "O"}
    rec.current = reading("CATS", board)
    rec.current.cells[7][6] = X_OR_K
    tick(12)
    assert ctrl.snapshot.status == Status.READY and ctrl.memory.tiles.keys() == board.keys()


def test_the_tiles_of_another_game_are_known_after_a_doubt():
    rec, ctrl, tick = game_with_an_answered_blank(6, 20)
    rec.current = from_afar((5, 8), CLEAR_O)
    tick(12)
    assert [where for _, where, *_ in ctrl.snapshot.unsure] == [(6, 6)]
    rec.current = zoomed("CATSO", {(6, 6): "S", (6, 7): "X"}, 20)
    tick(12)
    assert ctrl.snapshot.board.get(6, 6) == ("S", False)
    rec.current.cells[6][6] = played("K", uncertain=True, letter_score=0.5, candidates=("K", "S"))
    tick(12)
    assert ctrl.snapshot.board.get(6, 6) == ("S", False) and not ctrl.snapshot.unsure


def test_the_word_list_can_tell_a_known_tile_from_a_clear_one():
    rec, ctrl, tick = make("CATSO")
    rec.current = zoomed("CATSO", {(6, 6): "A", (6, 7): "T"}, 20)
    tick(12)
    rec.current = zoomed("CATSO", {(6, 6): "A"}, 10)
    rec.current.cells[6][7] = played("I", letter_score=0.95, candidates=("I", "T"))
    tick(12)
    assert ctrl.snapshot.board.get(6, 7) == ("T", False) and not ctrl.snapshot.unsure


def test_the_word_list_does_not_choose_between_two_letters_that_fit():
    """COT and CAT are words. The known A and the clear O are the only signs of the game."""
    rec, ctrl, tick = make("CATSO")
    rec.current = zoomed("CATSO", {(6, 6): "A"}, 20)
    rec.current.cells[6][5] = rec.current.cells[6][7] = OUT_OF_VIEW
    tick(12)
    rec.current = zoomed("CATSO", {(6, 5): "C", (6, 7): "T"}, 10)
    rec.current.cells[6][6] = CLEAR_O
    tick(12)
    assert list(ctrl.snapshot.unsure) == [("cell", (6, 6), "O", ("O", "A"))]


def test_the_fullest_rack_belongs_to_its_game():
    rec, ctrl, tick = make("CATSOTT")
    rec.current = reading("CATSOTT", board={(6, 5): "C", (6, 6): "A", (6, 7): "T"})
    tick(12)
    rec.current = reading("CATSO", board={(6, 5): "T", (6, 6): "O"})  # with fewer tiles
    tick(12)
    assert ctrl.snapshot.board.letter(6, 6) == "O"
    rec.current = reading("CATSO")  # a third game: only a shape that cannot be the T shows it
    rec.current.cells[6][5] = played("X", uncertain=True, letter_score=0.5, candidates=("X", "K"))
    rec.current.cells[6][6] = played("C", uncertain=True, letter_score=0.5, candidates=("C", "O"))
    tick(12)
    assert [where for _, where, *_ in ctrl.snapshot.unsure] == [(6, 5), (6, 6)]


@pytest.mark.parametrize("equal_frames", [False, True])
@pytest.mark.parametrize("placed", [False, True])
def test_another_game_is_seen_after_a_partial_view(placed, equal_frames):
    """Also while the player waits with a placed X, which explains only its own square."""
    rec, ctrl, tick = game_with_an_answered_blank(10)
    picture = [0]
    if equal_frames:
        ctrl.source = CallableSource(lambda: np.full((100, 100, 3), picture[0], np.uint8))
    part = zoomed("CATSX", {(4, 4): "A", (4, 5): "T"}, 20)
    for row in part.cells[8:]:
        row[:] = [CellRead(state="unseen") for _ in row]
    rec.current, picture[0] = part, 60
    tick(12)
    assert ctrl.snapshot.coverage == "partial"
    board = {(4, 4): "A", (4, 5): "T", (10, 5): "D", (10, 6): "A", (10, 7): "T", (10, 8): "S"}
    board |= {(4, 6): "X"} if placed else {}
    rec.current, picture[0] = zoomed("CATS" if placed else "CATSX", board, 20), 120
    tick(12)
    assert (ctrl.snapshot.detail == WAITING) == placed
    tick(58)
    assert ctrl.snapshot.board.get(10, 6) == ("A", False)


def rows_in_view(rack, board, rows):
    """These tiles. Each A may be a blank."""
    part = reading(rack, board)
    for (r, c), letter in board.items():
        if letter == "A":
            part.cells[r][c] = maybe_blank("A")
    for r in set(range(H)) - set(rows):
        part.cells[r] = [CellRead(state="unseen") for _ in range(W)]
    return part


CAT = {(2, 4): "C", (2, 5): "A", (2, 6): "T"}
CAT_BELOW = {(8, 4): "C", (8, 5): "A", (8, 6): "T"}
TO, TO_BELOW = {(6, 8): "T", (6, 9): "O"}, {(9, 1): "T", (9, 2): "O"}


@pytest.mark.parametrize(
    "period, first, then, known, moves, asked",
    [
        ((6, 6), CAT, CAT_BELOW, CAT_BELOW, [(6, 0)], False),
        ((6, 6), CAT, CAT_BELOW | TO_BELOW, CAT_BELOW | TO_BELOW, [(6, 0)], False),
        ((6, 6), CAT | TO, CAT_BELOW | TO, CAT_BELOW | TO, [(0, 0), "forgotten"], True),
        ((6, 6), CAT | TO, TO | TO_BELOW, CAT | TO | TO_BELOW, [], False),
        ((5, 5), CAT, CAT_BELOW, CAT | CAT_BELOW, [], True),
        (None, CAT, CAT_BELOW, CAT | CAT_BELOW, [], True),
    ],
)
def test_tiles_that_turn_up_a_period_off_are_the_known_ones(
    period, first, then, known, moves, asked
):
    """Two views of a board with a repeating pattern. The first one was placed wrongly if its
    tiles are on other squares now. What the player said about them stays true. If a part of them
    was placed well, nothing shows which ones."""
    rec, ctrl, tick = make("CATSO")
    ctrl.profile, moved = replace(PROFILE, period=period), []
    rec.shift, rec.new_game = lambda *by: moved.append(by), lambda: moved.append("forgotten")
    rec.current = rows_in_view("CATSO", first, range(7))
    tick(12)
    assert ctrl.confirm_tile("cell", (2, 5), "a")
    rec.current = rows_in_view("CATSO", then, range(6, 13))
    tick(3)
    assert asked or (ctrl.snapshot.status == Status.READY and not ctrl.snapshot.unsure)
    tick(9)
    assert moved == moves
    assert [where for _, where, *_ in ctrl.snapshot.unsure] == ([(8, 5)] if asked else [])
    tiles = {square: tile.letter for square, tile in ctrl.memory.tiles.items()}
    assert tiles == {square: known[square] for square in known if not asked or square != (8, 5)}
    assert not moves or asked or ctrl.snapshot.board.get(8, 5) == ("A", True)


@pytest.mark.parametrize(
    "first, then",
    [
        ({(6, 8): "T", (7, 8): "O"}, {(12, 8): "T", (12, 9): "E"}),
        (
            {(2, 4): "S", (2, 5): "T", (2, 6): "O", (2, 7): "P"},
            {(8, 4): "S", (8, 5): "T", (8, 6): "E", (8, 7): "M"},
        ),
    ],
)
def test_a_few_equal_letters_a_period_off_are_chance(first, then):
    rec, ctrl, tick = make("CATSO")
    ctrl.profile = replace(PROFILE, period=(6, 6))
    rec.current = rows_in_view("CATSO", first, range(8))
    tick(12)
    rec.current = rows_in_view("CATSO", then, range(8, 13))
    tick(12)
    assert {square: tile.letter for square, tile in ctrl.memory.tiles.items()} == first | then


def test_a_hold_ends_when_its_view_was_placed_wrongly():
    rec, ctrl, tick = make("CATSO")
    ctrl.profile, rec.shift = replace(PROFILE, period=(6, 6)), lambda *by: None
    rec.current = rows_in_view("CATSO", CAT, range(7))
    tick(12)
    assert ctrl.confirm_tile("cell", (2, 5), "a")
    tick(12)
    assert ctrl.hold_move(0)
    rec.current = rows_in_view("CATSO", CAT_BELOW, range(6, 13))
    tick(12)
    assert ctrl.hold is None and set(ctrl.memory.tiles) == set(CAT_BELOW)
    assert ctrl.snapshot.board.get(8, 5) == ("A", True) and ctrl.snapshot.result.moves


@pytest.mark.parametrize("second", ["O", "L"])
def test_a_possible_blank_c_cannot_be_the_lifted_l(second):
    rec, ctrl, tick = make("TAXEL")
    board = {(6, 6): "A", (6, 7): "T"}
    rec.current = reading("TAXEL", board)
    tick(12)
    rec.current = reading("TAXE", board)
    tick(6)
    assert ctrl.snapshot.showing_result
    rec.current.cells[6][5] = maybe_blank("C", second)
    tick()
    assert not ctrl.snapshot.showing_result
    tick(11)
    snap = ctrl.snapshot
    assert snap.showing_result and snap.rack == Counter("TAXE")
    assert list(snap.unsure) == [("cell", (6, 5), "C", ("C", "c"))]


@pytest.mark.parametrize("letter", ["C", "L"])
def test_a_possible_blank_must_fit_the_held_rack(letter):
    rec, ctrl, tick = make("TAXEL")
    board = {(6, 6): "A", (6, 7): "T"}
    rec.current = reading("TAXEL", board)
    tick(12)
    assert ctrl.hold_move(0)
    rec.current = reading("TAXE", board)
    tick(6)
    rec.current.cells[6][5] = maybe_blank(letter, "L" if letter == "C" else "O")
    tick(49)
    assert ctrl.hold is not None
    tick(21)
    assert (ctrl.hold is not None) == (letter == "L")


def test_a_k_of_an_unknown_color_cannot_be_the_lifted_o():
    rec, ctrl, tick = make()
    board = {(6, 6): "A", (6, 7): "T"}
    rec.current = reading("CATSO", board)
    tick(12)
    rec.current = reading("CATS", board)
    tick(6)
    assert ctrl.snapshot.showing_result
    rec.current.cells[6][5] = replace(of_another_color("K"), candidates=("K", "O"))
    tick()
    assert not ctrl.snapshot.showing_result


@pytest.mark.parametrize("rack", ["CATSO", "CATXY"])
def test_one_clear_change_after_a_doubt_does_not_end_a_hold(rack):
    rec, ctrl, tick = make()
    board = {(6, 6): "A", (6, 7): "T"}
    rec.current = reading("CATSO", board)
    tick(12)
    assert ctrl.hold_move(0)
    rec.current = reading("CATSX", board)
    tick(10)
    rec.current = reading(rack, {**board, (6, 5): "C"} if rack == "CATSO" else board)
    tick()
    rec.current = reading("CATSO", board)
    tick(12)
    assert ctrl.hold is not None
