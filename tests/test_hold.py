import copy
from collections import Counter

import numpy as np
import pytest

from tilelens.capture.source import CallableSource
from tilelens.rules.lexicon import Lexicon
from tilelens.rules.profile import demo_profile
from tilelens.solver.movegen import MoveGenerator
from tilelens.state.controller import HELD, LiveController, Status
from tilelens.state.worker import InlineSolver
from tilelens.vision.grid import Grid
from tilelens.vision.recognizer import COMMITTED, CellRead, RackRead, Reading

PROFILE = demo_profile("demo_garden")
LEX = Lexicon.from_words(["CAT", "ACT", "TAC", "AT", "TA", "CATS", "SCAT", "CAST", "COT", "TO"])
W, H = PROFILE.width, PROFILE.height
GRID = Grid(0, 0, 10, 10, H, W)


def reading(rack, board=None, uncertain_rack=()):
    cells = [[CellRead() for _ in range(W)] for _ in range(H)]
    for (r, c), ch in (board or {}).items():
        cells[r][c] = CellRead(ch, False, COMMITTED, False, "", 0.99)
    tiles = [
        RackRead(ch, False, i in uncertain_rack, "unclear" if i in uncertain_rack else "",
                 (i * 12, 0, 10, 10), 0.99, ("A", "O"))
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


def test_a_new_clear_tile_ends_the_old_plays_although_another_is_unclear():
    rec, ctrl, tick = make("CATSO")
    tick(8)
    rec.current = reading("CATXO", uncertain_rack=(4,))
    tick()
    assert ctrl.snapshot.result is None
    tick(2)
    snap = ctrl.snapshot
    assert snap.status == Status.READY and snap.unsure and snap.rack == Counter("CATX")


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
