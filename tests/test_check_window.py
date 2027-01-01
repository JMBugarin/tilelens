"""The check window stays open for a while. What the player enters there counts only for the
position that it shows."""

from collections import Counter

import numpy as np
import pytest
from livegame import Game, Tile
from test_hold import make, played, reading

from tilelens.capture.source import CallableSource
from tilelens.state.controller import NO_TILE, WAITING, LiveController, Status
from tilelens.vision.recognizer import SCALE_CHANGED, CellFix

BOARD = {(6, 5): "C", (6, 6): "A", (6, 7): "T"}
MOVED = {**BOARD, (5, 7): "A"}
EXTRA = "more 'A' tiles than the set contains"


def odd(rack="CATSO", board=BOARD, warning=EXTRA, uncertain_rack=()):
    """A reading that the loop cannot work around, so it asks for the check window."""
    out = reading(rack, board, uncertain_rack)
    out.warnings = [warning]
    return out


def still(rec, ctrl, tick):
    """Show pictures that do not move. Each one stays for some looks."""
    picture = [0]
    ctrl.source = CallableSource(lambda: np.full((100, 100, 3), picture[0], np.uint8))

    def show(what, looks=12):
        picture[0] = (picture[0] + 20) % 240
        rec.current = what
        tick(looks)
        return ctrl.snapshot

    return show


def test_a_resized_board_is_checked_and_is_fine_again_at_its_old_size():
    show = still(*make())
    assert show(reading("CATSO", BOARD)).status == Status.READY
    small = show(odd(warning=SCALE_CHANGED))
    assert (small.status, small.detail) == (Status.CHECK, "Board size changed; recalibrate")
    assert small.result is None
    back = show(reading("CATSO", BOARD))
    assert back.status == Status.READY and back.rack == Counter("CATSO")


@pytest.mark.parametrize("looks", [2, 4])
def test_a_warning_that_comes_and_goes_changes_nothing(looks):
    show = still(*make())
    plays = show(reading("CATSO", BOARD)).result
    for _ in range(6):
        assert show(odd(), looks).result is plays
        assert show(reading("CATSO", BOARD), 1).result is plays


def test_a_warning_that_flickers_does_not_stop_the_reading():
    """A warning can come from the guess at an unclear tile, which changes from look to look."""
    show = still(*make())
    seen = [show(odd() if n % 2 else reading("CATSO", BOARD), 1).status for n in range(20)]
    assert not {Status.READING, Status.SOLVING} & set(seen[8:])


@pytest.mark.parametrize("looks", [1, 2, 3, 12])
@pytest.mark.parametrize(
    "now",
    [
        reading("CATSO", MOVED),
        odd(board=MOVED),
        odd("CATSS"),
        reading("CATSO", MOVED, uncertain_rack=(4,)),
    ],
    ids=["a move", "a move to check", "another rack", "an unclear tile"],
)
def test_the_check_window_counts_only_for_its_position(now, looks):
    rec, ctrl, tick = make()
    show = still(rec, ctrl, tick)
    asked = show(odd()).reading
    show(now, looks)
    assert not ctrl.apply_corrections({}, rack="CATSO", asked=asked)
    tick(12)
    fresh_rec, fresh, fresh_tick = make()
    want = still(fresh_rec, fresh, fresh_tick)(now)
    got = ctrl.snapshot
    for name in ("status", "detail", "board", "rack", "unsure", "notice"):
        assert getattr(got, name) == getattr(want, name), name
    assert [m.tiles for m in (got.result.moves if got.result else ())] == [
        m.tiles for m in (want.result.moves if want.result else ())
    ]


def test_an_old_position_is_not_confirmed_without_its_reading_either():
    rec, ctrl, tick = make()
    show = still(rec, ctrl, tick)
    show(odd())
    show(reading("CATSO", MOVED), 1)
    assert not ctrl.apply_corrections({}, rack="CATSO")
    tick(12)
    assert ctrl.snapshot.status == Status.READY
    assert {(t.row, t.col): t.letter for t in ctrl.snapshot.board.tiles()} == MOVED


def test_the_check_window_counts_after_a_flicker():
    rec, ctrl, tick = make()
    show = still(rec, ctrl, tick)
    asked = show(odd()).reading
    show(odd("CATS"), 1)
    show(odd())
    assert ctrl.snapshot.reading is not asked
    assert ctrl.apply_corrections({}, rack="CATSO", asked=asked)
    tick(12)
    assert ctrl.snapshot.status == Status.READY and ctrl.snapshot.rack == Counter("CATSO")


def test_the_check_window_opens_with_the_last_reading():
    """An unclear square can hold another tile, and nothing else of the view changes."""
    rec, ctrl, tick = make()
    show = still(rec, ctrl, tick)

    def unclear(letter):
        out = odd()
        out.cells[6][8] = played(letter, uncertain=True)
        return out

    asked = show(unclear("X")).reading
    show(unclear("O"))
    assert ctrl.snapshot.reading.cells[6][8].letter == "O"
    assert not ctrl.apply_corrections({(6, 8): ("X", False)}, rack="CATSO", asked=asked)
    now = ctrl.snapshot.reading
    assert ctrl.apply_corrections({(6, 8): ("O", False)}, rack="CATSO", asked=now)
    assert ctrl.snapshot.board.letter(6, 8) == "O"


def test_the_reader_learns_the_rack_that_the_player_typed():
    rec, ctrl, tick = make()
    learned = []
    rec.learn_from_corrections = lambda frame, reading, board, rack=None: learned.append(rack)
    show = still(rec, ctrl, tick)
    asked = show(odd("CATSO", uncertain_rack=(4,))).reading
    assert isinstance(ctrl, LiveController)
    assert ctrl.apply_corrections({}, rack="COTS?", asked=asked)
    assert learned == [{1: "O", 4: "?"}]
    assert ctrl.snapshot.rack == Counter("COTS?")


def test_a_place_of_the_rack_without_a_tile():
    """The bag of the game was read as a tile of the rack: the player types a dash for it."""
    rec, ctrl, tick = make()
    learned = []
    rec.learn_from_corrections = lambda frame, reading, board, rack=None: learned.append(rack)
    show = still(rec, ctrl, tick)
    asked = show(odd("CATSO", uncertain_rack=(2,))).reading
    assert ctrl.apply_corrections({}, rack="CA-SO", asked=asked)
    assert learned == [{2: NO_TILE}]
    now = show(reading("CASO", BOARD))
    assert (now.status, now.rack) == (Status.READY, Counter("CASO"))
    # the next real tile is a new one, and the player did not take one off the rack
    assert show(reading("CASOX", BOARD)).rack == Counter("CASOX")


@pytest.mark.parametrize("state", ["unknown", "tentative"])
def test_a_tile_that_the_player_has_not_submitted_is_not_left_out(state):
    """If the reader does not know the color of the tile, the player has to say it."""
    rec, ctrl, tick = make()
    show = still(rec, ctrl, tick)
    now = odd("CATS")
    now.cells[6][8] = played("O", uncertain=True)
    now.cells[6][8].state = state
    snap, fix = show(now), {(6, 8): CellFix("O", played=False)}
    assert (snap.status == Status.CHECK) == (state == "unknown")
    if snap.status == Status.CHECK:
        assert ctrl.apply_corrections(fix, rack="CATS", asked=snap.reading)
        tick(12)
    assert (ctrl.snapshot.status, ctrl.snapshot.detail) == (Status.READING, WAITING)
    assert show(reading("CATSX", {**BOARD, (6, 8): "O"})).rack == Counter("CATSX")


@pytest.mark.parametrize("clear", [1, 12])
def test_checked_plays_stay_each_time_that_a_tile_is_unclear_for_a_moment(clear):
    rec, ctrl, tick = make()
    show, view = still(rec, ctrl, tick), reading("CATSO", BOARD)
    asked = show(odd(uncertain_rack=(4,))).reading
    rec.learn_from_corrections = lambda *a: setattr(rec, "current", view)
    assert ctrl.apply_corrections({}, rack="CATSO", asked=asked)
    tick()
    plays = ctrl.snapshot.result
    for _ in range(4):
        assert show(reading("CATSO", BOARD, uncertain_rack=(4,)), 4).result is plays
        assert show(view, clear).result is plays


def test_an_answer_counts_for_a_picture_that_was_read_before_it():
    game = Game(0, follows=False, equal_frames=1.0, checks=True)
    game.rack = [Tile(n, ch) for n, ch in enumerate("TSCS")] + [Tile(9, "S", doubt="letter")]
    for game.resized, looks in ((True, 12), (False, 1)):
        game.show(looks)
    ctrl = game.ctrl
    assert ctrl.apply_corrections({}, rack="TSCSS", asked=ctrl.snapshot.reading)
    game.show(12)
    assert ctrl.snapshot.rack == Counter("TSCSS") and not ctrl.snapshot.unsure


@pytest.mark.parametrize("short", [False, True])
def test_a_shuffle_replaces_the_check_window_before_teaching(short):
    rec, ctrl, tick = make()
    learned = []
    rec.learn_from_corrections = lambda frame, reading, board, rack=None: learned.append(rack)
    show = still(rec, ctrl, tick)
    asked = show(odd()).reading
    if short:
        show(odd("CATS"), 1)
    now = show(odd("OSTAC")).reading
    assert not ctrl.apply_corrections({}, rack="CATSO", asked=asked)
    assert learned == []
    assert "".join(t.letter for t in now.rack) == "OSTAC"
    assert ctrl.apply_corrections({}, rack="OSTAC", asked=now)
    assert learned == [{}]
