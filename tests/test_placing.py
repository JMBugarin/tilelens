import math
import sys
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
from conftest import make_profile
from fakehand import FakeHand

from tilelens.placing.hand import Hand, get_hand
from tilelens.placing.placer import Placer
from tilelens.placing.plan import CannotPlace, RackTile, View, plan, view_of
from tilelens.platforms.base import Region
from tilelens.rules.board import Board, Tile
from tilelens.rules.profile import BLANK, Placing, ProfileError
from tilelens.synth.game import FakeGame

SPOTS = {(r, c): (100.0 + 10 * c, 200.0 + 10 * r) for r in range(7) for c in range(7)}
CAT = Board.from_rows([".......", ".......", ".......", "..CAT..", ".......", ".......", "......."])


def rack_of(letters, x0=0.0, step=12.0):
    return tuple(RackTile(ch, (x0 + i * step, 400.0), 10.0) for i, ch in enumerate(letters))


def view(rack, laid=None, squares=SPOTS):
    tiles = {(3, 2): "C", (3, 3): "A", (3, 4): "T", **(laid or {})}
    return View(dict(squares), 10.0, {k: v for k, v in tiles.items() if k in squares}, rack)


def play(*tiles):
    return SimpleNamespace(tiles=tuple(Tile(*t) for t in tiles))


SEES = play((4, 3, "S"), (5, 3, "E"), (6, 3, "E", True))


# the plan


def test_each_tile_goes_from_its_own_rack_place_to_its_square():
    steps = plan(play((3, 5, "S"), (3, 6, "O")), CAT, Counter("XSOZ"), view(rack_of("XSOZ")))
    assert [(s.letter, s.start[0], s.end) for s in steps] == [
        ("O", 24.0, SPOTS[(3, 6)]),
        ("S", 12.0, SPOTS[(3, 5)]),
    ]


def test_double_letters_use_two_rack_tiles_and_blanks_come_last():
    word = play((4, 3, "E", True), (5, 3, "E"), (6, 3, "E"))
    steps = plan(word, CAT, Counter("EX?E"), view(rack_of("EX?E")))
    assert [(s.start[0], s.blank) for s in steps] == [(36.0, False), (0.0, False), (24.0, True)]
    assert len({s.end for s in steps}) == 3


def test_a_rack_that_closes_to_the_left_keeps_the_later_tiles_in_place():
    rack = list("ESXTE")
    steps = plan(
        play((4, 3, "E"), (5, 3, "T"), (6, 3, "S")), CAT, Counter(rack), view(rack_of(rack))
    )
    for step in steps:
        slot = round(step.start[0] / 12)
        assert rack.pop(slot) == step.letter


def test_tiles_that_lie_on_their_squares_are_not_moved_again():
    shown = view(rack_of("XE?"), {(4, 3): "S"})
    steps = plan(SEES, CAT, Counter("XSE?"), shown)
    assert [s.square for s in steps] == [(5, 3), (6, 3)]
    done = view(rack_of("X"), {(4, 3): "S", (5, 3): "E", (6, 3): "e"})
    assert plan(SEES, CAT, Counter("XSE?"), done) == []


def test_a_laid_tile_may_be_hard_to_read_if_its_letter_left_the_rack():
    shown = view(rack_of("XE?"), {(4, 3): ""})
    assert [s.square for s in plan(SEES, CAT, Counter("XSE?"), shown)] == [(5, 3), (6, 3)]
    # the S is still in the rack, or another tile is out of it
    for rack in ("XSE?", "SE?"):
        with pytest.raises(CannotPlace, match="D5 is hard to read"):
            plan(SEES, CAT, Counter("XSE?"), view(rack_of(rack), {(4, 3): ""}))


@pytest.mark.parametrize(
    "shown, why",
    [
        (view(rack_of("XE?")), "S is not in the rack"),
        (view(rack_of("XSE")), "A blank is not in the rack"),
        (view(rack_of("XSE?Q")), "rack has changed"),
        (view(rack_of("XSE?"), {(4, 3): "T"}), "D5 shows T, not S"),
        (view(rack_of("XSE?"), {(3, 5): "S"}), "F4 is not part of this play"),
        (view(rack_of("XSE?"), {(3, 4): "B"}), "board has changed"),
        (view(rack_of("XSE?"), {(3, 4): None}), "board has changed"),
        (
            view(rack_of("XSE?"), squares={k: v for k, v in SPOTS.items() if k != (6, 3)}),
            "D7 is not in view",
        ),
    ],
)
def test_a_view_that_does_not_show_the_position_is_refused(shown, why):
    with pytest.raises(CannotPlace, match=why):
        plan(SEES, CAT, Counter("XSE?"), shown)


def test_a_rack_tile_that_was_unclear_before_may_have_a_letter_now():
    shown = view(rack_of("XSE?Q"))
    assert len(plan(SEES, CAT, Counter("XSE?"), shown, unread=1)) == 3


def test_places_are_in_screen_points():
    game = FakeGame(seed=5)
    from tilelens.vision.grid import Grid
    from tilelens.vision.recognizer import UNSEEN, CellRead, RackRead, Reading

    cells = [[CellRead() for _ in range(2)] for _ in range(2)]
    cells[0][1] = CellRead("A", True, "tentative")
    cells[1][0] = CellRead(state=UNSEEN)
    cells[1][1] = CellRead("B", False, "tentative", True)
    rack = [
        RackRead("Q", False, rect=(10, 180, 20, 20)),
        RackRead(None, True, rect=(40, 180, 20, 20)),
    ]
    seen = view_of(
        Reading(cells, rack, Grid(20, 40, 60, 60, 2, 2), True, 0.0),
        (400, 200),
        Region(1000, 50, 200, 100),
    )
    assert seen.squares == {(0, 0): (1025, 85), (0, 1): (1055, 85), (1, 1): (1055, 115)}
    assert seen.tiles == {(0, 1): "a", (1, 1): ""}
    assert seen.rack == (RackTile("Q", (1010, 145), 10), RackTile(BLANK, (1025, 145), 10))
    assert game.profile.placing == Placing()


# the hand's work on the fake game


def truth(game, unclear=()):
    geo = game.geometry
    squares = {
        (r, c): (geo.origin[0] + (c + 0.5) * geo.pitch, geo.origin[1] + (r + 0.5) * geo.pitch)
        for r in range(geo.rows)
        for c in range(geo.cols)
    }
    tiles = {(t.row, t.col): t.letter.lower() if t.blank else t.letter for t in game.board.tiles()}
    for square, (letter, blank) in game.tentative.items():
        tiles[square] = "" if square in unclear else letter.lower() if blank else letter
    rack = tuple(
        RackTile(letter, (x + w / 2, y + h / 2), float(w))
        for letter, (x, y, w, h) in zip(game.rack, geo.rack_slots, strict=True)
        if letter is not None
    )
    return View(squares, geo.pitch, tiles, rack)


class Table:
    """A fake game, a fake hand and the placer, on a clock of their own."""

    def __init__(self, rack="CATSEE?", way=None, **game):
        self.game = FakeGame(seed=5, opening_turns=0)
        self.game.rack = list(rack)
        for key, value in game.items():
            setattr(self.game, key, value)
        self.hand = FakeHand(self.game)
        self.now = 0.0
        self.ended: list[str] = []
        self.placer = Placer(self.hand, way or Placing(), self.ended.append, lambda: self.now)
        self.see = lambda: truth(self.game)
        self.each_step = lambda: None

    def run(self, *tiles, limit=60.0):
        rack = Counter(t for t in self.game.rack if t is not None)
        rack += Counter(BLANK if b else ch for ch, b in self.game.tentative.values())
        self.placer.start(play(*tiles), self.game.board, rack)
        look_at = 0.0
        while self.placer.running and self.now < limit:
            if self.now >= look_at:
                self.placer.look(self.see())
                look_at = self.now + 0.1
            self.each_step()
            self.now += self.placer.step()
        assert not self.placer.running and not self.hand.down and not self.hand.watching
        assert self.hand.at == (5.0, 5.0)
        return self.ended[-1]


SEATS = [(6, 4, "S"), (6, 5, "E"), (6, 6, "A"), (6, 7, "T"), (6, 8, "E")]
SEAT_BLANK = [*SEATS, (6, 9, "D", True)]


@pytest.mark.parametrize("closes", [False, True])
@pytest.mark.parametrize("tiles", ["drag", "click"])
def test_the_tiles_land_on_the_board_and_nothing_else_is_pressed(closes, tiles):
    table = Table(closes_gaps=closes, way=Placing(tiles=tiles))
    assert table.run(*SEAT_BLANK) == ""
    want = {(r, c): (ch, bool(b)) for r, c, ch, *b in SEAT_BLANK}
    assert table.game.tentative == want
    assert [t for t in table.game.rack if t] == ["C"]
    presses = [e for e in table.hand.log if e[0] == "press"]
    assert len(presses) == 6 * (2 if tiles == "click" else 1)
    assert [e for e in table.hand.log if e[0] == "type"] == [("type", "D")]
    x, y, w, h = table.game.geometry.rack
    bx, by, bw, bh = table.game.geometry.board
    for _, (px, py) in presses:
        assert (x < px < x + w and y < py < y + h) or (bx < px < bx + bw and by < py < by + bh)


def test_the_letter_of_a_blank_is_clicked_in_the_list_of_the_game():
    game = FakeGame
    (fx, fy), (dx, dy) = game.LETTERS_FIRST, game.LETTERS_STEP
    picker = {
        ch: (fx + c * dx, fy + r * dy)
        for r, row in enumerate(game.LETTER_ROWS)
        for c, ch in enumerate(row)
    }
    table = Table(lists_letters=True, closes_gaps=True, way=Placing(blank="click", picker=picker))
    assert table.run(*SEAT_BLANK) == ""
    assert table.game.tentative[(6, 9)] == ("D", True)
    assert not [e for e in table.hand.log if e[0] == "type"]


@pytest.mark.parametrize("way", ["ask", "type"])
def test_a_blank_that_stays_without_a_letter_is_left_to_the_player(way):
    table = Table(way=Placing(blank=way), lists_letters=True)
    table.game.name_blank = lambda letter: None
    assert table.run(*SEAT_BLANK) == "Choose D for the blank in the game"
    assert len(table.game.tentative) == 6


def test_the_rest_of_a_play_is_placed_after_a_stop():
    table = Table()

    def escape():
        if len(table.game.tentative) == 2:
            table.hand.player = "You pressed Escape"

    table.each_step = escape
    assert table.run(*SEATS) == "You pressed Escape"
    assert len(table.game.tentative) == 2
    table.each_step = lambda: None
    assert table.run(*SEATS) == ""
    assert len(table.game.tentative) == 5


def test_a_mouse_that_the_player_moves_stops_the_hand_at_once():
    table = Table()
    log = table.hand.log

    def nudge():
        if log and log[-1][0] == "press":
            table.hand.at = (table.hand.at[0] + 30, table.hand.at[1])

    table.each_step = nudge
    assert table.run(*SEATS) == "You moved the mouse"
    assert [kind for kind, _ in log] == ["press", "release"]


def test_a_finger_that_leaves_the_mouse_does_not_stop_the_hand():
    table = Table()
    steps = []

    def shake():
        steps.append(1)
        if len(steps) % 40 == 0:
            table.hand.at = (table.hand.at[0] + 1, table.hand.at[1])

    table.each_step = shake
    table.placer.hand.press = lambda at: FakeHand.press(table.hand, table.hand.at)
    assert table.run(*SEATS) == ""


def test_a_pointer_that_lags_behind_the_events_is_not_the_player():
    table = Table()
    seen = [(5.0, 5.0), (5.0, 5.0)]

    def late():
        seen.append(table.hand.at)
        return seen[-2]

    table.hand.position = late
    placer = table.placer
    placer.start(play(*SEATS), table.game.board, Counter(table.game.rack))
    for _ in range(300):
        placer.look(truth(table.game))
        table.now += placer.step()
    assert "moved" not in "".join(table.ended)


def test_a_board_that_moves_stops_the_hand():
    table = Table()

    def moving():
        shown = truth(table.game)
        if table.hand.down:
            squares = {k: (x + 15, y) for k, (x, y) in shown.squares.items()}
            shown = replace(shown, squares=squares)
        return shown

    table.see = moving
    assert table.run(*SEATS) == "The board moved"
    assert table.hand.log[-1][0] == "release"


def test_nothing_is_pressed_where_the_game_is_not_the_window():
    x, y, w, h = FakeGame(seed=5, opening_turns=0).geometry.rack
    for covers, why in (
        (lambda at: None if at[1] < y else 1, "TileLens covers square"),
        (lambda at: 2 if at[1] < y else 1, "Another window covers square"),
        (lambda at: None, "TileLens covers the E in your rack"),
    ):
        table = Table()
        table.hand.covers = covers
        assert table.run(*SEATS).startswith(why)
        assert not table.hand.log
    table = Table()
    table.hand.front = False
    assert "not in front" in table.run(*SEATS) and not table.hand.log


def test_a_window_that_comes_up_during_a_drag_stops_it():
    table = Table()
    table.hand.covers = lambda at: 2 if table.hand.down else 1
    assert table.run(*SEATS) == "Another window covers square F7"
    assert table.hand.log[-1][0] == "release"


def test_a_tile_that_does_not_land_ends_the_work():
    table = Table()
    table.game.carry = lambda x, y: None  # the game takes no drag
    table.game.release = lambda x, y: None
    assert table.run(*SEATS) == "The E did not land on F7"
    assert len([e for e in table.hand.log if e[0] == "press"]) == 1
    assert table.now < 5


def test_a_board_out_of_view_ends_the_work():
    table = Table()
    table.see = lambda: None
    assert table.run(*SEATS) == "The board is not in view" and not table.hand.log


def test_a_laid_tile_that_is_hard_to_read_does_not_stop_the_others():
    table = Table()
    table.see = lambda: truth(table.game, unclear=table.game.tentative)
    assert table.run(*SEATS) == ""
    assert len(table.game.tentative) == 5


# what the profile says


def test_the_profile_says_how_the_game_takes_tiles():
    assert make_profile().placing == Placing("drag", "type")
    assert make_profile(placing__tiles="click", placing__blank="ask").placing == Placing(
        "click", "ask"
    )
    rows = ["ABCDEFGHIJKLM", "NOPQRSTUVWXYZ"]
    listed = make_profile(
        placing={"blank": "click", "picker": {"rows": rows, "first": [-6, -5], "step": [1, 1.5]}}
    ).placing
    assert listed.picker["A"] == (-6, -5) and listed.picker["O"] == (-5, -3.5)


def test_how_a_game_takes_tiles_does_not_change_its_calibration():
    assert make_profile(placing__tiles="click").fingerprint() == make_profile().fingerprint()


@pytest.mark.parametrize(
    "placing, why",
    [
        ({"tiles": "throw"}, "placing.tiles"),
        ({"blank": "guess"}, "placing.blank"),
        ({"blank": "click"}, "placing.picker: required"),
        (
            {"blank": "click", "picker": {"rows": ["ABC"], "first": [0, -5], "step": [1, 1]}},
            "no place for D",
        ),
        (
            {
                "blank": "click",
                "picker": {
                    "rows": ["ABCDEFGHIJKLM", "NOPQRSTUVWXYZ"],
                    "first": [0, -3],
                    "step": [1, 2],
                },
            },
            "game's own buttons",
        ),
        ({"speed": 3}, "unknown key 'placing.speed'"),
    ],
)
def test_wrong_placing_keys_are_named(placing, why):
    with pytest.raises(ProfileError, match=why):
        make_profile(placing=placing)


# the systems


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_placing_is_not_available_on_other_systems(platform):
    hand = get_hand(platform)
    assert type(hand) is Hand and not hand.available and not hand.allowed()


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz events")
def test_the_mac_hand_marks_its_events_and_notices_the_players(monkeypatch):
    import AppKit
    import Quartz

    from tilelens.placing import macos

    sent = []
    monkeypatch.setattr(macos.Quartz, "CGEventPost", lambda tap, event: sent.append(event))
    hand = get_hand("darwin")
    hand.move((40, 50))
    hand.press((40, 50))
    hand.move((60, 70))
    hand.release((60, 70))
    hand.type("E")
    kinds = [Quartz.CGEventGetType(e) for e in sent]
    assert kinds == [
        Quartz.kCGEventMouseMoved,
        Quartz.kCGEventLeftMouseDown,
        Quartz.kCGEventLeftMouseDragged,
        Quartz.kCGEventLeftMouseUp,
        Quartz.kCGEventKeyDown,
        Quartz.kCGEventKeyUp,
    ]
    assert math.dist(Quartz.CGEventGetLocation(sent[2]), (60, 70)) == 0
    key = AppKit.NSEvent.eventWithCGEvent_(sent[4])
    assert key.characters() == "e" and key.keyCode() == 14
    for event in sent[1:]:
        hand._saw(AppKit.NSEvent.eventWithCGEvent_(event))
    assert hand._touched == ""
    press = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventRightMouseDown, (1, 1), 1)
    hand._saw(AppKit.NSEvent.eventWithCGEvent_(press))
    assert hand.touched() == "You pressed a mouse button"
    hand._touched = ""
    for code, text in ((14, ""), (53, "You pressed Escape")):
        hand._saw(
            AppKit.NSEvent.eventWithCGEvent_(Quartz.CGEventCreateKeyboardEvent(None, code, True))
        )
        assert hand._touched == text
