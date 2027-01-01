import itertools
import math
import sys
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
from conftest import make_profile
from fakehand import FakeHand

from tilelens.placing.hand import Hand, get_hand
from tilelens.placing.placer import NOT_SEEN, SELECTED, STILL_SELECTED, UNREAD, Placer
from tilelens.placing.plan import (
    MORE_LIE,
    CannotPlace,
    RackTile,
    View,
    blank_on,
    plan,
    view_of,
)
from tilelens.platforms.base import Region
from tilelens.rules.board import Board, Tile
from tilelens.rules.profile import BLANK, Placing, ProfileError
from tilelens.state.names import square_name
from tilelens.synth.game import FakeGame
from tilelens.synth.lively import LivelyGame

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


LINE = play((4, 3, "L"), (5, 3, "I"), (6, 3, "E"))


def test_a_laid_tile_may_show_another_letter_if_exactly_its_tile_left_the_rack():
    def left(rack, laid, **kw):
        return [s.letter for s in plan(LINE, CAT, Counter("XLIE"), view(rack_of(rack), laid), **kw)]

    assert sorted(left("XIE", {(4, 3): "I"})) == ["E", "I"]
    assert left("XE", {(4, 3): "I", (5, 3): "I"}, mine={(4, 3)}) == ["E"]
    assert left("X", {(4, 3): "I", (5, 3): "I", (6, 3): "F"}, mine={(4, 3), (6, 3)}) == []


@pytest.mark.parametrize(
    "rack, laid, more",
    [
        ("XLIE", {(4, 3): "I"}, {}),  # the L is still in the rack
        ("XLE", {(4, 3): "I"}, {}),  # the I lies on the square of the L
        ("XE", {(4, 3): "I", (5, 3): "L"}, {}),  # they lie the wrong way round
        (["X", "I", ""], {(4, 3): "I"}, {}),  # a tile in the rack is hard to read
        ("XIE", {(4, 3): "I"}, {"unread": 1}),
        ("XIE", {(4, 3): "I"}, {"covered": 1}),
    ],
)
def test_another_tile_on_a_square_of_the_play_is_not_a_misread_one(rack, laid, more):
    with pytest.raises(CannotPlace, match=r"shows (I, not L|L, not I)"):
        plan(LINE, CAT, Counter("XLIE"), view(rack_of(rack), laid), **more)


def test_a_blank_that_shows_another_letter_is_not_accepted():
    laid = {(4, 3): "S", (5, 3): "E", (6, 3): "f"}
    with pytest.raises(CannotPlace, match="D7 shows F, not E"):
        plan(SEES, CAT, Counter("XSE?"), view(rack_of("X"), laid))


def test_a_letter_that_is_no_part_of_the_right_one_is_another_tile():
    with pytest.raises(CannotPlace, match="D5 shows Q, not L"):
        plan(LINE, CAT, Counter("XLIE"), view(rack_of("XIE"), {(4, 3): "Q"}))


@pytest.mark.parametrize("knows_blanks", [True, False])
@pytest.mark.parametrize("way", ["drag", "click"])
def test_a_blank_that_took_a_part_of_the_right_letter_is_not_the_right_tile(way, knows_blanks):
    """The player laid AIL: a blank named I where the L belongs, and the L where the blank does."""
    table = Table(rack=["A", None, None, *"XYZU"], **WAYS[way])
    table.game.tentative = {(6, 6): ("I", True), (6, 7): ("L", False)}

    def see():
        seen = truth(table.game)
        tiles = {sq: ch if knows_blanks else ch.upper() for sq, ch in seen.tiles.items()}
        return replace(seen, tiles=tiles)

    table.see = see
    why = table.run((6, 5, "A"), (6, 6, "L"), (6, 7, "L", True))
    assert why == "Square G7 shows I, not L" and not table.hand.log


@pytest.mark.parametrize("first", ["", BLANK, "L"])
@pytest.mark.parametrize("way", ["drag", "click"])
def test_a_first_look_does_not_hide_that_a_blank_took_the_letter(way, first):
    table = Table(rack=["A", None, None, *"XYZU"], **WAYS[way])
    table.game.tentative = {(6, 6): ("I", True), (6, 7): ("L", False)}
    looks = iter([first] * 3)

    def see():
        seen = truth(table.game)
        return replace(seen, tiles=seen.tiles | {(6, 6): next(looks, "I")})

    table.see = see
    why = table.run((6, 5, "A"), (6, 6, "L"), (6, 7, "L", True))
    assert why == "Square G7 shows I, not L" and table.game.rack[0] == "A"
    assert not [event for event in table.hand.log if event[0] == "release"]


@pytest.mark.parametrize("other", "IEFT")
@pytest.mark.parametrize("way", ["drag", "click"])
def test_two_swapped_tiles_that_look_the_same_are_not_the_play(way, other):
    """The player laid the L and another tile the wrong way round, and both look like an I."""
    table = Table(rack=["A", None, None, *"XYZU"], **WAYS[way])
    table.game.tentative = {(6, 6): (other, False), (6, 7): ("L", False)}

    def see():
        seen = truth(table.game)
        return replace(seen, tiles=seen.tiles | {(6, 6): "I", (6, 7): "I"})

    table.see = see
    why = table.run((6, 5, "A"), (6, 6, "L"), (6, 7, other))
    assert why == "Square G7 shows I, not L" and not table.hand.log


@pytest.mark.parametrize("way", ["drag", "click"])
def test_a_second_click_goes_on_beside_a_misread_tile(way):
    table = Table(rack=["A", None, "S", *"XYZU"], **WAYS[way])
    table.game.tentative = {(6, 6): ("L", False)}

    def see():
        seen = truth(table.game)
        return replace(seen, tiles=seen.tiles | {(6, 6): "I"})

    table.see = see
    tiles = [(6, 5, "A"), (6, 6, "L"), (6, 7, "S")]
    assert table.run(*tiles) == "" and table.game.tentative == wanted(tiles)


@pytest.mark.parametrize("knows_blanks", [True, False])
@pytest.mark.parametrize("way", ["drag", "click"])
def test_a_misread_tile_does_not_keep_a_later_blank_from_its_letter(way, knows_blanks):
    table = Table(**WAYS[way])

    def see():
        seen = truth(table.game)
        tiles = {sq: ch if knows_blanks else ch.upper() for sq, ch in seen.tiles.items()}
        tiles |= {sq: "F" for sq, ch in tiles.items() if sq in table.game.tentative and ch == "E"}
        return replace(seen, tiles=tiles)

    table.see = see
    assert table.run(*SEAT_BLANK) == ""
    assert table.game.tentative == wanted(SEAT_BLANK)


@pytest.mark.parametrize("looks", [1, 3, 10])
@pytest.mark.parametrize("way", ["drag", "click"])
def test_a_tile_that_is_unclear_first_and_then_misread_does_not_stop_the_hand(way, looks):
    """The player laid the first E already."""
    table, left = Table(rack=[*"CATS?E", None], **WAYS[way]), iter([""] * looks)
    table.game.tentative = {(6, 5): ("E", False)}

    def see():
        seen = truth(table.game)
        tiles = {sq: ch.upper() for sq, ch in seen.tiles.items()}
        return replace(seen, tiles=tiles | {(6, 5): next(left, "F")})

    table.see = see
    assert table.run(*SEAT_BLANK) == ""
    assert table.game.tentative == wanted(SEAT_BLANK)


@pytest.mark.parametrize("closes", [False, True])
@pytest.mark.parametrize("tiles", ["drag", "click"])
def test_a_tile_that_reads_as_another_letter_once_it_lies_does_not_stop_the_hand(tiles, closes):
    table = Table(closes_gaps=closes, way=Placing(tiles=tiles))

    def see():
        seen = truth(table.game)
        shown = {sq: "F" if sq in table.game.tentative and ch == "E" else ch
                 for sq, ch in seen.tiles.items()}  # fmt: skip
        return replace(seen, tiles=shown)

    table.see = see
    assert table.run(*SEATS) == ""
    assert table.game.tentative == wanted(SEATS)


@pytest.mark.parametrize(
    "shown, why",
    [
        (view(rack_of(["X", "", "E", "?"])), "S is not in the rack"),
        (view(rack_of(["X", "S", "E", ""])), "A blank is not in the rack"),
        (view(rack_of("XE?")), "A tile of your rack lies on another square"),
        (view(rack_of("X?"), {(4, 3): ""}), "A tile of your rack lies on another square"),
        (view(rack_of("X"), {(2, 6): ""}), "3 tiles of your rack lie on other squares"),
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


@pytest.mark.parametrize(
    "rack, unread, shown, laid",
    [
        ("S", 0, [""], "S"),
        ("XSE?", 0, ["X", "", "E", "?"], "S"),
        ("XSE?", 0, ["", "", "", ""], "S"),
        ("XSE?", 0, ["X", "", "?"], "SE"),
        ("XSE?", 0, ["", "", ""], "SEe"),
        ("XSE?", 0, ["X", "E", ""], "S-e"),
        ("XSE", 1, ["X", "", "E", "?"], "S"),
        ("XE?", 1, ["X", "", "?"], "SE"),
        ("SE?", 2, ["", "", "", ""], "SEe"),
    ],
)
def test_a_letter_on_a_square_is_not_laid_if_no_tile_left_the_rack_for_it(
    rack, unread, shown, laid
):
    """More letters of the play show on their squares than tiles are out of the rack. Rack tiles
    that are hard to read hide which letters are left."""
    squares = [(4, 3), (5, 3), (6, 3)]
    tiles = {square: ch for square, ch in zip(squares, laid, strict=False) if ch != "-"}
    with pytest.raises(CannotPlace, match=MORE_LIE):
        plan(SEES, CAT, Counter(rack), view(rack_of(shown), tiles), unread)
    # with one rack tile less for each letter too many, the count is in order
    out = len(rack) + unread - len(shown)
    fewer = shown[: len(shown) - (len(tiles) - out)]
    try:
        left = plan(SEES, CAT, Counter(rack), view(rack_of(fewer), tiles), unread)
    except CannotPlace as exc:
        assert "not in the rack, or it is hard to read" in str(exc)
    else:
        assert len(left) == 3 - len(tiles)


@pytest.mark.parametrize("letter", "ESA")
@pytest.mark.parametrize("left", ["", "X", "XQ"])
@pytest.mark.parametrize("squares", [((4, 3), (5, 3)), ((6, 3), (4, 3)), ((3, 5), (3, 6))])
def test_a_blank_on_the_square_of_another_tile_of_the_play_is_refused(squares, left, letter):
    """A look that tells a blank with a letter from another tile shows them the wrong way round,
    or the blank alone on the square of the other tile. `left` stays in the rack."""
    tile, blank = squares
    word = play((*tile, letter), (*blank, letter, True))
    rack, small = Counter(left + letter + BLANK), letter.lower()
    why = blank_on(tile, letter)
    with pytest.raises(CannotPlace, match=why):
        plan(word, CAT, rack, view(rack_of(left), {tile: small, blank: letter}))
    with pytest.raises(CannotPlace, match=why):
        plan(word, CAT, rack, view(rack_of(left + letter), {tile: small}))
    with pytest.raises(CannotPlace, match=why):
        plan(play((*tile, letter)), CAT, rack, view(rack_of(left + letter), {tile: small}))
    # the right way round, and a look that cannot tell them apart
    assert plan(word, CAT, rack, view(rack_of(left), {tile: letter, blank: small})) == []
    assert plan(word, CAT, rack, view(rack_of(left), {tile: letter, blank: letter})) == []
    one = plan(word, CAT, rack, view(rack_of(left + letter), {blank: small}))
    assert [(step.square, step.blank) for step in one] == [(tile, False)]


def test_a_rack_tile_that_was_unclear_before_may_have_a_letter_now():
    shown = view(rack_of("XSE?Q"))
    assert len(plan(SEES, CAT, Counter("XSE?"), shown, unread=1)) == 3


@pytest.mark.parametrize("before", [0, 1])
@pytest.mark.parametrize("now", [0, 1])
@pytest.mark.parametrize("laid", ["", "S", "SE", "SEe"])
def test_a_rack_tile_that_something_covers_or_uncovers_is_not_gone(before, now, laid):
    """Q is not in the play. A cover hid it when the play was found, or hides it now."""
    tiles = dict(zip([(4, 3), (5, 3), (6, 3)], laid, strict=False))
    rack = Counter("XSE?" + "Q" * (not before))
    left = "X" + "SE?"[len(laid) :] + "Q" * (not now)

    def steps(rack, left):
        look = replace(view(rack_of(left), tiles), covered=now)
        return plan(SEES, CAT, rack, look, covered=before)

    assert len(steps(rack, left)) == 3 - len(laid)
    with pytest.raises(CannotPlace, match=r"other squares|another square"):
        steps(rack + Counter("ZV"), left)
    if laid:  # these letters are still in the rack
        with pytest.raises(CannotPlace, match=rf"{MORE_LIE}|has changed"):
            steps(rack, "XSE?" + "Q" * (not now))


@pytest.mark.parametrize("before", [0, 1])
@pytest.mark.parametrize("hides", ["S", "E", "?", "SE", "SE?"])
@pytest.mark.parametrize("shows", ["", "letter", BLANK])
def test_a_covered_rack_tile_of_the_play_is_still_in_the_rack(before, hides, shows):
    """Something hides these rack tiles in part, and their squares show a tile. `before`: Q was
    hidden when the play was found, and it is still."""
    letters = {"S": ((4, 3), "S"), "E": ((5, 3), "E"), "?": ((6, 3), "e")}
    tiles = {letters[ch][0]: letters[ch][1] if shows == "letter" else shows for ch in hides}
    rack = "".join(ch for ch in "XSE?" if ch not in hides)
    look = replace(view(rack_of(rack), tiles), covered=len(hides) + before)
    with pytest.raises(CannotPlace, match=rf"{MORE_LIE}|hard to read"):
        plan(SEES, CAT, Counter("XSE?"), look, covered=before)
    # the same look without the covers: these tiles left the rack
    left = plan(SEES, CAT, Counter("XSE?"), replace(look, covered=before), covered=before)
    assert len(left) == 3 - len(hides)


def test_a_blank_without_a_letter_lies_on_its_square():
    shown = view(rack_of("X"), {(4, 3): "S", (5, 3): "E", (6, 3): BLANK})
    assert plan(SEES, CAT, Counter("XSE?"), shown) == []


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
    xs, ys = ([(at[i], at[i] + at[i + 2]) for at in geo.rack_slots] for i in (0, 1))
    (x0, x1), (y0, y1) = ((min(a for a, _ in ends), max(b for _, b in ends)) for ends in (xs, ys))
    for square, (x, y) in [*squares.items()]:
        if x0 < x < x1 and y0 < y < y1:  # the rack lies over it
            del squares[square]
    tiles = {(t.row, t.col): t.letter.lower() if t.blank else t.letter for t in game.board.tiles()}
    for square, (letter, blank) in game.tentative.items():
        shown = letter.lower() if blank else letter
        tiles[square] = "" if square in unclear else shown or BLANK
    rack = tuple(
        RackTile(letter, (x + w / 2, y + h / 2), float(w))
        for letter, (x, y, w, h) in zip(game.rack, geo.rack_slots, strict=True)
        if letter is not None
    )
    x, y, w, h = geo.rack_slots[game.taken] if game.picked else (0, 0, 0, 0)
    picked = (x + w / 2, y + h / 2) if w else None
    whole = ((x0 + x1) / 2, (y0 + y1) / 2), float(geo.rack_slots[0][2])
    letters = game.letter_places() if game.naming is not None and game.lists_letters else {}
    return View(squares, geo.pitch, tiles, rack, picked=picked, whole_rack=whole, letters=letters)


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

    def run(self, *tiles, limit=60.0, rests=(5.0, 5.0), covered=""):
        rack = Counter(t for t in self.game.rack if t is not None)
        rack += Counter(BLANK if b else ch for ch, b in self.game.tentative.values())
        rack -= Counter(covered)
        self.placer.start(play(*tiles), self.game.board, rack, covered=len(covered))
        look_at = 0.0
        while self.placer.running and self.now < limit:
            if self.now >= look_at:
                self.placer.look(self.see())
                look_at = self.now + 0.1
            self.each_step()
            self.now += self.placer.step()
        assert not self.placer.running and not self.hand.down and not self.hand.watching
        assert self.hand.at == rests
        return self.ended[-1]


SEATS = [(6, 4, "S"), (6, 5, "E"), (6, 6, "A"), (6, 7, "T"), (6, 8, "E")]
SEAT_BLANK = [*SEATS, (6, 9, "D", True)]


@pytest.mark.parametrize("tiles", ["drag", "click"])
@pytest.mark.parametrize("closes", [False, True])
@pytest.mark.parametrize("when", ["comes", "goes", "stays", "flickers"])
def test_a_cover_on_a_rack_tile_that_the_play_leaves_does_not_stop_the_hand(when, closes, tiles):
    table = Table(closes_gaps=closes, way=Placing(tiles=tiles))

    def see():
        seen, laid = truth(table.game), len(table.game.tentative)
        hides = {
            "comes": laid >= 2,
            "goes": laid < 2,
            "stays": True,
            "flickers": table.now % 1.4 < 0.7,
        }
        if not hides[when]:
            return seen
        return replace(seen, rack=tuple(t for t in seen.rack if t.letter != "C"), covered=1)

    table.see = see
    assert table.run(*SEAT_BLANK, covered="C" if when in ("goes", "stays") else "") == ""
    assert table.game.tentative == {(r, c): (ch, bool(b)) for r, c, ch, *b in SEAT_BLANK}


@pytest.mark.parametrize("tiles", [[(6, 6, "S")], [(6, 5, "E"), (6, 6, "S"), (6, 7, "E")]])
@pytest.mark.parametrize("nth", [0, 1, 2])
def test_a_cover_on_the_tile_that_the_game_holds_selected_does_not_stop_the_hand(nth, tiles):
    """It comes after the click on that rack tile, and it goes when the tile lies."""
    table = Table(way=Placing(tiles="click"))

    def see():
        seen, game = truth(table.game), table.game
        if not game.picked or len(game.tentative) != nth % len(tiles):
            return seen
        left = tuple(tile for tile in seen.rack if tile.at != seen.picked)
        return replace(seen, rack=left, covered=1)

    table.see = see
    assert table.run(*tiles) == ""
    assert table.game.tentative == wanted(tiles)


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


def _picker():
    (x, y), (right, down) = FakeGame.LETTERS_FIRST, FakeGame.LETTERS_STEP
    rows = enumerate(FakeGame.LETTER_ROWS)
    return {ch: (x + c * right, y + r * down) for r, row in rows for c, ch in enumerate(row)}


PICKER = _picker()


def test_the_letter_of_a_blank_is_clicked_in_the_list_of_the_game():
    table = Table(lists_letters=True, closes_gaps=True, way=Placing(blank="click", picker=PICKER))
    assert table.run(*SEAT_BLANK) == ""
    assert table.game.tentative[(6, 9)] == ("D", True)
    assert not [e for e in table.hand.log if e[0] == "type"]


@pytest.mark.parametrize("way", ["ask", "type"])
def test_a_blank_that_stays_without_a_letter_is_left_to_the_player(way):
    table = Table(way=Placing(blank=way), lists_letters=True)
    table.game.name_blank = lambda letter: None
    assert table.run(*SEAT_BLANK) == "Choose D for the blank in the game"
    assert len(table.game.tentative) == 6


@pytest.mark.parametrize("guess", [None, "D"])
@pytest.mark.parametrize("takes_key", [True, False])
def test_a_sign_on_the_blank_is_no_letter(takes_key, guess):
    table = Table()
    if not takes_key:
        table.game.name_blank = lambda letter: None

    def signed():
        shown = truth(table.game)
        if shown.tiles.get((6, 9)) == BLANK:
            shown.tiles[(6, 9)] = ""
            shown.guesses.update({(6, 9): guess} if guess else {})
        return shown

    table.see = signed
    assert table.run(*SEAT_BLANK) == ("" if takes_key else "Choose D for the blank in the game")


@pytest.mark.parametrize(
    "sign", ["", "D", "O", None], ids=["a sign", "guess D", "guess O", "plain"]
)
@pytest.mark.parametrize("tiles", ["drag", "click"])
@pytest.mark.parametrize(
    "word",
    [[(6, 5, "E"), (6, 6, "D", True)], [(3, 9, "D", True)], [(9, 2, "D", True), (9, 3, "S")]],
)
def test_a_second_click_leaves_a_blank_without_a_letter_to_the_player(word, tiles, sign):
    """You stop the hand after the blank lies and before its letter. The game can draw a sign on
    the blank, which makes it hard to read."""
    table = Table(way=Placing(tiles=tiles))
    blank = next((r, c) for r, c, _, *b in word if b)

    def signed():
        shown = truth(table.game)
        if shown.tiles.get(blank) == BLANK and sign is not None:
            shown.tiles[blank] = ""
            shown.guesses.update({blank: sign} if sign else {})
        return shown

    def escape():
        if table.game.naming:
            table.hand.player = "You pressed Escape"

    table.see, table.each_step = signed, escape
    assert table.run(*word) == "You pressed Escape"
    assert table.game.tentative[blank] == ("", True)
    table.each_step = lambda: None
    name = square_name(*blank)
    want = "Choose D for the blank in the game" if sign is None else UNREAD.format(name, "D")
    assert table.run(*word) == want
    # the player chooses the letter
    table.game.name_blank("D")
    assert table.run(*word) == "" and table.game.tentative == wanted(word)


@pytest.mark.parametrize("tile", ["", BLANK, "S", "Q"], ids=["unread", "blank", "same", "other"])
@pytest.mark.parametrize("blank", [False, True])
@pytest.mark.parametrize("way", ["drag", "click"])
def test_a_tile_that_shows_on_the_target_before_the_hand_is_there_stops_the_drop(way, blank, tile):
    """It comes at each moment from the pickup until the hand is two squares away, or in click
    mode until the click on the square."""
    word = [(6, 6, "S", blank)]
    events = steps_of(lambda: Table(way=Placing(tiles=way)), word)
    take, drop = events[0][0], [n for n, kind in events if kind in ("press", "release")][-1]
    drop -= way == "click"  # the press comes before the release
    for at_step in range(take + 1, drop + 1):
        far = []

        def comes(table, far=far):
            see, square = table.see, truth(table.game).squares[(6, 6)]
            far.append(math.dist(table.hand.at, square) > 2 * table.game.geometry.pitch)
            table.see = lambda: replace(see(), tiles=see().tiles | {(6, 6): tile})
            shown_now(table)

        table, why, then = run_with(lambda: Table(way=Placing(tiles=way)), word, at_step, comes)
        if way == "drag" and not far[0]:
            assert at_step > take + 3
            break
        assert why and not table.game.tentative, (at_step, why)
        over = [e for e in table.hand.log if e[1] == truth(table.game).squares[(6, 6)]]
        assert not over, (at_step, why, over)


@pytest.mark.parametrize("at", ["target", "elsewhere"])
def test_a_tile_that_never_stays_on_its_square_is_tried_twice(at):
    """The game takes the tile, and it puts it back in the rack a moment later."""
    table = Table()

    def back():
        game = table.game
        if (6, 4) in game.tentative and (at == "elsewhere" or table.now > laid[-1] + 0.5):
            free = [n for n, held in enumerate(game.rack) if held is None and n != game.taken]
            game.rack[free[0]] = game.tentative.pop((6, 4))[0]

    laid, put = [0.0], table.game._put_down
    table.game._put_down = lambda x, y: (laid.append(table.now), put(x, y))
    table.each_step = back
    why = table.run((6, 4, "S"), (5, 4, "E"), (4, 4, "A"))
    assert why == f"The S did not {'stay' if at == 'target' else 'land'} on E7"
    assert len([e for e in table.hand.log if e[0] == "press"]) <= 4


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


PLAYER = {
    "Escape": "You pressed Escape",
    "a mouse button": "You pressed a mouse button",
    "the mouse": "You moved the mouse",
}


def player_does(hand, what, by=(40.0, 0.0)):
    if what == "the mouse":
        hand.at = (hand.at[0] + by[0], hand.at[1] + by[1])
    else:
        hand.player = PLAYER[what]


@pytest.mark.parametrize("by", [(40.0, 0.0), (0.0, -9.0), (-200.0, 300.0)])
@pytest.mark.parametrize("what", PLAYER)
@pytest.mark.parametrize("tiles", ["drag", "click"])
def test_what_the_player_does_between_the_click_and_the_start_stops_the_hand(tiles, what, by):
    table = Table(way=Placing(tiles=tiles))
    moves = []
    table.hand.move = moves.append
    table.placer.watch()
    assert table.hand.watching
    player_does(table.hand, what, by)
    left_at = table.hand.at
    assert table.run(*SEATS, rests=left_at) == PLAYER[what]
    assert not table.hand.log and not moves and not table.game.tentative
    assert len(table.ended) == 1


def test_a_small_move_of_the_mouse_after_the_click_does_not_stop_the_hand():
    table = Table()
    table.placer.watch()
    table.hand.at = (8.0, 9.0)
    assert table.run(*SEATS) == "", "the pointer goes back to where the click was"


def test_what_the_player_did_before_the_click_does_not_count():
    table = Table()
    table.hand.player = "You pressed a mouse button"
    table.placer.watch()
    assert table.run(*SEATS) == ""


def test_a_click_that_the_hand_does_not_act_on_ends_the_watch():
    table = Table()
    table.placer.watch()
    table.placer.stop("")
    assert not table.hand.watching and not table.ended
    table.hand.player = "You pressed Escape"
    assert table.run(*SEATS) == "", "the next click starts a watch of its own"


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


def test_a_tile_that_does_not_land_is_tried_once_more():
    table = Table()
    table.game.carry = lambda x, y: None  # the game takes no drag
    table.game.release = lambda x, y: None
    assert table.run(*SEATS) == "The E did not land on F7"
    assert len([e for e in table.hand.log if e[0] == "press"]) == 2
    assert table.now < 5


def test_a_tile_that_goes_back_to_the_rack_once_is_placed():
    table = Table()
    put, drops = table.game._put_down, []

    def slip(x, y):
        drops.append((x, y))
        put(x, y) if len(drops) != 2 else put(3, 3)

    table.game._put_down = slip
    assert table.run(*SEATS) == ""
    assert len(table.game.tentative) == 5 and len(drops) == 6


@pytest.mark.parametrize("blank", ["type", "click"])
def test_a_blank_that_does_not_land_gets_no_letter(blank):
    table = Table(way=Placing(blank=blank, picker=PICKER), lists_letters=blank == "click")
    put = table.game._put_down

    def refuse(x, y):
        put(*((3, 3) if table.game.drag[2] == "" else (x, y)))

    table.game._put_down = refuse
    assert table.run(*SEAT_BLANK) == "The blank did not land on J7"
    assert not [e for e in table.hand.log if e[0] == "type"]
    x, y, w, h = table.game.geometry.rack
    presses = [at for kind, at in table.hand.log if kind == "press"]
    assert len(presses) == 7 and all(x < px < x + w and y < py < y + h for px, py in presses)


def test_a_tile_that_the_player_laid_beside_the_play_is_named_before_a_tile_moves():
    for unclear in ((), {(6, 10)}):
        table = Table()
        table.game.rack[0] = None
        table.game.tentative = {(6, 10): ("C", False)}
        table.see = lambda table=table, unclear=unclear: truth(table.game, unclear)
        why = table.run(*SEATS)
        assert "Take it back" in why and not table.hand.log


def test_a_tile_under_the_button_of_the_game_is_left_to_the_player():
    table = Table()

    def covered():
        shown = truth(table.game)
        if table.game.tentative:  # the button of the game grows over two squares of the play
            for square in ((6, 4), (6, 5)):
                shown.squares.pop(square)
                shown.tiles.pop(square, None)
        return shown

    table.see = covered
    assert table.run(*SEATS) == NOT_SEEN.format("F7", "E")
    assert table.game.tentative == {(6, 5): ("E", False)}


def test_effects_that_never_look_the_same_do_not_stop_the_hand():
    table = Table()

    def flying():
        shown = truth(table.game)
        if table.game.tentative:
            at = (int(table.now * 97) % 5, int(table.now * 41) % 13)
            shown.tiles[at] = ""  # a piece on an empty square
            for square in ((at[0], at[1] - 1), (at[0] + 1, at[1])):
                shown.squares.pop(square, None)
        return shown

    table.see = flying
    assert table.run(*SEATS) == ""


def test_one_wrong_look_is_not_a_board_that_moved_or_changed():
    table = Table()
    table.game.board = table.game.board.with_tiles([Tile(5, 4, "O")])
    looks = []

    def flicker():
        shown = truth(table.game)
        looks.append(1)
        if len(looks) % 7 == 0:
            shown.squares.update({k: (x + 15, y) for k, (x, y) in shown.squares.items()})
        if len(looks) % 7 == 3:
            shown.tiles[(5, 4)] = "Q"
        return shown

    table.see = flicker
    assert table.run(*SEATS) == ""


def rack_with(tiles):
    """A dot is an empty place."""
    return [None if tile == "." else tile for tile in tiles]


def drags(table):
    game = table.game
    ox, oy = game.geometry.origin

    def over_a_free_square():
        x, y = table.hand.at
        square = (int((y - oy) // game.geometry.pitch), int((x - ox) // game.geometry.pitch))
        return table.hand.down and game.board.in_bounds(*square)

    return over_a_free_square


@pytest.mark.parametrize("way", ["escape", "stop", "closing"])
def test_a_tile_in_the_air_goes_back_to_the_rack(way):
    table = Table()
    over, stopped = drags(table), []

    def end():
        if over() and not stopped:
            stopped.append(table.now)
            if way == "escape":
                table.hand.player = "You pressed Escape"
            else:
                table.placer.stop("Stopped", now=way == "closing")
                assert table.placer.running == (way == "stop")

    table.each_step = end
    assert table.run(*SEATS) == ("You pressed Escape" if way == "escape" else "Stopped")
    assert table.game.rack == list("CATSEE?") and not table.game.tentative
    assert table.hand.log[1][1] == table.hand.log[0][1]  # released where it was taken
    waited = table.now - stopped[0]
    assert waited < 0.05 if way == "closing" else 0.4 < waited < 1.2


@pytest.mark.parametrize("now", [False, True])
@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("rack", ["CATSEE?", "S", "SE"])
@pytest.mark.parametrize("moves", ["window", "board", "size"])
def test_a_tile_in_the_air_goes_back_to_a_rack_that_moved(moves, rack, known, now):
    table = Table(rack=[*rack, *[None] * (7 - len(rack))])
    over, game, put = drags(table), table.game, table.game._put_down
    was, let_go = game.geometry, []
    table.hand.frame = (0, 0, *was.size) if known else None

    def drop(x, y):
        slots = game.geometry.rack_slots
        let_go.append(any(a <= x < a + w and b <= y < b + h for a, b, w, h in slots))
        put(*((3, 3) if let_go[-1] else (x, y)))  # the rack lies over the board

    game._put_down = drop

    def move():
        if over() and game.geometry is was:
            f = 0.8 if moves == "size" else 1.0
            now_at = was.scaled(f)
            down = was.rack[1] - was.board[1] - 60  # the board lies where the rack was
            for slot in range(7) if moves != "board" else ():
                x, y, w, h = now_at.rack_slots[slot]
                now_at.rack_slots[slot] = (x + 30, y + down, w, h)
            now_at.origin = (now_at.origin[0] + 30, now_at.origin[1] + down)
            game.geometry = now_at
            if known and moves != "board":
                table.hand.frame = (30, down, *now_at.size)
            if now:
                table.placer.look(table.see())
                table.placer.stop("Stopped", now=True)

    table.each_step = move
    why = table.run(*SEATS[: len(rack)])
    assert why == ("Stopped" if now else "The board moved")
    assert "".join(filter(None, game.rack)) == rack and not game.tentative
    # without the window, nothing tells that the rack of the last tile stayed: beside the board then
    assert let_go == [moves != "board" or len(rack) > 1 or known], "in the rack, or beside it"


@pytest.mark.parametrize("now", [False, True])
def test_the_last_tile_goes_back_to_a_rack_that_lies_over_the_board(now):
    """The window moves up by 90, and squares of the board lie where the tile must go."""
    table = Table(rack=["S", *[None] * 6])
    game, hand, put, let_go = table.game, table.hand, table.game._put_down, []
    was = game.geometry
    up = 6 * was.pitch
    was.rack_slots[:] = [(x, round(y - up), w, h) for x, y, w, h in was.rack_slots]
    hand.frame = (0, 100, *was.size)
    game._put_down = lambda x, y: (let_go.append((x, y)), put(3, 3))

    def move():
        if hand.down and math.dist(hand.at, hand.log[-1][1]) > 60 and game.geometry is was:
            now_at = was.scaled(1.0)
            now_at.origin = (was.origin[0], was.origin[1] - 90)
            now_at.rack_slots[:] = [(x, y - 90, w, h) for x, y, w, h in was.rack_slots]
            game.geometry, hand.frame = now_at, (0, 10, *was.size)
            if now:
                table.placer.look(table.see())
                table.placer.stop("Stopped", now=True)

    table.each_step = move
    assert table.run((2, 4, "S")) == ("Stopped" if now else "The board moved")
    x, y, w, h = game.geometry.rack_slots[0]
    assert let_go == [(x + w / 2, y + h / 2)]


def test_the_button_comes_up_when_the_window_cannot_be_asked():
    table = Table()
    over, frame_of = drags(table), table.hand.frame_of

    def ask(window):
        if over():
            raise KeyError("no bounds")
        return frame_of(window)

    table.hand.frame_of = ask
    table.each_step = lambda: over() and table.placer.stop("Stopped")
    with pytest.raises(KeyError):
        table.run(*SEATS)
    assert table.ended == ["Stopped"] and not table.placer.running
    assert not table.hand.down and not table.hand.watching


@pytest.mark.parametrize("escape", [False, True], ids=["", "also on the way back"])
@pytest.mark.parametrize("lasts", [1, 3, None], ids=["once", "three times", "for good"])
@pytest.mark.parametrize("tiles", ["drag", "click"])
@pytest.mark.parametrize("fails", ["move", "release"])
def test_a_hand_that_fails_ends_with_the_button_up_and_the_watch_off(fails, tiles, lasts, escape):
    """The system refuses one kind of event from some call on: tried for each call of a play."""

    def table_that_fails(first=None):
        table = Table(way=Placing(tiles=tiles))
        over, act, calls = drags(table), getattr(table.hand, fails), []

        def refused(at):
            calls.append(at)
            if first is not None and first < len(calls) <= first + (lasts or len(calls)):
                raise RuntimeError("the system takes no event")
            act(at)

        def press_escape():
            if escape and over():
                table.hand.player = "You pressed Escape"

        setattr(table.hand, fails, refused)
        table.each_step = press_escape
        return table, calls

    table, calls = table_that_fails()
    table.run(*SEATS[:2])
    assert len(calls) > (20 if fails == "move" else 0)
    for first in range(len(calls)):
        table, _ = table_that_fails(first)
        with pytest.raises(RuntimeError):
            table.run(*SEATS[:2])
        assert len(table.ended) == 1 and not table.placer.running and not table.hand.watching
        why, selected = table.ended[0].split(". The ")[0], "still selected" in table.ended[0]
        if why not in ("Placing failed", "You pressed Escape"):
            # only the way home of the pointer failed
            assert table.ended[0] == "" and len(table.game.tentative) == 2
        if fails == "move" and tiles == "click":
            assert selected == table.game.picked, first
        if table.hand.down:
            assert fails == "release" and lasts != 1
            assert table.hand.at == table.placer.pending_release != (5, 5)
            if lasts is None:
                table.placer.stop("")
                assert table.hand.down and table.placer.pending_release is not None
                table.hand.release = FakeHand.release.__get__(table.hand)
            for _ in range(3):
                table.placer.retry_release()
        assert not table.hand.down and table.placer.pending_release is None, first


@pytest.mark.parametrize("hides", ["nothing", "the tile", "the tile far behind", "a bubble"])
@pytest.mark.parametrize("now", [False, True])
def test_the_last_tile_goes_back_when_the_game_moves_in_its_window(now, hides):
    """Something opens above the game, and a free square lies where the tile was taken."""
    table = Table(rack=["S", *[None] * 6])
    trails = [0.0, 0.0]

    def see():
        view = truth(table.game)
        trails[:] = [x + (to - x) / 2 for x, to in zip(trails, table.hand.at, strict=True)]
        if hides == "the tile far behind" and table.hand.down:
            for square, at in [*view.squares.items()]:
                if max(abs(x - to) for x, to in zip(at, trails, strict=True)) < was.pitch:
                    del view.squares[square]
        if hides == "the tile" and table.hand.down:  # it hides the square under it
            near = min(view.squares, key=lambda sq: math.dist(view.squares[sq], table.hand.at))
            if math.dist(view.squares[near], table.hand.at) < was.pitch:
                del view.squares[near]
        if hides == "a bubble":  # of the game, over the lower left corner, before and after
            for square in itertools.product(range(was.rows - 2, was.rows), range(5)):
                del view.squares[square]
        return view

    over, game = drags(table), table.game
    was, let_go = game.geometry, []
    table.see = see
    table.hand.frame = (0, 0, 2000, 2000)
    x, y, w, h = was.rack_slots[0]
    down = round(y + h / 2 - (was.origin[1] + (was.rows - 0.5) * was.pitch))
    put = game._put_down
    game._put_down = lambda x, y: (let_go.append((x, y)), put(x, y))

    def move():
        if over() and game.geometry is was:
            now_at = was.scaled(1.0)
            now_at.origin = (was.origin[0], was.origin[1] + down)
            now_at.rack_slots[:] = [(x, y + down, w, h) for x, y, w, h in was.rack_slots]
            game.geometry = now_at
            if now:
                table.placer.look(table.see())
                table.placer.stop("Stopped", now=True)

    table.each_step = move
    assert table.run(*SEATS[:1]) == ("Stopped" if now else "The board moved")
    assert let_go == [(x + w / 2, y + down + h / 2)] and not game.tentative


@pytest.mark.parametrize("now", [False, True])
@pytest.mark.parametrize("ends", [False, True], ids=["", "the picture ends below"])
@pytest.mark.parametrize(
    "right,down,zoom",
    [(0, 1, 1), (0, 2, 1), (0, -1, 1), (1, 0, 1), (-2, 0, 1), (0, 0, 1.3), (0, 0, 0.7)],
)
def test_the_last_tile_goes_back_to_a_rack_that_stayed(right, down, zoom, ends, now):
    """The player moves the board, or changes its size, under a rack that floats over it."""
    table = Table(rack=["S", *[None] * 6])
    over, game = drags(table), table.game
    was, let_go, put = game.geometry, [], game._put_down
    was.rack_slots[:] = [(x, y - round(3 * was.pitch), w, h) for x, y, w, h in was.rack_slots]
    x, y, w, h = was.rack_slots[0]

    def see():
        view, pitch = truth(game), game.geometry.pitch
        for square, at in [*view.squares.items()] if ends else ():
            if at[1] + pitch / 2 > y + 1.3 * h:
                del view.squares[square]
        return view

    def move():
        if over() and game.geometry is was:
            now_at = was.scaled(zoom)
            (a, b), pitch = was.origin, was.pitch
            now_at.origin = (
                a + 6.5 * pitch * (1 - zoom) + right * pitch,
                b + 5 * pitch * (1 - zoom) + down * pitch,
            )
            now_at.rack_slots[:] = was.rack_slots
            game.geometry = now_at
            if now:
                table.placer.look(table.see())
                table.placer.stop("Stopped", now=True)

    game._put_down = lambda x, y: (let_go.append((x, y)), put(3, 3))
    table.see, table.each_step = see, move
    table.hand.frame = (0, 0, 2000, 2000)
    assert table.run((2, 4, "S")) == ("Stopped" if now else "The board moved")
    assert let_go == [(x + w / 2, y + h / 2)]


@pytest.mark.parametrize("told", [False, True], ids=["", "the frame is known"])
@pytest.mark.parametrize("looks", [1, 2, 4])
@pytest.mark.parametrize("right, down", [(0, 2.2), (0, 4), (1, 4), (-1, 3), (0, -3), (2, 0)])
@pytest.mark.parametrize("rack", ["C..SE..", "S......", "XQ..S.Z"])
def test_a_tile_goes_back_to_the_rack_as_the_last_look_showed_it(rack, right, down, looks, told):
    """The game moves in its window while a tile is in the air. So many looks show it at the new
    place, and then no look shows the board. A square can lie at the old place of the tile."""
    drop = next(n for n, kind in steps_of(lambda: Table(rack=rack_with(rack)), [(6, 6, "S")])
                if kind == "release")  # fmt: skip
    for at_step in range(4, drop, 3):

        def move(table):
            left, game, see = [looks], table.game, table.see

            def seen():
                left[0] -= 1
                return see() if left[0] >= 0 else None

            game.geometry, table.see = moved_game(game, 0, right, down, False), seen
            by = right * game.geometry.pitch, down * game.geometry.pitch
            slots = game.geometry.rack_slots
            slots[:] = [(x + by[0], y + by[1], w, h) for x, y, w, h in slots]
            shown_now(table)

        def make():
            table = rack_on_top(Table(rack=rack_with(rack)))
            table.hand.frame = (0.0, 0.0, 900.0, 700.0) if told else None
            return table

        table, why, _ = run_with(make, [(6, 6, "S")], at_step, move)
        assert why in ("The board moved", "The board is not in view"), at_step
        assert not table.game.tentative and table.game.rack == rack_with(rack), (at_step, why)


NEW_ORDERS = {
    "stays": lambda tiles: tiles,
    "closes to the left": lambda tiles: sorted(tiles, key=lambda tile: tile is None),
    "closes to the right": lambda tiles: sorted(tiles, key=lambda tile: tile is not None),
    "turned round": lambda tiles: tiles[::-1],
    "one on": lambda tiles: tiles[1:] + tiles[:1],
    "the ends": lambda tiles: [tiles[-1], *tiles[1:-1], tiles[0]],
}


@pytest.mark.parametrize("order", NEW_ORDERS)
@pytest.mark.parametrize("zoom, right, down, rack_too", [
    (0, 1, 0, False), (0, 0, -0.5, False), (0.1, 0, 0, False), (0, 1, 0, True), (0, 0, -2, True),
    (0, -1, 1, True), (-0.1, 0, 0, True),
])  # fmt: skip
@pytest.mark.parametrize("rack", ["E..XS..", "E.....X", "XSE....", "XASTE.C", "..EX...", "X.....E"])
def test_a_tile_goes_back_to_a_rack_over_the_board_in_another_order(
    rack, zoom, right, down, rack_too, order
):
    """The rack lies over the lower rows of the board. The board moves, and the other rack tiles
    change their slots in the same moment or a little later."""

    def make(told=False):
        table = Table(rack=rack_with(rack))
        geo = table.game.geometry
        geo.rack_slots[:] = [(x, y - 4 * geo.pitch, w, h) for x, y, w, h in geo.rack_slots]
        table.hand.frame = (0.0, 0.0, 900.0, 700.0) if told else None
        return rack_on_top(table)

    (take, _), (drop, _) = steps_of(make, [(3, 7, "E")])
    for at_step, later in itertools.product(range(take + 1, drop, 5), (0, 3, 12)):
        n, told = [], at_step % 2

        def turn(table):
            rack, held = table.game.rack, table.game.taken
            slots = [slot for slot in range(7) if slot != held]
            tiles = NEW_ORDERS[order]([rack[slot] for slot in slots])
            for slot, tile in zip(slots, tiles, strict=True):
                rack[slot] = tile
            shown_now(table)

        def move(table, later=later, n=n):
            game, was = table.game, table.game.geometry
            geo = game.geometry = moved_game(game, zoom, right, down, rack_too)
            if rack_too:
                geo.rack_slots[:] = [(x + right * was.pitch, y + down * was.pitch, w, h)
                                     for x, y, w, h in geo.rack_slots]  # fmt: skip
            shown_now(table)
            each, table.each_step = table.each_step, lambda: (each(), n.append(1), turns(table))

        def turns(table, later=later, n=n):
            if len(n) == max(later, 1):
                turn(table)

        table, why, _ = run_with(lambda told=told: make(told), [(3, 7, "E")], at_step, move)
        assert why == "The board moved", (at_step, later)
        assert not table.game.tentative, (at_step, later, table.hand.log)
        assert sorted(filter(None, table.game.rack)) == sorted(rack.replace(".", ""))


def test_the_hand_goes_back_to_the_rack_although_the_player_goes_on_moving():
    table = Table()
    over = drags(table)

    def push():
        if over() or table.placer._why:
            table.hand.at = (table.hand.at[0] + 9, table.hand.at[1])

    table.each_step = push
    assert table.run(*SEATS) == "You moved the mouse"
    assert table.game.rack == list("CATSEE?") and not table.game.tentative


@pytest.mark.parametrize("seen", [True, False])
def test_the_hand_waits_for_the_tile_that_trails_behind_the_pointer(seen):
    table = Table()
    game = table.game = LivelyGame(seed=5, opening_turns=0, clock=lambda: table.now)
    game.rack = list("CATSEE?")
    table.hand.game = game

    def shown():
        view = truth(game)
        if seen and (square := game.target()) is not None:
            view.tiles[square] = ""  # the tile in the hand, over the square that gets it
        return view

    table.see = shown
    assert table.run(*SEATS) == ""
    assert game.tentative == {(r, c): (ch, False) for r, c, ch in SEATS} and not game.pressed
    assert table.now < (7 if seen else 9)


def test_a_board_out_of_view_ends_the_work():
    table = Table()
    table.see = lambda: None
    assert table.run(*SEATS) == "The board is not in view" and not table.hand.log


def test_a_laid_tile_that_is_hard_to_read_does_not_stop_the_others():
    table = Table()
    table.see = lambda: truth(table.game, unclear=table.game.tentative)
    assert table.run(*SEATS) == ""
    assert len(table.game.tentative) == 5


# one gate before each event that the game acts on


def wanted(tiles):
    return {(r, c): (ch, bool(b)) for r, c, ch, *b in tiles}


def nothing_lies_wrong(game, tiles, also=()):
    """Each tile that lies on the board of the game is on its square of the play, with its
    letter, and the hand of the game is empty."""
    want = wanted(tiles)
    for square, (letter, blank) in game.tentative.items():
        if square not in also:
            assert square in want, (square, letter)
            assert (letter, blank) == want[square] or (blank, letter) == (want[square][1], "")
    assert game.drag is None


def steps_of(make, tiles):
    """A run without a fault: the kind of each event, with the number of the step that sent it."""
    table, n, events = make(), [0], []
    table.each_step = lambda: n.__setitem__(0, n[0] + 1)

    def noted(kind, send):
        return lambda arg: (events.append((n[0], kind)), send(arg))

    for kind in ("press", "release", "type"):
        setattr(table.hand, kind, noted(kind, getattr(table.hand, kind)))
    assert table.run(*tiles) == ""
    return events


def run_with(make, tiles, at_step, fault):
    """Run the play. Before step `at_step` of the placer, `fault(table)` changes something.
    Returns the table, the reason of the end, and how the game was at the fault."""
    table, n, then = make(), [0], SimpleNamespace(log=0)

    def each():
        n[0] += 1
        if n[0] == at_step:
            game, hand = table.game, table.hand
            then.__dict__.update(log=len(hand.log), down=hand.down, laid=dict(game.tentative))
            fault(table)

    table.each_step = each
    why = table.run(*tiles)
    then.after = [kind for kind, _ in table.hand.log[then.log :]]
    return table, why, then


def near_the_events(events, leads=range(6)):
    return sorted({n - lead for n, _ in events for lead in leads if n > lead})


def shown_now(table):
    table.placer.look(table.see())


WAYS = {
    "drag": {},
    "click": {"way": Placing(tiles="click")},
    "drag, closes": {"closes_gaps": True},
    "click, closes": {"way": Placing(tiles="click"), "closes_gaps": True},
    "letter list": {
        "way": Placing(blank="click", picker=PICKER),
        "lists_letters": True,
        "closes_gaps": True,
    },
}
GONE = {
    "not in front": (lambda hand: setattr(hand, "front", False), "The game is not in front"),
    "another window": (lambda hand: setattr(hand, "covers", lambda at: 2), "Another window covers"),
    "TileLens": (lambda hand: setattr(hand, "covers", lambda at: None), "TileLens covers"),
}


@pytest.mark.parametrize("gone", GONE)
@pytest.mark.parametrize("way", WAYS)
def test_no_event_goes_to_a_game_that_is_not_in_front_or_not_at_the_pointer(way, gone):
    """The fault comes up to five steps before each press, release and key of a play, also in
    the same step."""
    tiles = [SEATS[0], SEATS[3], (6, 9, "D", True)]
    change, why_not = GONE[gone]

    def make():
        return Table(**WAYS[way])

    events = steps_of(make, tiles)
    assert {kind for _, kind in events} == {
        "press",
        "release",
        "press" if "list" in way else "type",
    }
    for at_step in near_the_events(events):
        table, why, then = run_with(make, tiles, at_step, lambda table: change(table.hand))
        case = (at_step, then.after, why)
        assert "press" not in then.after and then.after.count("release") == then.down, case
        assert "type" not in then.after, case
        assert table.game.tentative.keys() == then.laid.keys(), "no tile after the fault"
        nothing_lies_wrong(table.game, tiles)
        # the last press was before the fault, or only the key was left
        assert why.startswith(why_not) or (why == "" and table.game.tentative == wanted(tiles))


@pytest.mark.parametrize("back", [1, 2, 3])
@pytest.mark.parametrize("tiles", [SEATS[:1], [SEATS[3], SEATS[0]], [SEATS[2], (6, 9, "D", True)]])
@pytest.mark.parametrize("way", ["drag", "click", "letter list"])
def test_a_pointer_that_stays_on_its_way_is_not_a_late_pointer(way, tiles, back):
    """The system can show the pointer late, at a place where the hand had it before. Here the
    player puts the pointer back to such a place, so many movements before the last one, and it
    stays there. This is done at each step between the end of a movement and the event that
    follows it."""

    def make():
        return Table(**WAYS[way])

    clean, n, sent = make(), [0], []
    clean.each_step = lambda: n.__setitem__(0, n[0] + 1)

    def noted(kind, send):
        return lambda arg: (sent.append((n[0], kind, arg)), send(arg))

    for kind in ("move", "press", "release", "type"):
        setattr(clean.hand, kind, noted(kind, getattr(clean.hand, kind)))
    assert clean.run(*tiles) == ""
    cases = 0
    for i, (step, kind, _) in enumerate(sent):
        last = sent[i - 1]
        if kind == "move" or last[1] != "move":
            continue  # the release of a click follows its press
        rests, before = last[2], sent[i - 1 - back]
        if before[1] != "move" or math.dist(before[2], rests) <= 8:
            continue
        for at_step in range(last[0] + 1, step + 1):
            table, why, then = run_with(
                make, tiles, at_step, lambda table, to=before[2]: setattr(table.hand, "at", to)
            )
            case = (kind, step, at_step, then.after, why)
            assert why.startswith("You moved the mouse"), case
            assert ("still selected" in why) == table.game.picked, case
            assert then.after == ["release"] * then.down, case
            assert table.game.tentative == then.laid and table.game.drag is None, case
            cases += 1
    assert cases >= len(tiles) * 3


def turned_round(rack):
    return rack[::-1]


def one_to_the_left(rack):
    return rack[1:] + rack[:1]


def two_change_places(rack):
    a, b = [i for i, tile in enumerate(rack) if tile is not None and tile != rack[-1]][:2]
    return [rack[b] if i == a else rack[a] if i == b else tile for i, tile in enumerate(rack)]


def gaps_first(rack):
    return sorted(rack, key=lambda tile: tile is not None)


ORDERS = [turned_round, one_to_the_left, two_change_places, gaps_first]


@pytest.mark.parametrize("order", ORDERS, ids=lambda order: order.__name__)
@pytest.mark.parametrize("way", ["drag", "click", "drag, closes"])
@pytest.mark.parametrize("tiles", [SEATS[:1], SEATS[1:4], [SEATS[2], (6, 9, "D", True)]])
def test_the_hand_takes_the_tile_that_the_newest_look_shows_at_the_pointer(tiles, way, order):
    """The rack gets another order up to 16 steps before each press on a rack tile."""

    def make():
        return Table(**WAYS[way])

    def change(table):
        game = table.game
        if game.taken is None and not table.hand.down:
            game.rack = order(game.rack)
            shown_now(table)

    presses = [event for event in steps_of(make, tiles) if event[1] == "press"]
    rack_presses = presses[:: 2 if "click" in way else 1]
    for at_step in near_the_events(rack_presses, leads=(0, 1, 2, 3, 5, 8, 12, 16)):
        table, why, then = run_with(make, tiles, at_step, change)
        nothing_lies_wrong(table.game, tiles)
        assert why == "" and table.game.tentative == wanted(tiles), (at_step, why)


@pytest.mark.parametrize("change", ["a tile goes", "a tile comes"])
@pytest.mark.parametrize("way", ["drag", "click"])
def test_a_rack_with_other_tiles_stops_the_hand_before_the_next_press(way, change):
    tiles = SEATS[:3]

    def make():
        return Table(rack=[*"CATSEE", None], **WAYS[way])

    def other(table):
        game = table.game
        if game.taken is not None or table.hand.down:
            return
        if change == "a tile goes":
            game.rack[game.rack.index("E")] = None
        else:
            game.rack[game.rack.index(None)] = "Q"
        shown_now(table)

    presses = [event for event in steps_of(make, tiles) if event[1] == "press"]
    for at_step in near_the_events(presses[:: 2 if way == "click" else 1], leads=(0, 1, 4, 9)):
        table, why, then = run_with(make, tiles, at_step, other)
        if "E" in table.game.rack or "Q" in table.game.rack or len(then.laid) == 3:
            assert then.after == ["release"] * then.down and why, (at_step, why)
            assert table.game.tentative == then.laid
        nothing_lies_wrong(table.game, tiles)


@pytest.mark.parametrize(
    "tiles",
    [[SEATS[1]], [SEATS[1], SEATS[4]], [SEATS[4], (6, 9, "D", True)]],
    ids=["one of two E", "both E", "an E and a blank"],
)
@pytest.mark.parametrize("way", ["drag", "click", "drag, closes", "click, closes"])
def test_a_tile_like_the_one_in_the_hand_that_leaves_the_rack_stops_the_drop(way, tiles):
    """The rack has two E. While the hand holds one of them, or the game holds it selected, the
    other one goes out of the rack: before each step of the play."""

    def make():
        return Table(**WAYS[way])

    def the_other_goes(table):
        game = table.game
        held = game.drag[2] if game.drag is not None else None
        held = held or (game.rack[game.taken] if game.taken is not None else None)
        others = [n for n, tile in enumerate(game.rack) if tile == "E" and n != game.taken]
        went.append(held == "E" and bool(others))
        if went[-1]:
            game.rack[others[0]] = None
            shown_now(table)

    stops = 0
    for at_step in range(1, steps_of(make, tiles)[-1][0] + 1):
        went = []
        table, why, then = run_with(make, tiles, at_step, the_other_goes)
        game, case = table.game, (at_step, why, then.after)
        if not went[0]:
            assert why == "" and game.tentative == wanted(tiles), case
            continue
        assert why.startswith("A tile of your rack lies on another square"), case
        assert then.after == ["release"] * then.down and game.tentative == then.laid, case
        assert game.drag is None and game.rack.count("E") == 1, case
        stops += 1
    assert stops > 5


@pytest.mark.parametrize("looks", [1, 3, None], ids=["one look", "three looks", "for good"])
@pytest.mark.parametrize("way", ["drag", "click"])
def test_no_event_goes_to_the_game_while_the_board_is_out_of_view(way, looks):
    """The board goes out of view before each third step of a play, and before each step near
    an event."""
    tiles = SEATS[:3]

    def make():
        return Table(**WAYS[way])

    def out_of_view(table):
        left, sends = [looks], {kind: getattr(table.hand, kind) for kind in ("press", "release")}

        def see():
            if left[0] == 0:
                return truth(table.game)
            left[0] = left[0] and left[0] - 1
            return None

        def send(kind, at):
            was_down = table.hand.down
            sends[kind](at)
            # only a button that was down comes up, and not over the board if it holds a tile
            unseen = table.placer._view is None
            assert not unseen or (kind == "release" and was_down), kind
            assert not unseen or way == "click" or table.game.tentative == laid

        laid = dict(table.game.tentative)
        table.see = see
        table.hand.press = lambda at: send("press", at)
        table.hand.release = lambda at: send("release", at)
        shown_now(table)

    events = steps_of(make, tiles)
    for at_step in sorted({*range(1, events[-1][0], 3), *near_the_events(events)}):
        table, why, then = run_with(make, tiles, at_step, out_of_view)
        nothing_lies_wrong(table.game, tiles)
        if looks is None:
            assert why.split(". The ")[0] == "The board is not in view", (at_step, why)
            assert then.after == ["release"] * then.down
            assert table.game.tentative == then.laid, "the tile in the hand is in the rack again"
        else:
            assert why == "" and table.game.tentative == wanted(tiles), (at_step, why)


@pytest.mark.parametrize("looks", [13, 15, 16, 17, 18, 19, 20, 22])
@pytest.mark.parametrize("way", ["drag", "click", "letter list"])
def test_a_board_that_was_out_of_view_is_not_one_that_does_not_keep_still(way, looks):
    """The board is out of view for up to two seconds and comes back, from each second step of
    a play on. The hand can wait for it or stop. If it stops, the reason is the true one."""
    tiles = [SEATS[1], (6, 9, "D", True)]

    def make():
        return Table(**WAYS[way])

    def out_of_view(table):
        left, see = [looks], table.see

        def unseen():
            if left[0] == 0:
                return see()
            left[0] -= 1
            return None

        table.see = unseen
        shown_now(table)

    whys = Counter()
    for at_step in range(1, steps_of(make, tiles)[-1][0], 2):
        table, why, then = run_with(make, tiles, at_step, out_of_view)
        nothing_lies_wrong(table.game, tiles)
        whys[why.split(". The ")[0]] += 1
        if why:
            assert then.after == ["release"] * then.down, (at_step, why)
            assert table.game.tentative == then.laid, (at_step, why)
        else:
            assert table.game.tentative == wanted(tiles), at_step
    assert whys.keys() <= {"", "The board is not in view"}, whys
    assert whys["The board is not in view"]


def test_a_rack_that_each_look_shows_in_another_order_does_not_keep_still():
    table, turned = Table(), [False]

    def see():
        turned[0] = not turned[0]
        view = truth(table.game)
        return replace(view, rack=view.rack[::-1]) if turned[0] else view

    table.see = see
    assert table.run(*SEATS) == "The board does not keep still" and not table.hand.log


@pytest.mark.parametrize("right,down", [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0), (1, -2)])
@pytest.mark.parametrize(
    "tile,letter", [((6, 6, "S"), "T"), ((2, 11, "E"), "Q"), ((11, 1, "A"), "E")]
)
def test_a_tile_that_appears_during_a_drag_stops_the_drop(tile, letter, right, down):
    """A tile that is not of the play appears on the square of the drop or on another one,
    before each step of the drag."""
    square = (tile[0] + down, tile[1] + right)

    def appear(table):
        table.game.tentative[square] = (letter, False)
        shown_now(table)

    (press, _), (release, _) = steps_of(Table, [tile])
    for at_step in range(press + 1, release + 1):
        table, why, then = run_with(Table, [tile], at_step, appear)
        assert then.down and then.after == ["release"], at_step
        assert table.game.tentative == {square: (letter, False)}, (at_step, why)
        assert table.game.rack == list("CATSEE?") and table.game.drag is None
        name = square_name(*square)
        assert why in (
            f"The tile on {name} is not part of this play. Take it back",
            f"Square {name} shows {letter}, not {tile[2]}",
        )


@pytest.mark.parametrize("nth", [0, 1], ids=["the first tile", "the second tile"])
@pytest.mark.parametrize(
    "tiles",
    [[(6, 6, "S"), (2, 11, "E")], [(11, 1, "A"), (5, 9, "D", True)], [(8, 3, "E"), (8, 4, "E")]],
    ids=["two tiles", "a tile and a blank", "two equal tiles"],
)
@pytest.mark.parametrize("way", ["drag", "click", "letter list"])
def test_a_tile_with_the_letter_of_a_tile_of_the_play_on_its_square_is_not_that_tile(
    way, tiles, nth
):
    """A tile that is not of the play appears on a free square of the play, with the letter that
    belongs there, before each step. A look can take it for the tile in the hand only in a drag
    of a tile with that letter: a clicked tile stays in the rack, and a blank has no letter
    before the game asks for it."""
    row, col, letter, *_ = tiles[nth]

    def make():
        return Table(**WAYS[way])

    def appear(table):
        game = table.game
        held = game.rack[game.taken] if game.taken is not None and not game.picked else None
        twin.append(letter in (held, game.drag and game.drag[2]))
        if (row, col) not in game.tentative:
            game.tentative[row, col] = (letter, False)
            shown_now(table)

    for at_step in range(1, steps_of(make, tiles)[-1][0] + 1):
        twin = []
        table, why, then = run_with(make, tiles, at_step, appear)
        game, case = table.game, (at_step, why, then.after)
        if (row, col) in then.laid:
            assert why == "" and game.tentative == wanted(tiles), case
            continue
        assert why and then.after == ["release"] * then.down, case
        assert game.tentative == {**then.laid, (row, col): (letter, False)}, case
        laid = Counter(BLANK if blank else ch for ch, blank in then.laid.values())
        assert game.drag is None and Counter(filter(None, game.rack)) + laid == Counter("CATSEE?")
        if then.after and not twin[0]:
            (_, pressed), (_, let_go) = table.hand.log[-2:]
            # the button comes up over the rack, or a click on a square ends where it began
            assert let_go[1] > game.geometry.rack[1] or (let_go == pressed and "click" in way), case


def rack_on_top(table):
    """A tile that is let go on the rack goes to the rack, also where the board lies under it."""
    game, put = table.game, table.game._put_down

    def drop(x, y):
        slots = game.geometry.rack_slots
        put(*((3, 3) if any(a <= x < a + w and b <= y < b + h for a, b, w, h in slots) else (x, y)))

    game._put_down = drop
    return table


def moved_game(game, zoom, right, down, rack_too):
    """The player zooms the board at its upper left corner and shifts it, in squares."""
    was = game.geometry
    geo = was.scaled(1 + zoom)
    geo.origin = (was.origin[0] + right * was.pitch, was.origin[1] + down * was.pitch)
    if not rack_too:
        geo.rack_slots[:] = was.rack_slots
    return geo


ZOOMS = [0.0, 0.01, 0.029, -0.029, 0.05, -0.05, 0.1, -0.1]
SHIFTS = [0.0, 0.1, 0.17, 0.3, 1.0]


@pytest.mark.parametrize("rack_too", [False, True], ids=["the rack stays", "the rack too"])
@pytest.mark.parametrize("towards", [(1, 0), (-1, 0), (0, 1), (0, -1)], ids="RLDU")
@pytest.mark.parametrize("zoom", ZOOMS)
def test_no_tile_lands_on_a_wrong_square_of_a_board_that_moved(zoom, towards, rack_too):
    """The board zooms and shifts once: before the first look of the hand, before a pickup, in
    the air, over the square and between two tiles. A small move lets the hand aim again, a
    larger one stops it."""
    tiles = [(6, 12, "S"), (1, 1, "E")]
    (take, _), (drop, _), (take_2, _), (drop_2, _) = steps_of(Table, tiles)
    moments = [1, take - 4, take, take + 1, drop - 1, take_2 - 3, drop_2 - 2]
    for shift, at_step in itertools.product(SHIFTS, moments):
        right, down = towards[0] * shift, towards[1] * shift

        def move(table, right=right, down=down):
            table.game.geometry = moved_game(table.game, zoom, right, down, rack_too)
            shown_now(table)

        table, why, then = run_with(lambda: rack_on_top(Table()), tiles, at_step, move)
        case = (shift, at_step, why, table.game.tentative)
        nothing_lies_wrong(table.game, tiles)
        assert table.game.taken is None, case
        # of the first square, in squares
        off = math.hypot(right + zoom / 2, down + zoom / 2)
        if at_step == 1 or (abs(zoom) < 0.03 and off < 0.19):
            assert why == "" and table.game.tentative == wanted(tiles), case
        elif abs(zoom) > 0.035 or off > 0.22:
            assert why == "The board moved", case
        else:
            raise AssertionError("too near the limit to tell")


@pytest.mark.parametrize(
    "right,down", [(0.0, 0.0), (0.0, 0.1), (0.1, -0.1), (1 / 3, 0.0), (-0.17, 0.07), (0.0, -0.3)]
)
@pytest.mark.parametrize("way", ["drag", "click", "letter list"])
def test_the_pointer_rests_at_the_place_of_each_press_and_release(way, right, down):
    """The board lies so many squares beside its place from the start, so the middle of a square
    is no round number. The look shows what is under the pointer, and the event goes there. One
    tile and a blank, on squares all over the board."""
    beside = []
    for row in range(1, 12):
        table = Table(**WAYS[way])
        table.game.geometry = moved_game(table.game, 0.0, right, down, rack_too=False)

        def checked(kind, send, hand=table.hand):
            def sent(at):
                if at != hand.at:
                    beside.append((kind, at, hand.at))
                    hand.at = at
                send(at)

            return sent

        for kind in ("press", "release"):
            setattr(table.hand, kind, checked(kind, getattr(table.hand, kind)))
        tiles = [(row, row * 4 % 13, "S"), (row, (row * 4 + 6) % 13, "D", True)]
        assert table.run(*tiles) == "" and table.game.tentative == wanted(tiles)
    assert not beside


# a rack tile that the game holds selected after a click


def clicks_it_back(game):
    """The player clicks the selected rack tile once, and the game lets go of it."""
    x, y, w, h = game.geometry.rack_slots[game.taken]
    game.press(x + w / 2, y + h / 2)
    game.release(x + w / 2, y + h / 2)


def out_of_view(table):
    table.see = lambda: None
    shown_now(table)


STOPS = {
    **{
        what: (lambda table, what=what: player_does(table.hand, what), why)
        for what, why in PLAYER.items()
    },
    "not in front": (
        lambda table: setattr(table.hand, "front", False),
        "The game is not in front. Click it once",
    ),
    "out of view": (out_of_view, "The board is not in view"),
    "the session": (lambda table: table.placer.stop("Stopped"), "Stopped"),
}


@pytest.mark.parametrize("stop", STOPS)
@pytest.mark.parametrize("tiles", [SEATS[:1], SEATS[1:3], [SEATS[3], (6, 9, "D", True)]])
def test_after_a_stop_the_hand_does_not_click_a_selected_tile_back_and_says_so(tiles, stop):
    """The stop comes at each step from the press on a rack tile to the click on its square."""

    def make():
        return Table(way=Placing(tiles="click"))

    fault, reason = STOPS[stop]
    presses = [n for n, kind in steps_of(make, tiles) if kind == "press"]
    for at_step in (
        n for a, b in zip(presses[::2], presses[1::2], strict=True) for n in range(a + 1, b + 1)
    ):
        table, why, then = run_with(make, tiles, at_step, fault)
        game, sent = table.game, len(table.hand.log)
        assert then.after == ["release"] * then.down, "no click after the stop"
        assert game.picked and game.tentative == then.laid, at_step
        tile = "blank" if game.rack[game.taken] == BLANK else game.rack[game.taken]
        assert why == f"{reason}. {STILL_SELECTED.format(tile)}"
        table.hand.front, table.see = True, lambda table=table: truth(table.game)
        assert table.run(*tiles) == SELECTED, "the look shows the selection"
        assert len(table.hand.log) == sent and game.picked
        clicks_it_back(game)
        assert table.run(*tiles) == "" and game.tentative == wanted(tiles), at_step


@pytest.mark.parametrize("stop", STOPS)
def test_a_stop_during_the_click_on_the_square_names_no_selected_tile(stop):
    def make():
        return Table(way=Placing(tiles="click"))

    fault, reason = STOPS[stop]
    events = steps_of(make, SEATS[:2])
    (press, _), (release, _) = events[2:4]
    for at_step in range(press + 1, release + 1):
        table, why, then = run_with(make, SEATS[:2], at_step, fault)
        assert then.down and then.after == ["release"] and why == reason, (at_step, why)
        assert not table.game.picked and len(table.game.tentative) == 1, "the tile lies"
        assert table.hand.log[-1][1] == table.hand.log[-2][1], "the button comes up where it is"


@pytest.mark.parametrize("slot", [0, 3, 6])
@pytest.mark.parametrize("kind", ["plain", "lively"])
def test_a_picture_of_the_test_games_does_not_show_a_selected_rack_tile(kind, slot):
    """So no reader fills View.picked. If a game draws the selection, a look can carry it."""
    game = FakeGame(seed=5, opening_turns=0)
    if kind == "lively":
        game = LivelyGame(seed=5, opening_turns=0, clock=lambda: 0.0)
    x, y, w, h = game.geometry.rack_slots[slot]
    before = game.frame()
    game.press(x + w / 2, y + h / 2)
    game.release(x + w / 2, y + h / 2)
    assert game.picked and game.taken == slot
    assert (game.frame() == before).all()


# what counts as proof


def fault_at_drop(table, nth, by=(0, 0)):
    """The game puts the tile of drop `nth` so many squares beside the place where it was let
    go. Gives where the hand let it go and where it lies, as squares, once that drop came."""
    game, put, drops, fault = table.game, table.game._put_down, [], SimpleNamespace(square=None)

    def drop(x, y):
        drops.append((x, y))
        if len(drops) - 1 != nth:
            return put(x, y)
        (ox, oy), pitch = game.geometry.origin, game.geometry.pitch
        fault.square = (int((y - oy) // pitch), int((x - ox) // pitch))
        fault.lies = (fault.square[0] + by[1], fault.square[1] + by[0])
        put(x + by[0] * pitch, y + by[1] * pitch)

    def unseen(tile_too=False):
        return lambda: fault.square and {fault.square, *([fault.lies] if tile_too else [])}

    game._put_down, fault.unseen = drop, unseen
    return fault


def hidden(table, squares, looks=None):
    """The look does not show these squares, for so many looks or for good."""
    left = [looks]

    def see():
        shown, out = truth(table.game), squares()
        if out and left[0] != 0:
            left[0] = left[0] and left[0] - 1
            for square in out:
                shown.squares.pop(square, None)
                shown.tiles.pop(square, None)
        return shown

    table.see = see


BESIDE = {"on it": (0, 0), "right": (1, 0), "left": (-1, 0), "below": (0, 1), "above": (0, -1)}
PLAYS = [[(6, 6, "S")], [(8, 3, "T"), (8, 6, "E"), (8, 9, "A")], [(3, 9, "E"), (5, 9, "D", True)]]


@pytest.mark.parametrize("hides", ["the square", "the square and the tile"])
@pytest.mark.parametrize("beside", BESIDE)
@pytest.mark.parametrize("tiles", PLAYS, ids=["one", "three", "with a blank"])
@pytest.mark.parametrize("way", ["drag", "click"])
def test_a_tile_on_a_square_that_stays_hidden_is_not_laid(way, tiles, beside, hides):
    """Something hides the square from the drop on, for each tile of the play in turn. The game
    lays the tile there or on a square beside it."""
    for nth in range(len(tiles)):
        table = Table(**WAYS[way])
        fault = fault_at_drop(table, nth, BESIDE[beside])
        both = hides != "the square"
        hidden(table, fault.unseen(both))
        why = table.run(*tiles)
        game, name = table.game, square_name(*fault.square)
        letter, blank = game.tentative[fault.lies]
        assert len(game.tentative) == nth + 1, "no tile after the one that no look showed"
        assert not [e for e in table.hand.log if e[0] == "type"]
        assert (game.naming is not None) == blank
        assert table.placer.left == len(tiles) - nth
        if both or blank or beside == "on it":
            assert why == NOT_SEEN.format(name, "blank" if blank else letter), (nth, why)
        else:  # the look shows the letter on a square beside the play
            assert (
                why
                == f"The tile on {square_name(*fault.lies)} is not part of this play. Take it back"
            )


@pytest.mark.parametrize("looks", [1, 4, 12])
@pytest.mark.parametrize("way", ["drag", "click", "letter list"])
def test_a_square_that_is_hidden_for_a_while_does_not_stop_the_hand(way, looks):
    tiles = PLAYS[2]
    for nth in range(len(tiles)):
        table = Table(**WAYS[way])
        fault = fault_at_drop(table, nth)
        hidden(table, fault.unseen(), looks)
        assert table.run(*tiles) == "" and table.game.tentative == wanted(tiles), (nth, looks)


@pytest.mark.parametrize("beside", [name for name in BESIDE if name != "on it"])
@pytest.mark.parametrize("looks", [0, 4, 12])
@pytest.mark.parametrize("way", ["drag", "click"])
def test_a_tile_that_the_game_lays_beside_its_square_ends_the_work_with_a_reason(
    way, looks, beside
):
    """Also if something hides its square for a while."""
    for tiles in PLAYS:
        for nth in range(len(tiles)):
            table = Table(**WAYS[way])
            fault = fault_at_drop(table, nth, BESIDE[beside])
            hidden(table, fault.unseen(), looks)
            why = table.run(*tiles)
            assert why and len(table.game.tentative) == nth + 1, (nth, why)
            assert "Take it back" in why or "shows" in why or "did not land" in why


@pytest.mark.parametrize("looks", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("other", ["Q", "q"])
@pytest.mark.parametrize("beside", [name for name in BESIDE if name != "on it"])
@pytest.mark.parametrize("way", ["drag", "click"])
def test_another_tile_on_the_square_is_no_proof_for_the_tile_of_the_drop(way, beside, other, looks):
    """The game lays the tile beside its square, where nothing shows it. Its square shows a
    tile of another letter for some looks, and then something hides that square too."""
    for tiles in PLAYS:
        for nth in range(len(tiles)):
            table = Table(**WAYS[way])
            fault, left = fault_at_drop(table, nth, BESIDE[beside]), [looks]

            def see(table=table, fault=fault, left=left):
                shown = truth(table.game)
                if fault.square:
                    for square in (fault.square, fault.lies):
                        shown.squares.pop(square, None)
                        shown.tiles.pop(square, None)
                    if left[0]:
                        left[0] -= 1
                        x, y = truth(table.game).squares[fault.square]
                        shown.squares[fault.square], shown.tiles[fault.square] = (x, y), other
                return shown

            table.see = see
            why = table.run(*tiles)
            assert why and len(table.game.tentative) == nth + 1, (tiles, nth, why)
            assert not [e for e in table.hand.log if e[0] == "type"]


@pytest.mark.parametrize("taken_back", [False, True])
@pytest.mark.parametrize("way", ["drag", "click"])
@pytest.mark.parametrize("tiles", PLAYS[1:], ids=["three", "with a blank"])
def test_a_tile_that_a_look_showed_on_its_square_stays_laid_while_the_rack_agrees(
    tiles, way, taken_back
):
    """Something hides the square of the first tile for good after the second one lies."""
    table = Table(**WAYS[way])
    game, first = table.game, []

    def lost():
        if not first and len(game.tentative) < 2:
            return None
        first[:] = first or [next(iter(game.tentative))]
        if taken_back and first[0] in game.tentative:
            letter, blank = game.tentative.pop(first[0])
            game.rack[game.rack.index(None)] = BLANK if blank else letter
        return first

    hidden(table, lost)
    why = table.run(*tiles)
    if taken_back:
        assert why == f"Square {square_name(*first[0])} is hard to read", why
        assert len(game.tentative) == 1
    else:
        assert why == "" and game.tentative == wanted(tiles)


RACK_CHANGES = {
    "a tile comes": "The rack has changed",
    "a tile goes": "A tile of your rack lies on another square. Take it back",
}


@pytest.mark.parametrize("change", RACK_CHANGES)
@pytest.mark.parametrize("way", ["drag", "click"])
@pytest.mark.parametrize("tiles", [SEATS[:1], SEATS[1:4]], ids=["one", "three"])
def test_a_rack_that_changes_while_a_tile_is_on_its_way_is_the_reason(tiles, way, change):
    """Before each step from the first press on a rack tile to the end of the play."""

    def make():
        return Table(rack=[*"CATSEZ", None], **WAYS[way])

    def other(table):
        rack = table.game.rack
        if change == "a tile goes":
            rack[rack.index("Z")] = None
        else:
            rack[-1] = "Q"
        shown_now(table)

    first = steps_of(make, tiles)[0][0]
    for at_step in itertools.count(first + 1):
        table, why, then = run_with(make, tiles, at_step, other)
        if not hasattr(then, "laid"):
            assert why == "" and at_step > first + 20, "the play ended before this step"
            break
        nothing_lies_wrong(table.game, tiles)
        assert "press" not in then.after, (at_step, then.after)
        if why:
            assert why.split(". The ")[0] == RACK_CHANGES[change], (at_step, why)
        else:  # only the last look of the play was left
            assert table.game.tentative == wanted(tiles), at_step


@pytest.mark.parametrize("looks", [1, 3, None], ids=lambda n: f"{n} looks")
@pytest.mark.parametrize("unclear", ["its letter", "the whole rack"])
@pytest.mark.parametrize("way", ["drag", "click"])
@pytest.mark.parametrize("tiles", PLAYS, ids=["one", "three", "with a blank"])
def test_a_letter_that_shows_on_its_square_while_its_tile_is_in_the_rack_is_not_laid(
    tiles, way, unclear, looks
):
    """A look shows the letter of the next tile on its square, though no tile left the rack for
    it, and the rack is hard to read. Before each third step of the play, for some looks or for
    good."""

    def make():
        return Table(**WAYS[way])

    def ghost(table):
        left, see, laid = [looks], table.see, dict(table.game.tentative)
        todo = [t for t in tiles if (t[0], t[1]) not in laid]

        def with_ghost():
            shown = see()
            if left[0] == 0 or not todo or todo[-1][:2] in table.game.tentative:
                return shown
            left[0] = left[0] and left[0] - 1
            row, col, letter, *blank = todo[-1]
            kind = BLANK if blank else letter
            rack = tuple(
                replace(t, letter="") if unclear != "its letter" or t.letter == kind else t
                for t in shown.rack
            )
            tiles_ = shown.tiles | {(row, col): letter.lower() if blank else letter}
            return replace(shown, rack=rack, tiles=tiles_)

        table.see = with_ghost
        shown_now(table)

    last, stops = steps_of(make, tiles)[-1][0], 0
    for at_step in range(1, last, 3):
        table, why, then = run_with(make, tiles, at_step, ghost)
        nothing_lies_wrong(table.game, tiles)
        if why:
            assert looks is None and why.split(". The ")[0] == MORE_LIE, (at_step, why)
            assert "press" not in then.after, (at_step, then.after)
            stops += 1
        else:  # the tile of that letter was in the hand, or the look was in order again
            assert table.game.tentative == wanted(tiles), (at_step, "not every tile lies")
    assert stops > 2 or looks is not None


@pytest.mark.parametrize("look", ["tells a blank", "cannot tell a blank"])
@pytest.mark.parametrize("lie", ["the wrong way round", "the right way round", "the blank alone"])
@pytest.mark.parametrize("way", ["drag", "click"])
@pytest.mark.parametrize("letter, rack", [("E", "E?EC"), ("S", "SQS?TAT"), ("A", "?AAX")])
def test_the_hand_does_not_go_on_beside_a_blank_that_lies_as_another_tile(
    letter, rack, way, lie, look
):
    """The player laid a blank and a tile of one letter before the click. One more tile of the
    play is left for the hand."""
    tile, blank, other = (6, 5), (6, 8), (6, 4, rack[-1])
    tiles = [(*tile, letter), (*blank, letter, True), other]
    table = Table(rack=[*rack, *[None] * (7 - len(rack))], **WAYS[way])
    game = table.game
    laid = {
        "the wrong way round": {tile: (letter, True), blank: (letter, False)},
        "the right way round": {tile: (letter, False), blank: (letter, True)},
        "the blank alone": {tile: (letter, True)},
    }[lie]
    for is_blank in (b for _, b in laid.values()):
        game.rack[game.rack.index(BLANK if is_blank else letter)] = None
    game.tentative = dict(laid)

    def capitals():
        shown = truth(game)
        return replace(shown, tiles={sq: ch.upper() for sq, ch in shown.tiles.items()})

    tells = look == "tells a blank"
    table.see = (lambda: truth(game)) if tells else capitals
    why = table.run(*tiles)
    if lie == "the right way round" or (lie == "the wrong way round" and not tells):
        assert why == "" and game.tentative == laid | {other[:2]: (other[2], False)}
    elif tells:
        assert why == blank_on(tile, letter) and not table.hand.log and game.tentative == laid
    else:  # the look shows the tile on its square, and the rack has that tile too
        assert why == "The rack has changed" and not table.hand.log


# the list of letters for a blank


def lists(tiles="drag", **game):
    way = Placing(tiles=tiles, blank="click", picker=PICKER)
    return {"lists_letters": True, "way": way, **game}


RACKS = {
    "a blank alone at the left": ["?", None, None, None, None, None, None],
    "a blank alone at the right": [None, None, None, None, None, None, "?"],
    "a blank alone in the middle": [None, None, None, "?", None, None, None],
    "two tiles at the right": [None, None, None, None, None, "E", "?"],
    "three tiles with gaps": ["?", None, "C", None, None, "E", None],
    "a full rack": list("CATSEE?"),
}


def clicks_after_the_drop(table):
    """The presses that the hand sent after the tile lay on the board."""
    presses = [e for e in table.hand.log if e[0] == "press"]
    return presses[2 if table.placer.way.tiles == "click" else 1 :]


@pytest.mark.parametrize("letter", "AIJRSZEW")
@pytest.mark.parametrize("rack", RACKS)
@pytest.mark.parametrize("tiles", ["drag", "click"])
def test_the_letter_list_has_its_place_from_the_whole_rack(tiles, rack, letter):
    """Each corner of the list and two letters inside it, for a rack with empty places."""
    for closes in (False, True):
        table = Table(rack=RACKS[rack], **lists(tiles, closes_gaps=closes))
        assert table.run((6, 6, letter, True)) == "", (closes, table.game.tentative)
        assert table.game.tentative == {(6, 6): (letter, True)}
        assert len(clicks_after_the_drop(table)) == 1


@pytest.mark.parametrize("looks", [0, 2, 4, None], ids=lambda n: f"{n} looks")
@pytest.mark.parametrize("rack", RACKS)
@pytest.mark.parametrize("tiles", ["drag", "click"])
def test_a_rack_whose_middle_no_look_tells_leaves_the_letter_to_the_player(tiles, rack, looks):
    """No look tells the middle of the whole rack, for some looks after the blank lies or for
    good. The hand does not take the tiles that are left for the whole rack."""
    for letter in "WE":
        table = Table(rack=RACKS[rack], **lists(tiles))
        left = [looks]

        def see(table=table, left=left):
            shown = truth(table.game)
            if table.game.naming is None or left[0] == 0:
                return shown
            left[0] = left[0] and left[0] - 1
            return replace(shown, whole_rack=None)

        table.see = see
        why = table.run((6, 6, letter, True))
        if looks is None:
            assert why == f"Choose {letter} for the blank in the game"
            assert table.game.tentative == {(6, 6): ("", True)}
            assert not clicks_after_the_drop(table)
        else:
            assert why == "" and table.game.tentative == {(6, 6): (letter, True)}, why


ELSEWHERE = {"S": (0.0, -3.0), "A": (4.4, -8.0), "Q": (-4.4, 5.6)}


@pytest.mark.parametrize("picker", ["of the game", "elsewhere"])
@pytest.mark.parametrize("shows", ["no list", "a list"])
@pytest.mark.parametrize("rack", ["a blank alone at the left", "a full rack"])
@pytest.mark.parametrize("tiles", ["drag", "click"])
def test_no_click_goes_to_a_letter_that_no_look_shows_at_its_place(tiles, rack, shows, picker):
    """The game shows no list of letters, or the profile has the letters at other places than
    the game. A game window is at each of these places."""
    for letter in "SAQ":
        way = Placing(tiles=tiles, blank="click", picker=PICKER | ELSEWHERE)
        way = way if picker == "elsewhere" else lists(tiles)["way"]
        table = Table(rack=RACKS[rack], lists_letters=shows == "a list", way=way)
        why = table.run((6, 6, letter, True))
        if (shows, picker) == ("a list", "of the game"):
            assert why == "" and table.game.tentative == {(6, 6): (letter, True)}
            continue
        assert why == f"Choose {letter} for the blank in the game"
        assert table.game.tentative == {(6, 6): ("", True)}
        assert not clicks_after_the_drop(table)


@pytest.mark.parametrize(
    "right,down,clicks",
    [
        (0.0, 0.0, True),
        (0.1, 0.0, True),
        (-0.15, 0.2, True),
        (0.3, 0.0, False),
        (0.0, -0.4, False),
        (1.1, 0.0, False),
        (-1.1, 0.0, False),
        (0.0, 1.2, False),
        (2.2, -1.2, False),
    ],
)
@pytest.mark.parametrize("tiles", ["drag", "click"])
def test_a_list_at_another_place_than_the_profile_says_gets_no_click(tiles, right, down, clicks):
    """The list of the game lies so many rack tiles beside its place in the profile. A step of
    the list puts another letter at the place of each letter."""
    (x, y) = FakeGame.LETTERS_FIRST
    for rack, letter in itertools.product(RACKS, "AEMRSZ"):
        table = Table(rack=RACKS[rack], LETTERS_FIRST=(x + right, y + down), **lists(tiles))
        why = table.run((6, 6, letter, True))
        named = table.game.tentative[(6, 6)]
        assert named in ((letter, True), ("", True)), "no other letter for the blank"
        if clicks:
            assert why == "" and named == (letter, True), (rack, letter, why)
        else:
            assert why == f"Choose {letter} for the blank in the game", (rack, letter, why)
            assert not clicks_after_the_drop(table)


@pytest.mark.parametrize("looks", [1, 3, None], ids=lambda n: f"{n} looks")
@pytest.mark.parametrize("gone", ["the list", "the letter", "the middle of the rack"])
@pytest.mark.parametrize("tiles", ["drag", "click"])
def test_a_list_that_goes_before_the_click_gets_no_click(tiles, gone, looks):
    """The look loses the list, its letter or the middle of the rack before each step from the
    drop of the blank to the click on the letter, for some looks or for good."""
    play_ = [(6, 6, "R", True)]

    def make():
        return Table(rack=RACKS["three tiles with gaps"], **lists(tiles))

    def lose(table):
        left, see = [looks], table.see

        def without():
            shown = see()
            if left[0] == 0:
                return shown
            left[0] = left[0] and left[0] - 1
            if gone == "the middle of the rack":
                return replace(shown, whole_rack=None)
            letters = (
                {} if gone == "the list" else {k: v for k, v in shown.letters.items() if k != "R"}
            )
            return replace(shown, letters=letters)

        table.see = without
        shown_now(table)

    presses = [n for n, kind in steps_of(make, play_) if kind == "press"]
    for at_step in range(presses[-2] + 1, presses[-1] + 1):
        table, why, then = run_with(make, play_, at_step, lose)
        if looks is None:
            assert why == "Choose R for the blank in the game", (at_step, why)
            assert "press" not in then.after and table.game.tentative == {(6, 6): ("", True)}
        else:
            assert why == "" and table.game.tentative == {(6, 6): ("R", True)}, (at_step, why)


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


@pytest.mark.skipif(sys.platform != "darwin", reason="Quartz windows")
def test_the_mac_hand_tells_the_frame_of_a_window(monkeypatch):
    from tilelens.placing import macos

    bounds = {"X": 10, "Y": 20, "Width": 300, "Height": 200}
    windows = {7: [{"kCGWindowOwnerPID": 1, "kCGWindowBounds": bounds}]}
    monkeypatch.setattr(
        macos.Quartz, "CGWindowListCopyWindowInfo", lambda how, window: windows.get(window, ())
    )
    hand = get_hand("darwin")
    assert hand.frame_of(7) == (10, 20, 300, 200) and hand.frame_of(8) is None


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


@pytest.mark.skipif(sys.platform != "darwin", reason="AppKit events")
def test_the_mac_hand_keeps_one_watch_and_what_it_saw_until_the_end(monkeypatch):
    import AppKit
    import Quartz

    from tilelens.placing import macos

    press = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventOtherMouseDown, (1, 1), 2)
    key = Quartz.CGEventCreateKeyboardEvent(None, macos.ESCAPE, True)
    monitors = []
    events = SimpleNamespace(
        addGlobalMonitorForEventsMatchingMask_handler_=lambda mask, saw: (
            monitors.append(saw) or saw
        ),
        addLocalMonitorForEventsMatchingMask_handler_=lambda mask, saw: monitors.append(saw) or saw,
        removeMonitor_=monitors.remove,
    )
    for event, text in ((press, "You pressed a mouse button"), (key, "You pressed Escape")):
        event = AppKit.NSEvent.eventWithCGEvent_(event)
        hand = get_hand("darwin")
        with monkeypatch.context() as patch:
            patch.setattr(macos.AppKit, "NSEvent", events)
            hand.watch()  # at the click
            monitors[0](event)
            hand.watch()  # at the start, a moment later
            assert hand._touched == text and len(monitors) == 2
            hand.unwatch()
            hand.unwatch()
            assert not monitors
            hand.watch()
            assert hand._touched == "" and len(monitors) == 2
            hand.unwatch()


@pytest.mark.parametrize("trips", [1, 3, 0])
def test_returning_to_the_click_does_not_undo_a_move(trips):
    table = Table()
    table.placer.watch()
    home = table.hand.at

    def trip():
        table.hand.at = (14.0, 5.0)
        table.hand.at = home

    if trips == 0:
        table.each_step = trip
    for _ in range(trips):
        trip()
    assert table.run(*SEATS) == "You moved the mouse"
    assert not table.hand.log


@pytest.mark.skipif(sys.platform != "darwin", reason="AppKit events")
@pytest.mark.parametrize("surface", ["panel", "board", "other app"])
@pytest.mark.parametrize("distance", [8, 9])
def test_mac_motion_during_the_wait(monkeypatch, surface, distance):
    import AppKit
    import Quartz

    from tilelens.placing import macos

    callbacks = {}

    def attach(where, mask, callback):
        assert mask & AppKit.NSEventMaskMouseMoved
        callbacks[where] = callback
        return where

    def motion(x, own=False):
        raw = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, (x, 5), 0)
        if own:
            Quartz.CGEventSetIntegerValueField(raw, Quartz.kCGEventSourceUserData, macos.MARK)
        return AppKit.NSEvent.eventWithCGEvent_(raw)

    events = [motion(100, True), motion(5 + distance), motion(5)]
    hand = get_hand("darwin")
    hand.position = lambda: (5, 5)
    monkeypatch.setattr(
        macos.AppKit,
        "NSEvent",
        SimpleNamespace(
            addLocalMonitorForEventsMatchingMask_handler_=lambda *args: attach("local", *args),
            addGlobalMonitorForEventsMatchingMask_handler_=lambda *args: attach("global", *args),
            removeMonitor_=callbacks.pop,
        ),
    )
    hand.watch()
    for event in events:
        if surface == "panel":
            assert callbacks["local"](event) is event
        else:
            callbacks["global"](event)
    assert hand._touched == ("You moved the mouse" if distance > 8 else "")
    hand.unwatch()
    assert not callbacks


@pytest.mark.parametrize("panel", [True, False])
def test_a_cover_before_the_blank_key_stops_typing(panel):
    table = Table()

    def cover():
        if table.game.naming is not None:
            if panel:
                table.placer.covered = lambda at: True
            else:
                table.hand.covers = lambda at: 2

    table.each_step = cover
    why = table.run((6, 6, "S", True))
    assert "covers" in why
    assert not any(kind == "type" for kind, _ in table.hand.log)
