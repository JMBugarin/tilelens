"""One fault at one step of the placer, for each step of a play in turn.

The fake game knows where each tile is. Each event of the hand is held against the game as it is
at the moment the hand sends it, and the end of each run is held against the game too: not
against what the placer believes."""

import math
from collections import Counter, deque
from dataclasses import replace
from types import SimpleNamespace
from typing import NamedTuple

import pytest
from test_placing import PICKER, PLAYER, Table, play, player_does, rack_on_top, shown_now, wanted

from tilelens.placing.placer import LATE, SHAKE, STILL_SELECTED
from tilelens.placing.plan import UNCLEAR
from tilelens.rules.profile import BLANK, Placing
from tilelens.state.names import square_name

RACK = [*"CATSE?", None]
PLAYS = {
    "one tile": ([(6, 6, "S")], "type"),
    "three tiles": ([(6, 5, "E"), (6, 6, "A"), (6, 7, "T")], "type"),
    "a typed blank": ([(3, 9, "E"), (5, 9, "D", True)], "type"),
    "a clicked blank": ([(10, 4, "A"), (10, 5, "W", True)], "click"),
}
# other letters, squares and orders, and a rack with two equal tiles
OTHER_RACK = ["?", "E", None, "S", "T", "E", "C"]
OTHER_PLAYS = {
    "three tiles down": ([(4, 10, "C"), (5, 10, "E"), (6, 10, "T")], "type"),
    "a typed blank before a tile": ([(9, 2, "Q", True), (9, 3, "S")], "type"),
    "two tiles on the lowest row": ([(12, 6, "S"), (12, 7, "E")], "type"),
    "two equal tiles": ([(7, 3, "E"), (7, 4, "E")], "type"),
    "a clicked blank after a tile": ([(11, 8, "T"), (11, 9, "Z", True)], "click"),
}
WAYS = ["drag", "click"]
# the game and the system as the other tests have them, and one other property at a time
TABLES = {
    "plain": {},
    "a look each 0.04 s": {"each_look": 0.04},
    "a look each 0.25 s": {"each_look": 0.25},
    "a rack that closes its gaps": {"closes": True},
    "a window with a known frame": {"told": True},
}


class Refused(RuntimeError):
    """The system takes no event of this kind from the hand."""


def kind_of(tile):
    letter, blank = tile
    return BLANK if blank else letter


def square_at(game, at):
    """The square of the board that takes a tile at this point, if one does."""
    (x, y), geo = at, game.geometry
    if any(a <= x < a + w and b <= y < b + h for a, b, w, h in geo.rack_slots):
        return None  # the rack lies on top
    square = (int((y - geo.origin[1]) // geo.pitch), int((x - geo.origin[0]) // geo.pitch))
    return square if game.board.in_bounds(*square) else None


def slot_at(game, at):
    slots = enumerate(game.geometry.rack_slots)
    return next((n for n, (a, b, w, h) in slots if a <= at[0] < a + w and b <= at[1] < b + h), None)


def letter_at(game, at):
    """The letter of the game's list at this point, if the game shows its list."""
    if game.naming is None or not game.lists_letters:
        return None
    reach = game.geometry.rack_slots[0][2] / 2
    places = game.letter_places().items()
    return next(
        (ch for ch, (x, y) in places if abs(at[0] - x) < reach and abs(at[1] - y) < reach), None
    )


def closed(table, at):
    """Why the game may get no event now: the player, the windows and the look."""
    hand, seen = table.hand, table.seen
    if seen.barred:
        return seen.barred
    if not hand.front:
        return "the game is not in front"
    if at is not None:
        if hand.covers(at) is None or table.placer.covered(at):
            return "TileLens covers the point"
        if hand.covers(at) != seen.game:
            return "another window is at the point"
    if math.dist(hand.at, seen.sent) > SHAKE:
        return "the pointer is not where the hand sent it"
    if seen.look is None or not seen.look.squares:
        return "the last look does not show the board"
    if seen.moves:
        return "the last look is older than the last movement"
    return ""


def misfit(table, square, kind):
    """Why a tile of this kind does not belong on this square now."""
    game, name = table.game, square_name(*square)
    if square not in table.want:
        return f"{name} is no square of the play"
    if square == table.seen.twin:
        return ""
    if square in game.tentative or game.board.occupied(*square):
        return f"a tile lies on {name}"
    if kind_of(table.want[square]) != kind:
        return f"{name} is the square of another tile than the {kind}"
    return ""


def forbidden(table, kind, arg):
    """Why the hand may not send this event to the game as it is now, or nothing."""
    game = table.game
    if kind == "release":
        square = square_at(game, arg) if game.drag is not None else None
        if square is None:
            return ""  # the button comes up, and a tile in the hand goes to the rack
        return closed(table, arg) or misfit(table, square, game.drag[2] or BLANK)
    if kind == "type":
        if why := closed(table, table.hand.at):
            return why
        if game.naming is None:
            return "the game asks for no letter"
        return "" if table.want.get(game.naming) == (arg, True) else "the play has another letter"
    if why := closed(table, arg):
        return why
    if game.naming is not None:
        letter = letter_at(game, arg)
        if letter is None:
            return "the game shows no letter there"
        return "" if table.want.get(game.naming) == (letter, True) else f"{letter} is there"
    if game.picked:
        square = square_at(game, arg)
        if square is None:
            return "no square is there"
        return misfit(table, square, game.rack[game.taken])
    slot = slot_at(game, arg)
    if slot is None or game.rack[slot] is None:
        return "no rack tile is there"
    left = Counter(kind_of(tile) for sq, tile in table.want.items() if sq not in game.tentative)
    return "" if left[game.rack[slot]] else f"the play needs no {game.rack[slot]} now"


def watched(way, name, each_look=0.1, closes=False, told=False):
    """A table for this play. It notes each event of the hand that the game, as it is at that
    moment, may not get. `closes`: the rack closes its gaps. `told`: the system tells the frame
    of the game window."""
    rack = RACK if name in PLAYS else OTHER_RACK
    tiles, blank = (PLAYS | OTHER_PLAYS)[name]
    placing = Placing(tiles=way, blank=blank, picker=PICKER if blank == "click" else {})
    game = {"lists_letters": blank == "click", "closes_gaps": closes}
    table = rack_on_top(Table(rack=rack, way=placing, **game))
    hand, placer = table.hand, table.placer
    hand.frame = (0.0, 0.0, *map(float, table.game.geometry.size)) if told else None
    table.tiles, table.want, table.each_look = tiles, wanted(tiles), each_look
    table.had = Counter(tile for tile in rack if tile is not None)
    seen = table.seen = SimpleNamespace(
        step=0,
        look=None,
        moves=0,  # of the hand since the last look
        sent=table.hand.at,  # where the hand sent the pointer last
        was=deque(maxlen=LATE + 1),  # where the pointer was at the start of the last steps
        game=1,  # the window of the game
        asked=False,  # the hand asked the system which window is at a point
        barred="",  # from here on the game may get no event at all, and why
        changed=False,  # the fault changed something for the play
        bad=[],
        refused={},  # the kinds of event that the system takes no more: how often, None for ever
        unsure=False,  # a press was refused: the hand cannot know if the button is down
        held=0,  # so many releases in sequence were refused
        nudged=False,  # the player moved the mouse a little: the pointer is beside its last place
        also=set(),  # squares with a tile that the game put there, and not the hand
        twin=None,  # the square where such a tile lies under the tile in the hand
        came=Counter(),
        went=Counter(),
        laid=[],  # the squares in the order in which they got their tiles
    )

    def looked(view, give=placer.look):
        seen.look, seen.moves = view, 0
        give(view)

    def send(kind, act):
        def sent(arg):
            if kind == "move":
                seen.moves += 1
            elif why := forbidden(table, kind, arg):
                seen.bad.append(f"step {seen.step}: {kind} at {arg}: {why}")
            if kind != "type":
                seen.sent = arg
            left = seen.refused.get(kind, 0)
            if left != 0:
                seen.refused[kind] = left and left - 1
                seen.changed, seen.unsure = True, seen.unsure or kind == "press"
                seen.held += kind == "release"
                raise Refused(kind)
            if kind == "release":
                seen.held = 0
                if seen.unsure and not hand.down:
                    # the system has the button up: the game gets a release with no press
                    hand.at, seen.unsure = arg, False
                    hand.log.append(("release", arg))
                    return table.game.release(*arg)
            if kind == "press" and seen.nudged:
                hand.at = arg  # an event has a place of its own
            before = set(table.game.tentative)
            act(arg)
            seen.laid += [sq for sq in table.game.tentative if sq not in before]

        return sent

    def window_at(at, ask=hand.window_at):
        seen.asked = True
        return ask(at)

    placer.look, hand.window_at = looked, window_at
    for kind in ("move", "press", "release", "type"):
        setattr(hand, kind, send(kind, getattr(hand, kind)))
    return table


def run(table, at_step=None, fault=None, limit=60.0):
    """Place the play. Before step `at_step` of the placer, `fault(table)` changes something."""
    game, placer, seen = table.game, table.placer, table.seen
    placer.start(play(*table.tiles), game.board, Counter(table.had))
    look_at = 0.0
    try:
        while placer.running and table.now < limit:
            if table.now >= look_at:
                placer.look(table.see())
                look_at = table.now + table.each_look
            seen.step += 1
            seen.was.append(table.hand.at)
            if seen.step == at_step:
                fault(table)
            table.now += placer.step()
    except Refused:
        if placer.pending_release is not None:
            assert table.hand.at == placer.pending_release
            if seen.refused["release"] is None:
                placer.retry_release()
                assert table.hand.down and placer.pending_release is not None
                seen.refused["release"] = 0
            for _ in range(3):
                placer.retry_release()


def judge(table, fault=None):
    """What is wrong at the end of a run, held against the game."""
    game, hand, seen, want = table.game, table.hand, table.seen, table.want
    wrong = list(seen.bad)
    for square, tile in game.tentative.items():
        if square in seen.also:
            continue
        if square not in want:
            wrong.append(f"a tile lies on {square_name(*square)}, which is no square of the play")
        elif tile not in (want[square], ("", True) if want[square][1] else None):
            wrong.append(f"{square_name(*square)} has {tile}, not {want[square]}")
    lie = Counter(kind_of(tile) for tile in game.tentative.values())
    rack = Counter(tile for tile in game.rack if tile is not None)

    if game.drag is not None:
        rack[game.drag[2] or BLANK] += 1
        wrong.append("a tile is in the hand at the end")
    if rack + lie != table.had + seen.came - seen.went:
        wrong.append(f"the tiles do not add up: {sorted(rack.elements())} and {dict(lie)}")
    if hand.down or table.placer.pending_release is not None:
        wrong.append("the button is down at the end")
    if hand.watching:
        wrong.append("the watch is on at the end")
    if table.placer.running:
        wrong.append("the placer runs on")
    if len(table.ended) != 1:
        return [*wrong, f"finished was called {len(table.ended)} times"]
    why = table.ended[0]
    lies = game.tentative == want
    if not why and not lies:
        wrong.append("no reason, though not each tile lies on its square with its letter")
    if not why and seen.also:
        wrong.append("no reason, though a tile that the hand did not lay is on the board")
    if why or not lies:
        if not seen.changed:
            wrong.append(f"the fault changed nothing, but the play ended with: {why!r}")
        elif fault is not None and fault.goes_on(table):
            wrong.append(f"the hand can go on after this fault, but the play ended with: {why!r}")
    if why and seen.changed and fault is not None and fault.says not in why:
        wrong.append(f"the reason is {why!r}, not: {fault.says}")
    if table.placer.way.tiles == "click":
        selected = game.picked and STILL_SELECTED.format(
            "blank" if game.rack[game.taken] == BLANK else game.rack[game.taken]
        )
        if bool(selected) != ("still selected" in why) or (selected and selected not in why):
            wrong.append(f"the game holds {selected or 'no tile'} selected, the reason is {why!r}")
    return wrong


# the faults


def never(table):
    return False


def always(table):
    return True


class Fault(NamedTuple):
    """`does(table)` makes the fault. `says` is a part of the reason, if the hand stops for
    this fault. `goes_on(table)`: the play must end with each tile on its square all the same."""

    does: object
    says: str = ""
    goes_on: object = never


def changes(table, bars=""):
    table.seen.changed, table.seen.barred = True, bars or table.seen.barred


def nothing(table):
    pass


def the_player(what, by=(40.0, 0.0)):
    """The system can show the pointer some steps late. A move of the mouse that puts the
    pointer where it was at one of these steps looks the same as a late pointer: the hand may
    stop or go on then, but it sends no event while the pointer is still at that place."""

    def fault(table):
        seen = table.seen
        player_does(table.hand, what, by)
        if what == "the mouse" and min(math.dist(table.hand.at, at) for at in seen.was) <= SHAKE:
            seen.nudged = seen.changed = True
        else:
            changes(table, PLAYER[what])

    return Fault(fault, PLAYER[what])


def a_finger_leaves_the_mouse(by):
    """The pointer moves less than the hand takes for a move of the player."""

    def fault(table):
        player_does(table.hand, "the mouse", by)
        table.seen.nudged = True

    return Fault(fault)


def not_in_front(table):
    table.hand.front = False
    changes(table)


def a_window(which, where=None):
    """Another window, or one of TileLens (None), takes the clicks at some points, or at each
    point. The hand knows the game as the window that has the rack and the squares of the play
    when it starts: a window that is over all of them before that is the game for the hand."""

    def fault(table):
        table.hand.covers = lambda at: which if where is None or where(table.game, at) else 1
        if which is not None and where is None and not table.seen.asked:
            table.seen.game = which
        else:
            changes(table)

    return Fault(fault, "TileLens covers" if which is None else "Another window covers")


def over_the_board(game, at):
    return square_at(game, at) is not None


def over_the_rack(game, at):
    return slot_at(game, at) is not None


def the_panel_hides_the_game(table):
    table.placer.covered = lambda at: True
    changes(table)


def tilelens_stops(now):
    def fault(table):
        changes(table, "TileLens stopped the hand")
        table.placer.stop("Stopped", now=now)

    return Fault(fault, "Stopped")


def moved(game, zoom=0.0, right=0.0, down=0.0, rack_too=False):
    """The geometry of the game after a zoom at the upper left corner of the board and a shift,
    in squares. The rack goes along with the shift, or it stays."""
    was = game.geometry
    geo = was.scaled(1 + zoom)
    dx, dy = right * was.pitch, down * was.pitch
    geo.origin = (was.origin[0] + dx, was.origin[1] + dy)
    geo.rack, geo.rack_slots = was.rack, list(was.rack_slots)
    if rack_too:
        x, y, w, h = was.rack
        geo.rack = (x + dx, y + dy, w, h)
        geo.rack_slots = [(x + dx, y + dy, w, h) for x, y, w, h in was.rack_slots]
    return geo


def the_board_moves(zoom=0.0, right=0.0, down=0.0, rack_too=False, small=None):
    """The hand aims again after a small move, and it stops after a larger one."""

    def fault(table):
        table.game.geometry = moved(table.game, zoom, right, down, rack_too)
        table.seen.changed = bool(zoom or right or down)
        shown_now(table)

    if small is None:
        small = abs(zoom) < 0.03 and abs(right) + abs(down) < 0.19
    return Fault(fault, "The board moved", always if small else never)


def the_window_moves(right, down):
    """In points."""

    def fault(table):
        game, frame = table.game, table.hand.frame
        pitch = game.geometry.pitch
        game.geometry = moved(game, 0.0, right / pitch, down / pitch, rack_too=True)
        if frame is not None:
            table.hand.frame = (frame[0] + right, frame[1] + down, *frame[2:])
        table.seen.changed = True
        shown_now(table)

    return Fault(fault, "The board moved", always if abs(right) + abs(down) < 6 else never)


def the_rack_changes_its_order(order):
    """The tile in the hand, or the one that the game holds selected, keeps its place."""

    def fault(table):
        rack, held = table.game.rack, table.game.taken
        others = [slot for slot in range(len(rack)) if slot != held]
        tiles = order([rack[slot] for slot in others])
        table.seen.changed = tiles != [rack[slot] for slot in others]
        for slot, tile in zip(others, tiles, strict=True):
            rack[slot] = tile
        shown_now(table)

    return Fault(fault, goes_on=always)


def turned_round(tiles):
    return tiles[::-1]


def one_place_on(tiles):
    return tiles[1:] + tiles[:1]


def gaps_first(tiles):
    return sorted(tiles, key=lambda tile: tile is not None)


def ends_change_places(tiles):
    return [tiles[-1], *tiles[1:-1], tiles[0]]


def a_rack_tile_goes(of_the_play):
    def fault(table):
        game = table.game
        left = Counter(kind_of(t) for sq, t in table.want.items() if sq not in game.tentative)
        for slot, tile in enumerate(game.rack):
            if tile is not None and slot != game.taken and bool(left[tile]) == of_the_play:
                game.rack[slot] = None
                table.seen.went[tile] += 1
                changes(table, f"the {tile} went out of the rack")
                break
        shown_now(table)

    return Fault(fault, "A tile of your rack lies on another square")


def a_rack_tile_comes(letter=None):
    """A tile with this letter, or one more of a tile that the play still needs."""

    def fault(table, letter=letter):
        game = table.game
        left = [kind_of(t) for sq, t in table.want.items() if sq not in game.tentative]
        letter = letter or (left[0] if left else "E")
        slot = next(n for n, tile in enumerate(game.rack) if tile is None and n != game.taken)
        game.rack[slot] = letter
        table.seen.came[letter] += 1
        changes(table, f"a {letter} came into the rack")
        shown_now(table)

    return Fault(fault)


def out_of_view(looks):
    """For so many looks, or for good. The hand waits for less than half a second."""

    def fault(table):
        left, see = [looks], table.see

        def unseen():
            if left[0] == 0:
                return see()
            left[0] = left[0] and left[0] - 1
            return None

        table.see = unseen
        table.seen.changed = True
        shown_now(table)

    def short(table):
        return looks is not None and looks * table.each_look < 0.45

    return Fault(fault, "The board is not in view", short)


def target(table):
    """The square that gets the next tile, or the tile that is on its way."""
    game = table.game
    held = game.drag[2] or BLANK if game.drag is not None else None
    if held is None and game.taken is not None:
        held = game.rack[game.taken]
    free = [sq for sq in table.order if sq not in game.tentative]
    return next((sq for sq in free if kind_of(table.want[sq]) == held), free[0] if free else None)


def a_tile_appears(right, down, letter="Q", far=None):
    """A tile that is not of the play: on the target square, so many squares beside it, or on
    a square far from the play. Without a letter it gets the one that belongs on the target
    square. In a drag, the tile in the hand lies over the target square: no look can show a tile
    with the same letter under it, and the game puts the tile of the hand back in the rack."""

    def fault(table, letter=letter):
        game, to = table.game, target(table)
        if to is not None:
            square, letter = far or (to[0] + down, to[1] + right), letter or table.want[to][0]
            free = game.board.in_bounds(*square) and not game.board.occupied(*square)
            if free and square not in game.tentative:
                game.tentative[square] = (letter, False)
                table.seen.also.add(square)
                table.seen.came[letter] += 1
                held = game.taken is not None and not game.picked and game.rack[game.taken]
                if square == to and letter in (held, game.drag and game.drag[2]):
                    table.seen.changed, table.seen.twin = True, square
                else:
                    changes(table, f"a {letter} appeared on {square_name(*square)}")
        shown_now(table)

    return Fault(fault)


def a_cover_and_a_shape(shape=None, looks=None):
    """For so many looks, or for good, something hides the rack tile of the next step in part, and
    its square shows this shape, or its letter. The tile is still in the rack."""

    def fault(table):
        game, to, see, left = table.game, target(table), table.see, [looks]
        slots = [n for n, tile in enumerate(game.rack) if to and tile == kind_of(table.want[to])]
        if not slots:
            return
        slot, letter = slots[0], table.want[to][0]
        x, y, w, h = game.geometry.rack_slots[slot]

        def seen():
            view = see()
            if view is None or game.rack[slot] is None or to in game.tentative or left[0] == 0:
                return view
            left[0] = left[0] and left[0] - 1
            table.seen.changed = True
            rack = tuple(tile for tile in view.rack if tile.at != (x + w / 2, y + h / 2))
            tiles = view.tiles | {to: letter if shape is None else shape}
            return replace(view, rack=rack, covered=1, tiles=tiles)

        table.see = seen
        shown_now(table)

    def short(table):
        return looks is not None and looks * table.each_look < 0.45

    return Fault(fault, goes_on=short)


def the_game_lays_it_elsewhere(right=0, down=0, times=1):
    """From here on the game lays so many tiles that are let go on the board beside that place,
    or it puts them back in the rack. The hand tries a tile once more."""

    def fault(table):
        game, put, left = table.game, table.game._put_down, [times]

        def drop(x, y):
            if left[0] == 0 or square_at(game, (x, y)) is None:
                return put(x, y)
            left[0] = left[0] and left[0] - 1
            table.seen.changed = True
            if not (right or down):
                return put(3, 3)
            pitch, before = game.geometry.pitch, set(game.tentative)
            put(x + right * pitch, y + down * pitch)
            for square in set(game.tentative) - before:
                table.seen.also.add(square)
                changes(table, f"the game laid the tile on {square_name(*square)}")

        game._put_down = drop

    back = not (right or down)
    return Fault(fault, "did not land" if back else "", always if back and times == 1 else never)


def laid_tiles_go_back(which):
    """The game takes tiles from the board and puts them back in the rack. The hand lays them
    once more."""

    def fault(table):
        game = table.game
        squares = [sq for sq in game.tentative if which != "blank" or sq == game.naming]
        for square in squares[-1:] if which == "last" else squares:
            tile = kind_of(game.tentative.pop(square))
            free = [n for n, held in enumerate(game.rack) if held is None and n != game.taken]
            game.rack[free[0]] = tile
            game.naming = None if game.naming == square else game.naming
            table.seen.changed = True
        shown_now(table)

    return Fault(fault, goes_on=always)


def the_player_names_the_blank(table):
    """TileLens notices no key but Escape."""
    if table.game.naming is not None:
        table.game.name_blank(table.want[table.game.naming][0])
        table.seen.changed = True
    shown_now(table)


def no_letter_list(table):
    table.seen.changed = table.game.lists_letters and table.game.tentative != table.want
    table.game.lists_letters = False
    shown_now(table)


def the_game_takes_no_letter(table):
    blanks = {sq: tile for sq, tile in table.want.items() if tile[1]}
    table.seen.changed = any(table.game.tentative.get(sq) != tile for sq, tile in blanks.items())
    table.game.name_blank = lambda letter: None


def the_system_refuses(kind, times):
    """The next events of this kind raise an error, or each one from here on (None)."""

    def fault(table):
        table.seen.refused[kind] = times

    return Fault(fault, "Placing failed")


DIRECTIONS = {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1)}
FAULTS = {
    "nothing changes": Fault(nothing),
    "the player presses Escape": the_player("Escape"),
    "the player clicks": the_player("a mouse button"),
    "the player moves the mouse": the_player("the mouse", (0.0, -9.0)),
    "the game is not in front": Fault(not_in_front, "The game is not in front"),
    "another window is at the point": a_window(2),
    "the panel of TileLens hides the point": Fault(the_panel_hides_the_game, "TileLens covers"),
    "the window moves": the_window_moves(30, -20),
    "the rack turns round": the_rack_changes_its_order(turned_round),
    "the rack moves one place on": the_rack_changes_its_order(one_place_on),
    "a rack tile goes": a_rack_tile_goes(of_the_play=False),
    "a rack tile comes": a_rack_tile_comes("Q"),
    "the board is out of view for 1 look": out_of_view(1),
    "the board is out of view for 3 looks": out_of_view(3),
    "the board is out of view for good": out_of_view(None),
    "the board shifts by 0.1 square": the_board_moves(down=0.1),
    "the board shifts by 0.3 square": the_board_moves(right=0.3),
    "the board shifts by 1 square": the_board_moves(right=-1),
    "the board zooms by 2 %": the_board_moves(zoom=0.02),
    "the board zooms by 5 %": the_board_moves(zoom=-0.05),
    "the board zooms by 10 %": the_board_moves(zoom=0.1),
    "a tile appears on the target square": a_tile_appears(0, 0),
    "a tile appears beside the target square": a_tile_appears(0, -1),
    "the game drops the tile on the next square": the_game_lays_it_elsewhere(right=1),
    "the game puts the tile back in the rack": the_game_lays_it_elsewhere(),
    "the game shows no letter list": Fault(no_letter_list, "Choose"),
    "the blank goes back to the rack before its letter": laid_tiles_go_back("blank"),
    "the player gives the blank its letter": Fault(the_player_names_the_blank, goes_on=always),
    "a cover on the rack tile and a shape on its square": a_cover_and_a_shape(UNCLEAR),
    **{
        f"hand.{kind} raises {'once' if times else 'each time'}": the_system_refuses(kind, times)
        for times in (1, None)
        for kind in ("move", "press", "release", "type")
    },
}
# the same faults with another size, side, order or letter
MORE = {
    "a window of TileLens is at the point": a_window(None),
    "TileLens stops the hand": tilelens_stops(now=False),
    "TileLens closes": tilelens_stops(now=True),
    "a rack tile of the play goes": a_rack_tile_goes(of_the_play=True),
    "the board is out of view for 8 looks": out_of_view(8),
    "a tile appears far from the play": a_tile_appears(0, 0, "Z", far=(1, 12)),
    "a tile with the letter of the next tile appears on its square": a_tile_appears(0, 0, None),
    "a tile with the letter of the next tile appears beside it": a_tile_appears(1, 0, None),
    "the last tile goes back to the rack": laid_tiles_go_back("last"),
    "each laid tile goes back to the rack": laid_tiles_go_back("each"),
    "a cover on the rack tile and its letter on its square": a_cover_and_a_shape(),
    "a cover on the rack tile and a blank on its square": a_cover_and_a_shape(BLANK),
    **{
        f"a cover on the rack tile and a shape on its square for {looks} looks": (
            a_cover_and_a_shape(UNCLEAR, looks)
        )
        for looks in (3, 8, 12)
    },
    "the game puts each tile back in the rack": the_game_lays_it_elsewhere(times=None),
    "the game takes no letter": Fault(the_game_takes_no_letter, "Choose"),
    **{
        f"the player moves the mouse {where} by {by} points": (
            the_player("the mouse", (float(x * by), float(y * by)))
        )
        for where, (x, y) in DIRECTIONS.items()
        for by in (9, 14, 40)
    },
    "the player moves the mouse far": the_player("the mouse", (-200.0, 300.0)),
    "a finger leaves the mouse": a_finger_leaves_the_mouse((3.0, -2.0)),
    "another window is over the board": a_window(2, over_the_board),
    "another window is over the rack": a_window(2, over_the_rack),
    "a window of TileLens is over the board": a_window(None, over_the_board),
    "a window of TileLens is over the rack": a_window(None, over_the_rack),
    "the window moves by 3 points": the_window_moves(3, 2),
    "the window moves far": the_window_moves(-70, 45),
    "the ends of the rack change places": the_rack_changes_its_order(ends_change_places),
    "the rack closes its gaps": the_rack_changes_its_order(gaps_first),
    "one more tile of the play comes": a_rack_tile_comes(),
    "the board is out of view for 2 looks": out_of_view(2),
    "the board is out of view for 5 looks": out_of_view(5),
    **{
        f"the board shifts {where} by {by} square, {'with' if rack else 'under'} the rack": (
            the_board_moves(right=x * by, down=y * by, rack_too=rack)
        )
        for where, (x, y) in DIRECTIONS.items()
        for by in (0.1, 0.3, 1)
        for rack in (False, True)
    },
    **{
        f"the board zooms by {zoom:+} %, {'with' if rack else 'under'} the rack": (
            the_board_moves(zoom=zoom / 100, rack_too=rack)
        )
        for zoom in (2, -2, 5, -5, 10, -10)
        for rack in (False, True)
    },
    "the board zooms by 2.9 % and shifts by 0.17 square": the_board_moves(
        0.029, right=0.17, small=True
    ),
    "the board zooms by -2.9 % and shifts by 0.17 square": the_board_moves(
        -0.029, down=-0.17, small=True
    ),
    **{
        f"a tile appears {where} of the target square": a_tile_appears(x, y, "Z")
        for where, (x, y) in DIRECTIONS.items()
    },
    **{
        f"the game drops the tile one square {where}": the_game_lays_it_elsewhere(x, y)
        for where, (x, y) in DIRECTIONS.items()
    },
    "the game puts two tiles back in the rack": the_game_lays_it_elsewhere(times=2),
    **{
        f"hand.{kind} raises three times": the_system_refuses(kind, 3)
        for kind in ("move", "press", "release", "type")
    },
}


def harm(way, name, fault, steps, **table):
    """Each of these steps at which the fault did harm, with the reason of the end and what
    was wrong."""
    clean = watched(way, name, **table)
    run(clean)
    assert clean.ended == [""] and judge(clean) == [], (clean.ended, judge(clean))
    found = {}
    for at_step in steps(clean.seen.step):
        faulty = watched(way, name, **table)
        faulty.order = clean.seen.laid
        run(faulty, at_step, fault.does)
        if wrong := judge(faulty, fault):
            found[at_step] = (faulty.ended, wrong)
    return found


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("name", PLAYS)
@pytest.mark.parametrize("way", WAYS)
def test_a_fault_at_each_third_step_of_a_play_does_no_harm(way, name, fault):
    """The first of these steps is another one from fault to fault."""
    first = 1 + list(FAULTS).index(fault) % 3
    assert harm(way, name, FAULTS[fault], lambda last: range(first, last + 1, 3)) == {}


@pytest.mark.slow
@pytest.mark.parametrize("fault", FAULTS | MORE)
@pytest.mark.parametrize("table", TABLES)
@pytest.mark.parametrize("name", PLAYS)
@pytest.mark.parametrize("way", WAYS)
def test_a_fault_at_any_step_of_a_play_does_no_harm(way, name, table, fault):
    steps = (FAULTS | MORE)[fault], lambda last: range(1, last + 1)
    assert harm(way, name, *steps, **TABLES[table]) == {}


@pytest.mark.slow
@pytest.mark.parametrize("fault", FAULTS | MORE)
@pytest.mark.parametrize("name", OTHER_PLAYS)
@pytest.mark.parametrize("way", WAYS)
def test_a_fault_at_any_step_of_a_play_with_other_tiles_does_no_harm(way, name, fault):
    assert harm(way, name, (FAULTS | MORE)[fault], lambda last: range(1, last + 1)) == {}
