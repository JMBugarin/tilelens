"""After any events, the live loop must show what a new look at the screen would show."""

import pytest
from livegame import Game

# the first 300, and those that show a new game taken for the old one (330, 1506), another tile
# taken for the lifted one (535, 624), numbers that appear without a new search (2021, 3957), and
# numbers that are lost when a part of the lifted tile was taken for a played one (4146)
SEEDS = [*range(300), 330, 535, 624, 1506, 2021, 3957, 4146]
# those that show an old check window that is applied, and a typed rack that is not learned
CHECKED = [*range(200), 200, 601, 725, 1378]
# with small movements, labels, moments without a clear tile, and plays taken back in a near view;
# the last two show a lone letter that the loop had left out when another one joins it
MORE = [*range(400), 31000080, 31002701]
# seed, most events and share of equal frames of games that seldom come up: a clear letter of a new
# game replaced by the old one, a search dropped when a tile is placed, doubted known tiles, a new
# game that begins with a tile in the hand, and the number of a tile that only the words confirm
RARE = [
    (7083, 6, 0.5),
    (51841, 12, 0.5),
    *((seed, 6, 0.5) for seed in (1100081, 1102031, 1103166, 1104297, 1104501)),
    *((722925, 25, 0.0), (737273, 12, 1.0), (750727, 12, 0.0), (830657, 12, 1.0)),
    *((847454, 25, 1.0), (945922, 25, 1.0), (950557, 12, 0.0), (1346708, 25, 1.0)),
    (1754821, 12, 0.0),
]


@pytest.mark.parametrize("follows", [False, True], ids=["calibrated", "found"])
def test_the_loop_ends_at_what_a_new_look_shows(follows):
    wrong = {}
    for seed in SEEDS:
        game = Game(seed, follows)
        problems = game.play()
        if problems:
            wrong[seed] = game.log, problems
    assert not wrong


@pytest.mark.parametrize("follows", [False, True], ids=["calibrated", "found"])
def test_the_loop_ends_at_what_a_new_look_shows_after_more_kinds_of_events(follows):
    wrong = {}
    for seed in MORE:
        game = Game(seed, follows, more=True)
        problems = game.play(12)
        if problems:
            wrong[seed] = game.log, problems
    assert not wrong


def test_the_loop_waits_for_placed_tiles_of_a_color_that_it_does_not_know():
    wrong = {}
    for seed in [*range(300), 467, 524, 997, 2007]:
        game = Game(seed, follows=False, knows_color=False)
        problems = game.play()
        if problems:
            wrong[seed] = game.log, problems
    assert not wrong


@pytest.mark.parametrize("seed,most,equal", RARE)
def test_the_loop_ends_at_what_a_new_look_shows_in_rare_games(seed, most, equal):
    game = Game(seed, True, equal)
    assert not game.play(most), game.log


def test_the_check_window_can_be_open_while_the_game_goes_on():
    wrong = {}
    for seed in CHECKED:
        game = Game(seed, follows=False, checks=True)
        problems = game.play()
        if problems:
            wrong[seed] = game.log, problems
    assert not wrong
