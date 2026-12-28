"""After any events, the live loop must show what a new look at the screen would show."""

import pytest
from livegame import Game

# the first 300, and those that show a new game taken for the old one (330, 1506), another tile
# taken for the lifted one (535, 624), and numbers that appear without a new search (2021, 3957)
SEEDS = [*range(300), 330, 535, 624, 1506, 2021, 3957, 4146]
# those that show an old check window that is applied, and a typed rack that is not learned
CHECKED = [*range(200), 200, 601, 725, 1378]


@pytest.mark.parametrize("follows", [False, True], ids=["calibrated", "found"])
def test_the_loop_ends_at_what_a_new_look_shows(follows):
    wrong = {}
    for seed in SEEDS:
        game = Game(seed, follows)
        problems = game.play()
        if problems:
            wrong[seed] = game.log, problems
    assert not wrong


def test_the_check_window_can_be_open_while_the_game_goes_on():
    wrong = {}
    for seed in CHECKED:
        game = Game(seed, follows=False, checks=True)
        problems = game.play()
        if problems:
            wrong[seed] = game.log, problems
    assert not wrong
