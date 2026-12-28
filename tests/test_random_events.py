"""After any events, the live loop must show what a new look at the screen would show."""

import pytest
from livegame import Game


@pytest.mark.parametrize("follows", [False, True], ids=["calibrated", "found"])
def test_the_loop_ends_at_what_a_new_look_shows(follows):
    wrong = {}
    for seed in range(300):
        game = Game(seed, follows)
        problems = game.play()
        if problems:
            wrong[seed] = game.log, problems
    assert not wrong
