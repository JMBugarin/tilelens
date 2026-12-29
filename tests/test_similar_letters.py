"""G and O, or O and Q, can look nearly the same. What is known of one must not name the other."""

import copy
import dataclasses
import functools

import pytest

from tilelens.rules.profile import demo_profile
from tilelens.synth.render import COMMITTED
from tilelens.synth.scenes import random_scene
from tilelens.synth.views import ViewSpec, render_view, with_appearance
from tilelens.vision.autoread import ViewReader, calibrate_auto, guess_rack
from tilelens.vision.evaluate import truth_rack

THEMES = ["slate", "harbor", "apricot", "meadow", "ember"]


@functools.cache
def view(theme, rack, size=(960, 640), tiles=()):
    scene = random_scene(1000, theme=theme, cell=48, tentative=False, min_turn=8)
    changed = {**scene.tiles, **{sq: (ch, False, COMMITTED) for sq, ch in tiles}}
    scene = dataclasses.replace(scene, rack=list(rack), tiles=changed)
    return render_view(scene, ViewSpec(size))[0]


@functools.cache
def typed(theme, rack):
    profile = with_appearance(demo_profile("demo_garden"), theme)
    return calibrate_auto(view(theme, rack), profile, rack), profile


def new_reader(theme, first_rack):
    cal, profile = typed(theme, first_rack)
    return ViewReader(copy.deepcopy(cal), profile)


def names_rightly(tile, letter):
    return tile.uncertain or tile.letter == letter


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("named, other", ["GO", "OG", "OQ", "QO", "OD"])
def test_an_answer_for_a_rack_tile_does_not_name_a_similar_letter(theme, named, other):
    reader = new_reader(theme, "AEINRST")
    picture = view(theme, named + "AEINRT")
    reader.learn(picture, reader.read(picture), {}, {0: named})
    again = reader.read(picture).rack[0]
    assert again.letter == named and not again.uncertain
    for size in [(960, 640), (1500, 1000)]:
        assert names_rightly(reader.read(view(theme, other + "AEINRT", size)).rack[0], other)


def test_an_answer_in_a_larger_window_does_not_hide_a_letter_that_is_known_from_a_smaller_one():
    profile = with_appearance(demo_profile("demo_garden"), "apricot")
    small, large = (1200, 800), (1500, 1000)
    first = view("apricot", "CEINOGR", small)
    reader = ViewReader(calibrate_auto(first, profile, "CEINOGR"), profile)
    picture = view("apricot", "OAEINRT", large)
    reader.learn(picture, reader.read(picture), {}, {0: "O"})
    assert names_rightly(reader.read(view("apricot", "GAEINRT", large)).rack[0], "G")


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("letter", "GQD")
def test_a_letter_never_seen_is_not_taken_for_the_one_that_is_known(theme, letter):
    reader = new_reader(theme, "AEINORT")
    for size in [(960, 640), (1500, 1000)]:
        assert names_rightly(reader.read(view(theme, letter + "AEINRT", size)).rack[0], letter)


@pytest.mark.parametrize("theme", THEMES)
def test_the_first_rack_is_named_rightly_or_asked_about(theme):
    profile = with_appearance(demo_profile("demo_garden"), theme)
    for size in [(700, 470), (960, 640)]:
        for rack in ("CDGOQAE", "OGQDCST"):
            named, _ = guess_rack(view(theme, rack, size), profile)
            assert len(named) != len(rack) or all(
                got in (None, letter) for got, letter in zip(named, rack, strict=True)
            )


@pytest.mark.parametrize("theme, letter", [("ember", "G"), ("ember", "D"), ("apricot", "G")])
def test_a_played_letter_never_seen_is_not_taken_for_the_one_that_is_known(theme, letter):
    reader = new_reader(theme, "AEINORT")
    for size in [(960, 640), (1500, 1000)]:
        picture = view(theme, "AEINORT", size, (((0, 0), letter),))
        assert names_rightly(reader.read(picture).cells[0][0], letter)


@pytest.mark.parametrize("named, other", ["GO", "OG"])
def test_an_answer_for_a_square_does_not_name_another_letter_there(named, other):
    reader = new_reader("apricot", "AEGINOR")
    known, answered, changed = (
        view("apricot", "AEGINOR", tiles=((square, letter),))
        for square, letter in (((0, 5), other), ((0, 0), named), ((0, 0), other))
    )
    reader.learn(known, reader.read(known), {(0, 5): (other, False)})
    reader.learn(answered, reader.read(answered), {(0, 0): (named, False)})
    cell = reader.read(answered).cells[0][0]
    assert cell.letter == named and not cell.uncertain
    assert names_rightly(reader.read(changed).cells[0][0], other)


@pytest.mark.parametrize("seed", [201, 202, 204])
def test_a_tile_in_a_slanted_font_is_read_or_asked_about(seed):
    """No stock font has letters like these."""
    profile = with_appearance(demo_profile("demo_garden"), "ember")
    first = random_scene(1000, theme="ember", cell=40, tentative=False, min_turn=8)
    img, labels = render_view(first, ViewSpec())
    reader = ViewReader(calibrate_auto(img, profile, truth_rack(labels)), profile)
    scene = random_scene(seed, theme="ember", cell=48, tentative=False)
    img, labels = render_view(scene, ViewSpec((1500, 1000)))
    cells, visible = reader.read(img).cells, labels["view"]["visible"]
    for r, row in enumerate(labels["board"][1:-1], 1):  # panels lie over the edge of the board
        for c, tile in enumerate(row[1:-1], 1):
            assert not (tile and visible[r][c]) or cells[r][c].letter, (r, c, tile)
