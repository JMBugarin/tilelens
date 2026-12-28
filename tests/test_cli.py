import random

import pytest

from tilelens.app import main
from tilelens.rules.board import Board
from tilelens.rules.legality import check_placement
from tilelens.rules.lexicon import Lexicon, WordListError, lexicon_for
from tilelens.rules.profile import demo_profile, demo_profile_dir
from tilelens.solver.movegen import MoveGenerator
from tilelens.solver.selfplay import full_bag, play_game


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("TILELENS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TILELENS_CACHE", str(tmp_path / "cache"))


def test_solve_cli(tmp_path, capsys):
    board = tmp_path / "board.txt"
    board.write_text("\n".join(["........."] * 9))
    profile = demo_profile_dir() / "demo_pocket.toml"
    assert main(["solve", "--profile", str(profile), "--board", str(board), "--rack", "TONES"]) == 0
    out = capsys.readouterr().out
    assert "1. " in out and "highest scoring" in out and "searched in" in out


def test_solve_cli_errors(tmp_path, capsys):
    board = tmp_path / "board.txt"
    board.write_text("...\n...\n")
    profile = demo_profile_dir() / "demo_pocket.toml"
    assert main(["solve", "--profile", str(profile), "--board", str(board), "--rack", "A"]) == 1
    assert "does not match" in capsys.readouterr().err
    args = ["solve", "--profile", str(profile), "--board", str(board), "--rack", "A"]
    assert main([*args, "--words", str(tmp_path / "missing.txt")]) == 1


@pytest.mark.parametrize("top", ["0", "-1", "x"])
def test_solve_rejects_a_non_positive_top(tmp_path, capsys, top):
    board = tmp_path / "board.txt"
    board.write_text("\n".join(["........."] * 9))
    profile = demo_profile_dir() / "demo_pocket.toml"
    args = ["solve", "--profile", str(profile), "--board", str(board), "--rack", "A", "--top", top]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert "--top" in capsys.readouterr().err


def test_import_words(tmp_path, capsys):
    src = tmp_path / "My List!.txt"
    src.write_text("cat\nCATS\n# note\nñu\nx\n")
    profile = demo_profile_dir() / "demo_pocket.toml"
    assert main(["import-words", str(src), "--profile", str(profile)]) == 0
    out = capsys.readouterr().out
    assert "imported 2 words (2 skipped)" in out
    dest = tmp_path / "home" / "words" / "My-List.txt"
    assert dest.read_text() == "CAT\nCATS\n"
    assert list((tmp_path / "cache").glob("dawg-*.npz"))
    assert main(["import-words", str(tmp_path / "nope.txt")]) == 1


@pytest.mark.parametrize("manifest", ["[1, 2]", '{"edition": "x"}'])
def test_words_status_survives_a_malformed_manifest(tmp_path, capsys, manifest):
    words = tmp_path / "w.txt"
    words.write_text("CAT\nCATS\n")
    words.with_suffix(".manifest.json").write_text(manifest)
    base = (demo_profile_dir() / "demo_pocket.toml").read_text()
    profile = tmp_path / "p.toml"
    profile.write_text(base.replace("demo_words.txt", str(words).replace("\\", "/")))
    assert main(["words", "--profile", str(profile), "status"]) == 0
    assert "words in use" in capsys.readouterr().out


def test_lexicon_for_requires_a_list():
    p = demo_profile()
    assert len(lexicon_for(p)) > 1000
    from dataclasses import replace

    with pytest.raises(WordListError, match="no word list"):
        lexicon_for(replace(p, word_list=None))


def test_self_play_produces_legal_turns():
    p = demo_profile("demo_pocket")
    lexicon = Lexicon.load(p.word_list, p.alphabet)
    gen = MoveGenerator(p, lexicon)
    turns = play_game(p, gen, random.Random(1), max_turns=8)
    assert turns
    board = Board(p.width, p.height)
    for t in turns:
        assert t.board == board
        check_placement(board, t.rack, t.played, p, lexicon)
        board = board.with_tiles(t.played)
    assert len(full_bag(p)) == sum(p.distribution.values()) + p.blanks


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        "null",
        "{}",
        '{"profile_fingerprint": "x", "image_size": null}',
        "not json",
    ],
)
def test_read_reports_a_damaged_calibration(tmp_path, capsys, text):
    cal = tmp_path / "cal.json"
    cal.write_text(text)
    image = tmp_path / "shot.png"
    image.write_bytes(b"")
    profile = demo_profile_dir() / "demo_garden.toml"
    args = ["read", "--profile", str(profile), "--calibration", str(cal), "--image", str(image)]
    assert main(args) == 1
    assert "error:" in capsys.readouterr().err


def test_check_screen_reports_an_unreadable_profile(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    bad = tmp_path / "bad.toml"
    bad.write_text("this is [not toml")
    image = tmp_path / "shot.png"
    image.write_bytes(b"")
    assert main(["check-screen", "--profile", str(bad), "--image", str(image)]) == 1
    assert "error:" in capsys.readouterr().err


def test_calibrate_reports_an_unwritable_output(tmp_path, capsys):
    import cv2

    from tilelens.synth.render import render
    from tilelens.synth.scenes import random_scene
    from tilelens.vision.evaluate import hint_from, truth_rack, truth_rows

    img, labels = render(random_scene(1000, theme="meadow", cell=36))
    image = tmp_path / "shot.png"
    cv2.imwrite(str(image), img)
    board = tmp_path / "board.txt"
    board.write_text("\n".join(truth_rows(labels)))
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a directory")
    args = [
        "calibrate",
        "--profile", str(demo_profile_dir() / "demo_garden.toml"),
        "--image", str(image),
        "--board", str(board),
        "--rack", truth_rack(labels),
        "--rect", ",".join(str(v) for v in hint_from(labels)),
        "--out", str(blocker / "cal.json"),
    ]  # fmt: skip
    assert main(args) == 1
    assert "error:" in capsys.readouterr().err


def test_frozen_doctor_reads_qt_version_without_wheel_metadata(monkeypatch):
    from importlib import metadata

    import PySide6

    from tilelens import app

    version = metadata.version

    def without_qt(name):
        if name == "pyside6-essentials":
            raise metadata.PackageNotFoundError(name)
        return version(name)

    monkeypatch.setattr(metadata, "version", without_qt)
    assert app.versions()["pyside6-essentials"] == "missing"
    monkeypatch.setattr(app, "__compiled__", True, raising=False)
    assert app.versions()["pyside6-essentials"] == PySide6.__version__
