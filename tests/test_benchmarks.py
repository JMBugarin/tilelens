import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from tilelens.paths import words_dir
from tilelens.rules.lexicon import Lexicon
from tilelens.solver.movegen import MoveGenerator
from tilelens.vision.evaluate import score_reading
from tilelens.vision.grid import Grid
from tilelens.vision.recognizer import COMMITTED, CellRead, RackRead, Reading


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).parents[1] / "benchmarks")
    monkeypatch.delitem(sys.modules, "bench_real", raising=False)
    import bench_real

    return bench_real


@pytest.fixture
def boards(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).parents[1] / "benchmarks")
    monkeypatch.delitem(sys.modules, "bench_vision", raising=False)
    import bench_vision

    return bench_vision


@pytest.fixture
def placing(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).parents[1] / "benchmarks")
    monkeypatch.delitem(sys.modules, "bench_placing", raising=False)
    import bench_placing

    return bench_placing


class OtherPlaces(MoveGenerator):
    """Finds the best scores, but between plays with equal scores it takes the last ones."""

    def solve(self, board, rack, top_k=3, should_stop=None):
        found = super().solve(board, rack, top_k, should_stop)
        every = self.all_moves(board, rack)
        last = sorted(every, key=lambda tiles: (every[tiles], tiles), reverse=True)[:top_k]
        return replace(found, moves=[self._make_move(board, t, every[t]) for t in last])


def test_the_replay_reads_the_word_list_of_the_data_folder(replay):
    assert replay.WORD_FILES[0] == words_dir() / "enable1.txt"


def test_the_replay_compares_the_placements(replay, monkeypatch):
    case = next(c for c in json.loads(replay.CASES.read_text())["cases"] if c["kind"] == "board")
    text = "FACIA DENIED UNROUGH ID TO ON NO AT TA TEN NET ONE EON TIN NIT ION TIE HEN HAT HOT DEN"
    words = Lexicon.from_words(text.split())
    monkeypatch.setattr(replay, "load_lexicon", lambda profile: words)
    monkeypatch.setattr(replay, "word_file", lambda: Path("words.txt"))
    monkeypatch.setattr(replay, "draw_rack", lambda rng: Counter("ATNOAEI"))
    good = replay.run_moves(case, 1, 1)
    assert good["moves_checked"] == 3 and good["top3_differs_from_full_enumeration"] == 0
    assert good["word_list"] == "words.txt"
    monkeypatch.setattr(replay, "MoveGenerator", OtherPlaces)
    other = replay.run_moves(case, 1, 1)
    assert not other["illegal"] and not other["score_disagrees_with_rules_module"]
    assert other["top3_differs_from_full_enumeration"] == 1


@pytest.mark.parametrize("board,rack,counted", [(1, 0, 1), (1, 1, 0), (0, 1, 0), (0, 0, 0)])
def test_positions_with_a_doubt_on_the_board_only_are_counted(board, rack, counted):
    cells = [[CellRead("A", False, COMMITTED, bool(board)), CellRead()]]
    tiles = [RackRead("B", False, bool(rack))]
    truth = {"letter": "A", "blank": False, "state": COMMITTED}
    labels = {"board": [[truth, None]], "rack": [{"letter": "B", "blank": False}]}
    score = score_reading(Reading(cells, tiles, Grid(0, 0, 10, 10, 1, 2), True, 0.0), labels)
    assert score.positions_flagged_only_on_board == counted
    assert score.summary()["positions_flagged_only_on_board"] == counted


@pytest.mark.parametrize("truth", ["right", "wrong"])
def test_a_wrong_rack_letter_without_a_question_is_counted(boards, monkeypatch, truth):
    if truth == "wrong":
        monkeypatch.setattr(boards, "tile_at", lambda labels, rect: "no letter")
    n = boards.run_racks("meadow", 2)
    sure = n["tiles"] - n["asked_about"]
    assert sure > 0
    assert n["wrong_without_a_question"] == (sure if truth == "wrong" else 0)


def test_more_calibration_screens_leave_fewer_letters_unseen(boards):
    few = boards.run("paper", 6, 36, False, screens=1)
    more = boards.run("paper", 6, 36, False, screens=8)
    for n in (few, more):
        seen = n["rack_letters_seen_only_on_the_board"]
        assert seen["wrong_without_a_question"] == 0
        assert seen["asked_about"] <= seen["tiles"] <= n["rack_tiles"]
    assert more["rack_flagged_pct"] < few["rack_flagged_pct"]


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_the_replay_counts_the_rack_numbers_that_the_app_accepts(replay, monkeypatch, scale):
    racks = [c for c in json.loads(replay.CASES.read_text())["cases"] if c["kind"] == "rack"]
    for case in racks:
        (n,) = replay.run_rack(case, [scale])["results"]
        assert n["letters_correct"] == n["tiles_found"] == n["tiles_labelled"]
        assert 0 < n["values_correct"] <= n["tiles_found"] and n["values_wrong"] == 0
    monkeypatch.setattr(replay, "sure_value", lambda img, rect, limit: 99)
    (n,) = replay.run_rack(racks[0], [scale])["results"]
    assert n["values_correct"] == 0 and n["values_wrong"] == n["tiles_found"]


def test_a_tile_in_view_counts_if_the_reader_calls_its_square_unseen(boards, monkeypatch):
    whole = boards.run_views("meadow", 2)

    class Narrow(boards.ViewReader):
        def read(self, frame):
            reading = super().read(frame)
            squares = [
                (row, c) for row in reading.cells for c, cell in enumerate(row) if cell.letter
            ]
            for row, c in squares[:1]:
                row[c] = CellRead(state=boards.UNSEEN)
            return reading

    monkeypatch.setattr(boards, "ViewReader", Narrow)
    narrow = boards.run_views("meadow", 2)
    views = 2 - whole["views_not_found"] - whole["views_without_a_position"]
    assert views > 0 and narrow["tiles"] == whole["tiles"]
    assert narrow["tiles_in_view_not_read"] == whole["tiles_in_view_not_read"] + views


@pytest.mark.gui
def test_the_placing_benchmark_starts_each_play_at_its_time(placing, monkeypatch):
    began = []
    monkeypatch.setattr(placing, "PREMIUMS", ())
    monkeypatch.setattr(placing, "check", lambda p, move: began.append(p.now) or 0.0)
    plays = placing.plays_on("apricot", 36, 5, 2000.5)
    assert plays and len(began) == len(plays)
    assert all(2000.5 < at < 2010 for at in began)
    assert {kind for _, _, kinds, *_ in plays for kind in kinds} >= {"across", "down"}
    assert not any(wrong for *_, wrong in plays)


@pytest.mark.parametrize(
    "name,metrics",
    [
        ("pages-next", {"next_position"}),
        ("pages-initial", {"search_three", "search_thirty", "first_three", "whole_list"}),
        ("pages-paired", {"search_three", "search_thirty", "first_three", "whole_list"}),
        ("panel-paired", {"board_to_panel"}),
    ],
)
def test_published_pairs_keep_the_samples_for_both_versions(name, metrics):
    from statistics import median

    path = Path(__file__).parents[1] / "benchmarks" / "results" / f"{name}.json"
    report = json.loads(path.read_text())
    assert report["base"] == "e2e19d0"
    assert len(report["pairs"]) == (5 if name.startswith("pages-") else 2)
    for pair in report["pairs"]:
        assert pair["before"].keys() == pair["after"].keys()
        for scenario, before in pair["before"].items():
            after = pair["after"][scenario]
            assert before.keys() == after.keys() == metrics
            for metric in metrics:
                assert len(before[metric]["samples_ms"]) == len(after[metric]["samples_ms"])
                for result in (before[metric], after[metric]):
                    samples = result["samples_ms"]
                    assert min(samples) > 0 and len(samples) == result["n"]
                    assert round(median(samples), 2) == result["median_ms"]


def test_performance_tables_match_the_paired_samples():
    import re
    from statistics import median

    root = Path(__file__).parents[1]
    doc = (root / "docs/performance.md").read_text()
    results = root / "benchmarks/results"
    for name in re.findall(r"\]\(\.\./benchmarks/results/([^)]+)\)", doc):
        assert (results / name).is_file()

    def pairs(name):
        return json.loads((results / f"{name}.json").read_text())["pairs"]

    def summary(values):
        ordered = sorted(values)
        return [median(values), ordered[round(0.95 * (len(values) - 1))], max(values)]

    def rows(header):
        table = doc.split(f"| {header} |", 1)[1].split("\n\n", 1)[0]
        return [
            [cell.strip() for cell in row.strip("|").split("|")] for row in table.splitlines()[2:]
        ]

    def times(values):
        return [f"{value:.2f}" for value in values]

    pages = pairs("pages-paired")
    initial = pairs("pages-initial")
    following = pairs("pages-next")
    solver = []
    later = []
    worker = []
    comparison = []
    interrupted = []
    for name in pages[0]["before"]:

        def pooled(data, side, metric, scenario=name):
            return [value for pair in data for value in pair[side][scenario][metric]["samples_ms"]]

        short = pooled(pages, "after", "search_three")
        long = pooled(pages, "after", "search_thirty")
        first = pooled(pages, "after", "first_three")
        base = pooled(pages, "before", "first_three")
        whole = pooled(pages, "after", "whole_list")
        label = name.capitalize()
        solver.append(
            [
                label,
                str(len(short)),
                *times(
                    [median(pooled(pages, "before", "search_three")), median(short), median(long)]
                ),
            ]
        )
        later.append([label, *times(summary(long) + summary(whole))])
        worker.append([label, *times(summary(base) + summary(first))])
        interrupted.append(
            [
                label,
                *times(
                    summary(pooled(following, "before", "next_position"))
                    + summary(pooled(following, "after", "next_position"))
                ),
            ]
        )
        comparison.append(
            [
                label,
                *times(
                    [
                        median(pooled(initial, "before", "first_three")),
                        median(pooled(initial, "after", "first_three")),
                        median(base),
                        median(first),
                        median(whole),
                    ]
                ),
            ]
        )
    assert rows("Solver scenario") == solver
    assert rows("Later plays scenario") == later
    assert rows("First three scenario") == worker
    assert rows("Next position") == interrupted
    assert rows("Delivery scenario") == comparison
    expected = []
    for i, pair in enumerate(pairs("panel-paired"), 1):
        samples = [
            pair[side]["seed 3"]["board_to_panel"]["samples_ms"] for side in ("before", "after")
        ]
        expected.append(
            [
                str(i),
                "Base" if next(iter(pair)) == "before" else "Branch",
                *[f"{stat(s):.2f} ms" for stat in (median, max) for s in samples],
            ]
        )
    assert rows("Pair") == expected
