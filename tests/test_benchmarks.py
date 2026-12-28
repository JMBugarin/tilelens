import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from tilelens.paths import words_dir
from tilelens.rules.lexicon import Lexicon
from tilelens.solver.movegen import MoveGenerator


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).parents[1] / "benchmarks")
    monkeypatch.delitem(sys.modules, "bench_real", raising=False)
    import bench_real

    return bench_real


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
