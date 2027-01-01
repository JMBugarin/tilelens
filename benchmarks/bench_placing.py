"""If each play ends with its tiles on the right squares, and how long that takes, in the test game
that moves like Letter League.

Usage: uv run python benchmarks/bench_placing.py [--start SECONDS ...] [--out FILE]

The whole app runs on a simulated clock. Each look at the game costs 40 ms on it, so the times do
not depend on the computer. They are not times from the real game. Every play runs once for each
`--start`, the clock at the first look: the effects of the game then show other things at each
moment.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import tempfile
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tests")]
import conftest  # noqa: E402, F401  # a home of its own, and no real mouse
from bench_solver import stats  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from test_place_lively import (  # noqa: E402
    RACKS,
    READ,
    Round,
    across,
    blank,
    check,
    down,
    premium,
    whole_rack,
)

LOOKS = [("apricot", 36), ("apricot", 60), ("meadow", 36), ("meadow", 44)]
PREMIUMS = ("triple_word", "double_word", "triple_letter", "double_letter")


def plays_on(theme: str, cell: int, seed: int, start: float):
    """(word, tiles, kinds, seconds from the click, seconds for each tile, what went wrong)."""
    app = QApplication.instance() or QApplication([])
    done = []
    with tempfile.TemporaryDirectory(prefix="tilelens-bench-") as folder:
        for rack in ("AEIRT?S", RACKS[seed]):

            def begin(rack=rack):
                return Round(
                    Path(folder), theme=theme, cell=cell, seed=seed, rack=rack, start=start
                )

            first = begin()
            kinds = {"across": across, "down": down, "blank": blank, "whole_rack": whole_rack}
            kinds |= {name: premium(first.game.profile, name) for name in PREMIUMS}
            plays = first.some(*kinds.values())
            first.close()
            for move in plays:
                p, at = begin(), []
                press = p.hand.press
                p.hand.press = lambda to, p=p, at=at, press=press: (at.append(p.now), press(to))
                took, wrong = 0.0, ""
                try:
                    took = check(p, move)
                except AssertionError as exc:
                    wrong = str(exc).splitlines()[0]
                at.append(p.now)
                each = [b - a for a, b in pairwise(at)]
                shown = [name for name, has in kinds.items() if has(move)]
                done.append((move.word, len(move.tiles), shown, took, each, wrong))
                p.close()
                app.processEvents()
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, nargs="+", default=[1000.0, 1000.37])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    jobs = [(*look, seed, start) for start in args.start for look in LOOKS for seed in RACKS]
    with multiprocessing.Pool(3) as pool:
        plays = [
            (f"{theme} {cell}, board {seed}, start {start:g}", *play)
            for (theme, cell, seed, start), found in zip(
                jobs, pool.starmap(plays_on, jobs, chunksize=1), strict=True
            )
            for play in found
        ]
    clicks, tiles = defaultdict(list), []
    for _, _, count, _, took, each, wrong in plays:
        if not wrong:
            clicks[count].append(took)
            tiles += each
    report = {
        "game": "synth/lively.py, simulated clock",
        "one_look_ms": READ * 1000,
        "starts": args.start,
        "plays": len(plays),
        "plays_of_each_kind": dict(Counter(kind for play in plays for kind in play[3])),
        "ended_wrong": [f"{where}: {word}: {wrong}" for where, word, *_, wrong in plays if wrong],
        "one_tile": stats(tiles),
        "click_to_end_by_tiles": {count: stats(clicks[count]) for count in sorted(clicks)},
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
    return 1 if report["ended_wrong"] else 0


if __name__ == "__main__":
    sys.exit(main())
