"""When the later plays are ready: the search worker from a new position to its first three plays
and to its whole list.

Usage: uv run python benchmarks/bench_pages.py [--games N] [--racks N] [--out FILE]

"next position" is a position that arrives while the worker still searches the later plays of the
one before it.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path

from bench_solver import hardware, load_words, positions, stats

from tilelens.rules.board import rack_to_str
from tilelens.rules.profile import demo_profile, demo_profile_dir
from tilelens.solver.movegen import MoveGenerator
from tilelens.state.worker import ProcessSolver


def outcomes(solver, pid):
    """(seconds, result) of each answer for a position that was just submitted."""
    start = time.perf_counter()
    while True:
        for outcome in solver.poll():
            if outcome.pid == pid:
                yield time.perf_counter() - start, outcome.result
                if not getattr(outcome.result, "more", False):
                    return
        time.sleep(0.0001)


def submit(solver, pid, case):
    board, rack = case
    solver.submit(pid, board.to_rows(), rack_to_str(rack), board.stamp_list(), board.bounds)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--racks", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    profile = demo_profile("demo_garden")
    lexicon, source = load_words(None, profile.alphabet)
    gen = MoveGenerator(profile, lexicon)
    cases = positions(profile, gen, random.Random(args.seed), args.games, args.racks)
    results = {}
    with tempfile.TemporaryDirectory(prefix="tilelens-bench-") as folder:
        words = Path(folder) / "words.txt"
        words.write_text("\n".join(sorted(lexicon.words)))
        solver = ProcessSolver(demo_profile_dir() / "demo_garden.toml", words)
        if not solver.wait_ready(120):
            print(solver.fatal, file=sys.stderr)
            return 1
        for name, searches in cases.items():
            first, whole, after = [], [], []
            for n, case in enumerate(searches):
                submit(solver, f"{name} {n}", case)
                times = [t for t, _ in outcomes(solver, f"{name} {n}")]
                first.append(times[0])
                whole.append(times[-1])
            for n, case in enumerate(searches):
                submit(solver, f"{name} before {n}", searches[n - 1])
                next(outcomes(solver, f"{name} before {n}"))
                submit(solver, f"{name} after {n}", case)
                after.append(next(outcomes(solver, f"{name} after {n}"))[0])
                while solver.busy:
                    solver.poll()
                    time.sleep(0.0001)
            results[name] = {
                "first_three": stats(first),
                "whole_list": stats(whole),
                "first_three_of_the_next_position": stats(after),
            }
        solver.close()
    report = {
        "hardware": hardware(),
        "word_list": source,
        "words": len(gen.words),
        "scenarios": results,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
