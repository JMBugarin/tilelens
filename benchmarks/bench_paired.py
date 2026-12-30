"""Run the same cases in fresh interpreters, alternating which revision goes first."""

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from bench_pages import outcomes, submit
from bench_solver import hardware, load_words, positions, stats

from tilelens.rules.profile import demo_profile, demo_profile_dir
from tilelens.solver.movegen import MoveGenerator
from tilelens.state.worker import ProcessSolver

ROOT = Path(__file__).resolve().parents[1]


def samples(times):
    return {**stats(times), "samples_ms": [t * 1000 for t in times]}


def next_position(solver, searches, previous):
    times = []
    for i, case in enumerate(searches):
        submit(solver, "previous", previous[(i - 1) % len(previous)])
        _, first = next(outcomes(solver, "previous"))
        assert getattr(first, "more", True)
        start = time.perf_counter()
        submit(solver, "next", case)
        answers = [time.perf_counter() - start for _, _ in outcomes(solver, "next")]
        times.append(answers[0])
    return samples(times)


def pages(folder, interrupt):
    profile = demo_profile("demo_garden")
    lexicon, _ = load_words(None, profile.alphabet)
    gen = MoveGenerator(profile, lexicon)
    cases = positions(profile, gen, random.Random(7), games=2, racks=4)
    words = folder / "words.txt"
    words.write_text("\n".join(sorted(lexicon.words)))
    solver = ProcessSolver(demo_profile_dir() / "demo_garden.toml", words)
    results = {}
    try:
        assert solver.wait_ready(30), solver.fatal
        for name, searches in cases.items():
            if interrupt:
                previous = cases["dense, 5 tiles + 2 blanks"]
                results[name] = {"next_position": next_position(solver, searches, previous)}
                continue
            first, whole, short, long = [], [], [], []
            for i, case in enumerate(searches):
                for k, times in [(3, short), (30, long)]:
                    start = time.perf_counter()
                    result = gen.solve(*case, top_k=k)
                    times.append(time.perf_counter() - start)
                    assert result.complete
                pid = f"{name} {i}"
                start = time.perf_counter()
                submit(solver, pid, case)
                answers = [(time.perf_counter() - start, res) for _, res in outcomes(solver, pid)]
                assert answers[0][1].moves[:3] == result.moves[:3]
                first.append(answers[0][0])
                whole.append(answers[-1][0])
            results[name] = dict(
                search_three=samples(short),
                search_thirty=samples(long),
                first_three=samples(first),
                whole_list=samples(whole),
            )
    finally:
        solver.close()
    return results


def panel():
    from tilelens.ui.e2e import run

    report = run("inproc", events=6, seed=3, timeout=32)
    assert report.events == 6 and not report.stale_published and not report.unresolved, report
    return {"seed 3": {"board_to_panel": samples([x / 1000 for x in report.latencies_ms])}}


def measure(root, mode):
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(
            os.environ,
            QT_QPA_PLATFORM="offscreen",
            TILELENS_HOME=tmp,
            PYTHONPATH=os.pathsep.join([str(root / "src"), os.getenv("PYTHONPATH", "")]),
        )
        out = Path(tmp) / "samples.json"
        subprocess.run(
            [sys.executable, __file__, "--single", str(root), "--mode", mode, "--out", str(out)],
            check=True,
            env=env,
        )
        return json.loads(out.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path)
    parser.add_argument("--candidate", type=Path, default=ROOT)
    parser.add_argument("--mode", choices=["pages", "panel", "next"], required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--single", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.single:
        import tilelens.state.worker as worker

        assert Path(worker.__file__).resolve().is_relative_to(args.single.resolve())
        data = panel() if args.mode == "panel" else pages(args.out.parent, args.mode == "next")
    else:
        if not args.base:
            parser.error("--base requires the archive of e2e19d0")
        pairs = []
        for i in range(2 if args.mode == "panel" else 5):
            order = [("before", args.base), ("after", args.candidate)]
            if i % 2:
                order.reverse()
            pair = {key: measure(root, args.mode) for key, root in order}
            pairs.append(pair)
            for name, before in pair["before"].items():
                after = pair["after"][name]
                print(
                    i + 1,
                    name,
                    [(k, v["median_ms"], after[k]["median_ms"]) for k, v in before.items()],
                )
        data = {"base": "e2e19d0", "hardware": hardware(), "pairs": pairs}
    args.out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
