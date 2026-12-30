# Performance

All numbers in this file were measured on one machine, and other hardware will give
different results. The raw JSON output lives in `benchmarks/results/`.

Hardware: Apple M5 Pro, 24 GB, macOS 26.6, Python 3.13.16.

## Solver

The paired benchmark uses Demo Garden, a 13×13 board with a seven-tile rack. It reads
`/usr/share/dict/words` at run time and keeps lowercase words of 2 to 15 letters. The
204,217 words stay on the machine. Two seeded self-play games supply the boards. Mid-game
boards have 30 to 55 tiles and dense boards have at least 70. Racks use the remaining tiles.

The table gives the median of five run medians in milliseconds. Each pair ran the same cases
on `e2e19d0` and this branch, reversing the order every other pair. The search columns time
only the solver call. [Individual samples](../benchmarks/results/pages-paired.json) include
both list lengths on each revision.

| Scenario | Cases per run | Three before | Three after | Thirty after |
| --- | ---: | ---: | ---: | ---: |
| Opening, 7 tiles | 20 | 0.82 | 0.76 | 2.19 |
| Mid-game, 7 tiles | 16 | 1.86 | 1.87 | 2.71 |
| Dense, 5 tiles + 2 blanks | 10 | 16.17 | 16.18 | 24.16 |
| Dense, 6 tiles + 1 blank | 10 | 4.54 | 4.62 | 7.00 |
| Late game, 2 to 4 tiles | 10 | 0.36 | 0.36 | 0.47 |

The one-blank search median rose in all five pairs. The search algorithm is unchanged.
The larger [December 27 run used by the README](../benchmarks/results/solver-2026-12-27.json)
and the [original run](../benchmarks/results/solver.json) retain summaries only.

An earlier comparison measured the effect of score bounds on a real board. `benchmarks/profile_solver.py` searched the same positions
with `951a013`, the last commit before the bounds, and with `929ae90`. The board is the Discord capture
in `tests/fixtures/discord`, played on by the program, with the ENABLE word list. Each cell is the median
of 30 searches.

| Position | [Before](../benchmarks/results/solver-bounds-before.json) | [After](../benchmarks/results/solver-bounds-after.json) |
| --- | ---: | ---: |
| Board as read from the screen, 2 blanks | 727 ms | 199 ms |
| Full board (160 tiles), 2 blanks | 328 ms | 245 ms |
| Full board (160 tiles), 1 blank | 73 ms | 59 ms |

Both versions found the same plays with the same scores, in the same order (`plays_sha256` in the JSON).
To repeat the comparison with the same ENABLE list, run this command with the solver from
each revision above, setting `side` to `before` and then `after`.

```bash
uv run python benchmarks/profile_solver.py real-asread-b2 real-full-b2 real-full-b1 --repeat 30 --json "benchmarks/results/solver-bounds-$side.json"
```

## Later plays

The worker sends three plays first, then searches for up to 30. Waiting for a click would
put the longer search on the path to the next page. For example, the mid-game search for 30
took 2.71 ms compared with 1.87 ms for three. Starting it in advance lets the panel enable
the arrow as soon as the list arrives.

In the [first comparison](../benchmarks/results/pages-initial.json), a queue thread sent the
first three while the worker started the second search. Four of the five scenarios had a
higher first-three median in every pair. The worker now writes the first result directly
to a pipe before starting the next search. In the [repeat](../benchmarks/results/pages-paired.json)
no scenario had a higher first-three median in every pair.

Each entry is the median of five run medians in milliseconds from submission through worker
delivery. The two comparisons have independent baseline runs. The last column includes both
searches and delivery of the final list.

| Scenario | Base | Queue | Base in repeat | Pipe | Whole list via pipe |
| --- | ---: | ---: | ---: | ---: | ---: |
| Opening | 1.12 | 1.25 | 1.11 | 1.11 | 3.76 |
| Mid-game | 2.34 | 2.54 | 2.40 | 2.34 | 5.59 |
| Dense, 2 blanks | 17.68 | 17.93 | 18.11 | 18.01 | 45.01 |
| Dense, 1 blank | 5.43 | 5.39 | 5.33 | 5.29 | 13.13 |
| Late game | 0.67 | 0.83 | 0.66 | 0.65 | 1.28 |

On macOS the result pipe wakes the UI thread for a fresh look. At 8 Hz, the median from
the end of the longer search to an enabled next arrow was 0.82 ms with the wake and
85.82 ms without it. The slowest wake took 1.03 ms in [20 pairs](../benchmarks/results/panel-delivery-pipe.json)
on one unchanged offscreen board. These times exclude display refresh.

### Reproduce the paired runs

Run each command separately on a quiet machine. The driver loads each revision from its
own source directory. The first archive predates later plays and the second still uses the queue.

```bash
base=$(mktemp -d)
queued=$(mktemp -d)
git archive e2e19d0 | tar -x -C "$base"
git archive 2ae7089 | tar -x -C "$queued"
uv run python benchmarks/bench_paired.py --base "$base" --candidate "$queued" --mode pages --out benchmarks/results/pages-initial.json
uv run python benchmarks/bench_paired.py --base "$base" --mode pages --out benchmarks/results/pages-paired.json
uv run python benchmarks/bench_paired.py --base "$base" --mode panel --out benchmarks/results/panel-paired.json
QT_QPA_PLATFORM=offscreen uv run python benchmarks/bench_delivery.py --out benchmarks/results/panel-delivery-pipe.json
```

## Correctness checks

- `tests/test_search.py` compares the complete set of legal placements and their scores
  against an independent brute-force solver. The brute-force solver enumerates every line
  segment, word and blank assignment and asks the rules module about each one. The check
  runs on 400 seeded random positions in the normal test run, and on 5,000 more with
  `pytest -m slow`. A one-off run of 20,000 slow cases also passed.
- The same positions check the order: the best three and the best 30 are the first plays of the
  brute-force list, also with equal scores, and the 30 start with the same three.
- One dense self-play board with a two-blank rack, checked against the full 204k list, also
  matched exactly: 12,372 placements.

## End to end

The [paired offscreen replay](../benchmarks/results/panel-paired.json) times the last stable
frame of a change in the synthetic game through the matching update of the panel. Each run
uses seed 3, six events and five measured changes. The controller reads frames at 10 Hz,
checks stability and starts the solver on the second equal frame. The timing depends on
when the next capture falls relative to the change.

| Pair | First version run | Base median | Branch median | Base worst | Branch worst |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Base | 265.63 ms | 264.72 ms | 309.88 ms | 341.48 ms |
| 2 | Branch | 266.02 ms | 267.56 ms | 340.01 ms | 341.90 ms |

The median fell in one pair and rose in the other. The worst sample was slower on the branch
in both pairs. These short runs do not establish a bound on latency.

The earlier 40-event runs at `929ae90` saved summaries for in-process frames
([seed 3](../benchmarks/results/e2e-inproc.json), [seed 4](../benchmarks/results/e2e-inproc-seed4.json))
and real screen capture ([seed 3](../benchmarks/results/e2e-screen.json),
[seed 4](../benchmarks/results/e2e-screen-seed4.json)). They reported no stale results.
The README uses the real-screen run with seed 3. The screen runs also checked for ghost tiles
in captured frames and found no overlay leaks.

## Letter League captures

`uv run python benchmarks/bench_real.py` reads frames from the real game and compares the result
with labels that were written by eye. The other sizes are resampled copies of the same frames.
Measured on December 28, 2026 at `929ae90`; the raw JSON is in
`benchmarks/results/real-replay.json`.

**Racks.** Six rack strips with 42 tiles, read without a calibration. Four strips come from one
game, and 12 of their tiles repeat an earlier tile in the same slot. That leaves 30 distinct
tiles.

| Size | Top letter correct | Read without a question | Printed value read | Read wrong |
| --- | ---: | ---: | ---: | ---: |
| 100% | 42 of 42 | 41 | 38 of 42 | 0 |
| 80% | 42 of 42 | 40 | 39 of 42 | 0 |
| 65% | 42 of 42 | 40 | 37 of 42 | 0 |
| 50% | 42 of 42 | 40 | 37 of 42 | 0 |

A printed value counts only if two slightly different cuts of the tile give the same number. If
they do not, TileLens keeps the value that it already has for the letter. The values that it did
not read here are on J and M tiles, and at 50% also on one P.

**Board.** One board with 18 tiles, one of them a blank. At 50%, 65%, 80%, 100%, 125% and 150%,
all 18 letters and the blank were correct, and no empty square was read as a tile. On 14 of the
tiles the game prints a number that differs from the letter's own value. All 14 were read
correctly at 100%, 125% and 150%. At 80% and below the squares are too small and none is read, see
[limits](limits.md).

The game counts these numbers when a play uses the tile again. If TileLens did not read them, its
first play would score less than the best one for 13 of the 40 racks below, by up to 14 points.

**Moves.** On that board, 40 random racks gave 120 moves. The rules module agreed with each move
and its score, and the top three were always the same as in a full enumeration.

`benchmarks/bench_discord.py` is an older check of two of these racks, and
`uv run tilelens check-screen` times the same steps on your own screen.
