# Performance

All numbers in this file were measured on one machine, and other hardware will give
different results. The raw JSON output of the runs in the tables lives in `benchmarks/results/`.
The raw output of some second runs and of some runs of older versions was not kept: the text gives
their numbers and names no file.

Hardware: Apple M5 Pro, 24 GB, macOS 26.6, Python 3.13.16.

## Solver

The [December 27 repeat](../benchmarks/results/solver-2026-12-27.json) used the command below and the same 80 mid-game cases. It measured 1.98 ms median and 5.61 ms p95. The README uses this repeat. The original run below remains the reference for the before-and-after comparisons.

`uv run python benchmarks/bench_solver.py --games 12 --racks 8`

- Profile: Demo Garden (13x13, 7-tile rack, 2 blanks).
- Word list: `/usr/share/dict/words`, restricted to lowercase entries of 2 to 15 letters,
  which leaves 204,217 words. The list is read at benchmark time and never shipped.
- Positions: boards from seeded self-play games. "Mid-game" boards have 30 to 55 tiles and
  "dense" boards have at least 70 tiles on 169 squares. Racks are drawn from the tiles not
  yet on the board.
- Every search completed (none were cancelled), so every result is exact for that list.

| Scenario | Searches | Median | p95 | Worst |
| --- | ---: | ---: | ---: | ---: |
| Opening, 7 tiles | 40 | 1.0 ms | 2.4 ms | 4.5 ms |
| Mid-game, 7 tiles | 80 | 1.9 ms | 5.7 ms | 6.5 ms |
| Dense, 5 tiles + 2 blanks | 80 | 14.9 ms | 113.1 ms | 138.8 ms |
| Dense, 6 tiles + 1 blank | 80 | 5.7 ms | 26.8 ms | 39.3 ms |
| Late game, 2 to 4 tiles | 80 | 0.3 ms | 0.5 ms | 0.7 ms |

| One-time cost | Measured |
| --- | ---: |
| Word graph build (204k words, 103,315 nodes) | 0.58 s |
| Cached graph load | 0.05 s |
| Peak memory of the benchmark process | 179 MB |

Measured on November 18, 2026 at `3716a3c`, on AC power. That commit added score bounds to
the standard anchor, cross-check and left-part pruning. The mid-game median went from 2.2 to
1.9 ms. The slowest dense boards got slower: with two blanks, p95 went from 95 to 113 ms.
The search has its own process, so a slow one doesn't hold up the capture loop.

A separate [paired benchmark](../benchmarks/results/pages-paired.json) used two seeded games
and reversed the order of `e2e19d0` and this branch on alternate runs. Each row counts the
searches per revision and list length across five runs. The three timing columns give the
median solver call in milliseconds for three plays before the change, three plays after it
and 30 plays after it.

| Solver scenario | Searches | Three before | Three after | Thirty after |
| --- | ---: | ---: | ---: | ---: |
| Opening, 7 tiles | 100 | 0.84 | 0.76 | 2.19 |
| Mid-game, 7 tiles | 80 | 1.85 | 1.86 | 2.73 |
| Dense, 5 tiles + 2 blanks | 50 | 16.10 | 15.90 | 23.97 |
| Dense, 1 blank | 50 | 4.48 | 4.61 | 6.96 |
| Late game, 2-4 tiles | 50 | 0.36 | 0.36 | 0.46 |

The one-blank search median rose in all five pairs. The search algorithm is unchanged.

On a real board the score bounds save more. `benchmarks/profile_solver.py` searched the same positions
with `951a013`, the last commit before the bounds, and with `929ae90`. The board is the Discord capture
in `tests/fixtures/discord`, played on by the program, with the ENABLE word list. Each cell is the median
of 30 searches.

| Position | [Before](../benchmarks/results/solver-bounds-before.json) | [After](../benchmarks/results/solver-bounds-after.json) |
| --- | ---: | ---: |
| Board as read from the screen, 2 blanks | 727 ms | 199 ms |
| Full board (160 tiles), 2 blanks | 328 ms | 245 ms |
| Full board (160 tiles), 1 blank | 73 ms | 59 ms |

Both versions found the same plays with the same scores, in the same order (`plays_sha256` in the JSON).
Measured on December 28, 2026. A second pair of runs gave 792 and 206 ms for the first row.

## Later plays

The panel shows three plays, and its arrows lead to the plays up to number 30. There were two ways
to find them:

- **A second search right after the first one.** The worker sends the best three plays and then
  searches again for the best 30.
- **A search when the player asks.** The player then waits for that search after the click.

Both are fast enough for the median. TileLens uses the second search, because the later plays are
then ready before a click, also on a slow board. One search for 30 plays in place of both would
make the first three slower. The mid-game median was 2.73 ms for 30 plays and 1.86 ms for three.

The tables below pool individual samples from five pairs by scenario and revision, in
milliseconds. For sorted samples indexed from zero, p95 uses the index nearest to
0.95 × (sample count − 1), rounding ties to even. Worst is the largest sample.

The [first three columns of times](../benchmarks/results/pages-paired.json) measure the
search for 30 alone as an estimate of the wait after a click. The last three measure
submission through delivery of the whole list by the worker, including both searches
when there are three plays to extend.

| Later plays scenario | On demand median | p95 | Worst | List ready median | p95 | Worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Opening, 7 tiles | 2.19 | 3.88 | 5.79 | 3.70 | 6.66 | 8.62 |
| Mid-game, 7 tiles | 2.73 | 8.63 | 8.94 | 5.54 | 18.35 | 19.04 |
| Dense, 5 tiles + 2 blanks | 23.97 | 62.53 | 65.43 | 44.78 | 136.00 | 137.22 |
| Dense, 1 blank | 6.96 | 33.70 | 35.79 | 13.14 | 72.79 | 73.95 |
| Late game, 2-4 tiles | 0.46 | 1.27 | 1.29 | 1.21 | 2.67 | 2.69 |

The search for three plays itself did not change. The next table measures submission
through the first worker response on [the base and the branch](../benchmarks/results/pages-paired.json).
The pooled median rose by 0.07 ms on dense boards with one blank and fell in the other four cases.

| First three scenario | Base median | p95 | Worst | Pipe median | p95 | Worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Opening, 7 tiles | 1.13 | 2.27 | 3.34 | 1.09 | 2.20 | 3.27 |
| Mid-game, 7 tiles | 2.41 | 8.49 | 8.77 | 2.38 | 8.19 | 8.55 |
| Dense, 5 tiles + 2 blanks | 18.14 | 66.42 | 67.56 | 17.86 | 66.59 | 67.51 |
| Dense, 1 blank | 5.26 | 34.61 | 34.92 | 5.33 | 34.78 | 35.66 |
| Late game, 2-4 tiles | 0.60 | 1.06 | 1.09 | 0.59 | 1.05 | 1.07 |

The [next-position runs](../benchmarks/results/pages-next.json) submit a new position as soon as
the worker returns the first three plays for a dense board with two blanks. Both groups
time the new submission through its first response. The base has finished the previous job,
while the branch must cancel any remaining work on the longer list. The largest median
increase was 2.20 ms for mid-game positions.

| Next position | Base median | p95 | Worst | Pipe median | p95 | Worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Opening, 7 tiles | 1.06 | 2.14 | 3.26 | 2.69 | 4.53 | 6.08 |
| Mid-game, 7 tiles | 2.32 | 8.12 | 8.29 | 4.52 | 9.14 | 9.52 |
| Dense, 5 tiles + 2 blanks | 17.37 | 65.10 | 65.75 | 17.97 | 66.60 | 68.22 |
| Dense, 1 blank | 5.12 | 34.54 | 35.95 | 6.28 | 36.03 | 36.66 |
| Late game, 2-4 tiles | 0.73 | 1.06 | 1.09 | 2.20 | 3.46 | 3.51 |

In the [first comparison](../benchmarks/results/pages-initial.json), a queue thread sent the
first three while the worker started the second search. Four of the five scenarios had a
higher first-three median in every pair. The worker now writes the first result directly
to a pipe before starting the next search. In the [repeat](../benchmarks/results/pages-paired.json)
no scenario had a higher first-three median in every pair.

The first four columns give pooled medians from submission to the first three plays for
each comparison and its own baseline. The last gives the pooled median to the full list
using the pipe.

| Delivery scenario | Base | Queue | Base in repeat | Pipe | Whole list via pipe |
| --- | ---: | ---: | ---: | ---: | ---: |
| Opening, 7 tiles | 1.12 | 1.26 | 1.13 | 1.09 | 3.70 |
| Mid-game, 7 tiles | 2.32 | 2.58 | 2.41 | 2.38 | 5.54 |
| Dense, 5 tiles + 2 blanks | 17.69 | 17.84 | 18.14 | 17.86 | 44.78 |
| Dense, 1 blank | 5.27 | 5.35 | 5.26 | 5.33 | 13.14 |
| Late game, 2-4 tiles | 0.66 | 0.83 | 0.60 | 0.59 | 1.21 |

On macOS the result pipe wakes the UI thread for a fresh look. At 8 Hz, the median from
the end of the longer search to an enabled next arrow was 0.82 ms with the wake and
85.82 ms without it. The slowest wake took 1.03 ms in [20 pairs](../benchmarks/results/panel-delivery-pipe.json)
on one unchanged offscreen board. These times exclude display refresh.

The wake needs the first three plays on show. The search starts one frame before a position is
confirmed, so on a fast board the longer list is often ready first. It then waits for the look
that confirms the position, at most one interval of the loop (125 ms at 8 Hz) and that look.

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
uv run python benchmarks/bench_paired.py --base "$base" --mode next --out benchmarks/results/pages-next.json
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
  matched exactly: 12,372 placements, found in 80 ms by the search and in 7.3 s by brute
  force.

## End to end

```bash
QT_QPA_PLATFORM=offscreen uv run python benchmarks/bench_e2e.py --mode inproc --events 40 --seed 3
uv run python benchmarks/bench_e2e.py --mode screen --events 40 --seed 3
```

This measures the time from a stable change in the fake game window (the last animation frame
drawn) to the matching result being published to the panel. The full app runs in one process:
the live controller at 10 Hz, the recognizer, the solver worker process, the overlay and the
panel. In in-process mode frames come straight from the fake game window; in screen mode they come
from real screen capture.

Measured on December 28, 2026 at `929ae90`. Each run has 40 game events. The seed sets the
moves.

| Mode | Seed | Position changes | Median | p95 | Worst | Stale results shown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| in-process frames | 3 | 20 | 255 ms | 295 ms | 342 ms | 0 |
| in-process frames | 4 | 23 | 172 ms | 268 ms | 268 ms | 0 |
| real screen capture | 3 | 20 | 252 ms | 294 ms | 388 ms | 0 |
| real screen capture | 4 | 23 | 197 ms | 288 ms | 302 ms | 0 |

Every change got its result. The README uses the real-screen run with seed 3, the slower of the
two. With the same seed, the run of October 20 measured 572 ms median, 619 ms p95 and 680 ms
worst.

- Most of the time is spent waiting on purpose. A position must look the same on three
  consecutive frames at 10 Hz before it is trusted: 200 ms from the first of them to the third,
  and up to 100 ms until the first. That last part depends on how far apart the timers of the
  game window and of the loop start, which is different in each run. So two runs with the same
  seed can differ by some tens of milliseconds. An opponent's move fades in, and its tiles read
  the same before the last animation frame. The count starts earlier then, so these changes can
  take less than 200 ms.
- Reading takes 18 to 25 ms per frame ([vision](vision.md#measured-accuracy)) and the search takes a
  few ms on the demo list. The search starts on the second equal frame, so its result is usually
  ready at the third.
- In the slowest change of seed 3, a rack tile is unclear. The benchmark answers the question
  the way a player would, and the time includes the answer.
- An earlier run of this seed on the real screen ran while other programs used the processor. One of
  its 20 changes took 1,561 ms ([raw JSON](../benchmarks/results/e2e-screen-busy.json)). The run in
  the table did not show it again, and the cause is not known.
- The real-screen rows (`--mode screen`) are the full app, including real screen capture of the
  fake game window and the overlay drawing ghost tiles on screen. The two runs sampled the
  ghost-tile squares in 280 captures, and the largest mean difference from the game's own frame
  was 5.2, which is animation noise; a captured ghost tile differs by tens. The overlay was
  never captured.
- After two quiet seconds the loop looks four times a second instead of ten, so the first move
  after a pause can take up to 0.15 s longer. This benchmark does not measure that case.
- Hardware and versions: Apple M5 Pro, 24 GB, macOS 26.6, Python 3.13.16, PySide6 6.12.0,
  OpenCV 5.0.0.93, NumPy 2.5.4, mss 10.2.0. The raw JSON is in
  `benchmarks/results/e2e-inproc.json` and `benchmarks/results/e2e-screen.json` (seed 3), and in
  `e2e-inproc-seed4.json` and `e2e-screen-seed4.json` beside them.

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

**Time.** At 100% (1856x1228 pixels), the first read, which finds the board, took 0.22 s. Later
reads of the same frame took 5 ms (median of 15). A rack strip took 8 to 9 ms.

`benchmarks/bench_discord.py` is an older check of two of these racks, and
`uv run tilelens check-screen` times the same steps on your own screen.
