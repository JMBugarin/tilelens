# Performance

All numbers in this file were measured on one machine, and other hardware will give
different results. The raw JSON output lives in `benchmarks/results/`.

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
make the first three slower: 3.6 ms in place of 2.1 ms for the mid-game median.

| Scenario | Search when asked: median | p95 | Worst | Second search, list ready: median | p95 | Worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Opening, 7 tiles | 2.7 ms | 4.8 ms | 8.4 ms | 4.7 ms | 7.1 ms | 8.6 ms |
| Mid-game, 7 tiles | 3.6 ms | 9.5 ms | 12.2 ms | 5.7 ms | 13.6 ms | 16.6 ms |
| Dense, 5 tiles + 2 blanks | 20.4 ms | 142.9 ms | 188.5 ms | 49.1 ms | 167.0 ms | 197.5 ms |
| Dense, 6 tiles + 1 blank | 9.1 ms | 39.1 ms | 48.3 ms | 16.4 ms | 46.0 ms | 57.1 ms |
| Late game, 2 to 4 tiles | 0.5 ms | 1.4 ms | 1.9 ms | 1.3 ms | 2.3 ms | 2.4 ms |

The left columns are the search alone (`bench_solver.py --games 12 --racks 8 --top 30`). The right
columns are the time from a new position to the whole list, through the worker process
(`bench_pages.py --games 6`). On macOS, the worker wakes the UI thread for a fresh look when the
longer list arrives. At 8 Hz, the median from the end of that search to an enabled next arrow
was 0.86 ms with the wake and 84.36 ms without it. The slowest wake took 1.31 ms in 20 pairs
on one unchanged offscreen board. These times exclude display refresh.

`QT_QPA_PLATFORM=offscreen uv run python benchmarks/bench_delivery.py --out benchmarks/results/panel-delivery.json`

The first three plays, through the worker process, before and after this change:

| Scenario | Before: median | p95 | After: median | p95 | After, second search interrupted: median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Opening, 7 tiles | 1.4 ms | 2.6 ms | 1.6 ms | 2.7 ms | 3.7 ms | 4.9 ms |
| Mid-game, 7 tiles | 2.3 ms | 6.1 ms | 2.5 ms | 6.0 ms | 3.0 ms | 6.6 ms |
| Dense, 5 tiles + 2 blanks | 22.2 ms | 73.8 ms | 23.1 ms | 77.8 ms | 25.1 ms | 77.6 ms |
| Dense, 6 tiles + 1 blank | 7.1 ms | 18.5 ms | 7.5 ms | 22.5 ms | 8.1 ms | 19.8 ms |
| Late game, 2 to 4 tiles | 0.6 ms | 0.8 ms | 0.8 ms | 1.0 ms | 0.9 ms | 1.4 ms |

The search for three plays itself did not change. The median time to the first three plays is up to
1 ms longer, and up to 3 ms longer when a new position has to stop a second search.
The time from the board to the panel does not change: two in-process runs with seed 3 gave medians of
233 and 246 ms before, and 254 and 229 ms after.

Measured on December 28, 2026 at `6576d11`, on AC power. The raw JSON is in
`benchmarks/results/pages.json`, `pages-before.json` and `solver-30-plays.json`.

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
- Reading takes 17 to 23 ms per frame ([vision](vision.md#measured-accuracy)) and the search takes a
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
