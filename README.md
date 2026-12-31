# TileLens

[![CI](https://github.com/JMBugarin/tilelens/actions/workflows/ci.yml/badge.svg)](https://github.com/JMBugarin/tilelens/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue) ![macOS](https://img.shields.io/badge/macOS-Apple%20silicon-lightgrey) ![License](https://img.shields.io/badge/license-MIT-green)

**TileLens reads a board from your screen, searches legal placements locally and previews the best plays, three at a time, as ghost tiles.**

![TileLens over a live Letter League game in Discord: ghost tiles for the selected play and the top three placements in the glass panel](docs/images/discord-live.png)

*A live Letter League game: the selected play drawn as ghost tiles, the top three placements ranked by points in the glass panel. The player card is blurred.*

> A side project for experimenting with computer vision and word search, not for competitive or ranked play (assistance tools can get accounts banned). When you click a play, it moves that play's tiles from your rack to the board; you press the game's play button. Discord forbids automation of a normal account and can ban it for this, and [a setting turns it off](docs/overlay.md#a-click-places-the-play). It is not affiliated with any game or company.

On a captured test window, the panel updated a median **252 ms** after the board settled (p95 294 ms, worst 388 ms, 20 changes, measured December 28, 2026 at `929ae90`). That includes three stable frames, recognition and search. [Timing method](docs/performance.md)

## Highlights

- **Fast exact search.** DAWG-based move generator finds every legal placement: **1.98 ms median** on mid-game 13x13 boards with a 204k-word list. Checked against an independent brute-force solver on 400 seeded positions per test run (5,000+ more in the slow suite).
- **Recognition.** On six Letter League rack captures, the top letter was correct for **42/42 tiles** at native size and at 80%, 65% and 50%. It read 37 to 39 of the 42 printed values, depending on the size, and none of them wrong. 12 of the 42 tiles repeat an earlier tile of the same game. On synthetic boards in eight themes there were no silent errors after a calibration by hand: what the reader doubts, it flags. In zoomed views with panels over the board, the automatic calibration showed 2 of 9,076 tiles wrong without a question, and it refuses two of the eight themes.
- **Live updates.** The app looks at the screen 10 times a second during play, skips recognition on unchanged frames and checks the latest capture before it shows a result.
- **Engineered like a product.** Strict lint and format checks, 1,212 test functions including GUI and randomized suites, CI on macOS and Ubuntu, reproducible `uv` lockfile, benchmarks with raw JSON committed.
- **Private.** No telemetry, accounts or cloud models, and no network requests while you play. Frames stay in memory.

**Stack:** Python · OpenCV · NumPy · PySide6 · PyObjC/Quartz · DAWG · multiprocessing · uv · pytest · ruff · GitHub Actions

## How it works

1. **Capture.** The whole display that shows the game is captured 8 to 12 times a second (10 by
   default), and only read when something changed. Frames stay in memory. TileLens's own windows
   are never part of a capture.
2. **Align.** The board is found from its square colors on every frame where it moved, so
   zooming, panning, resizing and fullscreen need no setup. When the board moves the preview is
   cleared at once and returns once the board is found again.
3. **Read.** Each square is classified as empty or holding a tile, and the rack is read tile by
   tile. Letters are matched against shapes learned from your own screen and, for letters not
   seen yet, against stock-font shapes, so a fresh install reads the rack without typing it.
   The point values printed on rack and board tiles are read too: Letter League counts the
   number printed on a played tile whenever it is used again, so scores follow the game's own.
4. **Settle.** A position must read the same on three frames in a row. Squares and rack tiles
   that read unclear are settled in this order: remembered tiles, then the word list (if only
   one likely letter makes every word through the square valid), then a lone-tile check.
   What is still unclear never stops the suggestions: an unclear square is treated as a wall
   and the panel names the tile and offers its likeliest letters, all letters, and "Not a
   tile" as buttons.
5. **Search.** A word graph (DAWG) search runs in a separate process. It finds every legal
   placement and keeps the top 30 by total score, premiums and crossing words included. The
   panel shows the first three, and its arrows show the next three. A result is shown only while
   the board on screen is still the position it was computed for.
6. **Preview.** A click-through overlay draws the selected placement as smoked-glass ghost
   tiles with one score tag, and marks nothing else: tiles that were read are never
   highlighted. Alignment guides flash when the board is found and stay only while something
   needs attention. The results panel floats beside the board, never over it. The pointer over
   a card shows that play on the board. The overlay, the panel and every other TileLens window
   are hidden from screen capture.
7. **Place.** A click on a card holds that play and, on macOS, moves its tiles from the rack to
   the board, one at a time, with a look at the board after each one. It stops there: you press
   the game's play button. If you move the mouse or press Escape, it stops and puts the tile in
   the air back. Tracking resumes by itself when your rack refills. This was tested only in our
   test game. **Discord forbids automation of a normal account and can ban it for this**;
   [a setting turns it off](docs/overlay.md#a-click-places-the-play).

"Highest scoring" means the search finished; "best found so far" means it was cut short. A
result is only as exact as the board, rack, profile and word list it was given.

More detail: [vision](docs/vision.md), [live loop](docs/live-loop.md),
[panel and overlay](docs/overlay.md), [design system](docs/design-system.md).

## Install

You need macOS on Apple silicon, [uv](https://docs.astral.sh/uv/) and Git.

```bash
git clone git@github.com:JMBugarin/tilelens.git
cd tilelens
uv run tilelens
```

`uv run` creates the environment from the lockfile on first use. To try it without a game:

```bash
uv run tilelens demo
```

That opens a self-playing fake game window next to the panel and needs no permissions. The
first run shows a short checklist; the settings window sets light or dark, reduce motion,
alignment guides and the overlay mode.

### Screen Recording permission

macOS only lets apps read the screen with the Screen Recording permission.

```bash
uv run tilelens doctor
```

If it reports `denied`, open **System Settings > Privacy & Security > Screen & System Audio
Recording**, enable the terminal you run TileLens from, and reopen that terminal. Until then the
panel shows "Game not visible: Screen Recording permission is missing". See
[docs/manual-verification.md](docs/manual-verification.md).

**Next:** [usage with Letter League](docs/usage.md), [profile format](docs/profile-format.md), [word lists](docs/word-lists.md).

## Measured performance

All numbers are from an Apple M5 Pro with 24 GB, macOS 26.6 and Python 3.13.16. The details
and the raw JSON are in [docs/performance.md](docs/performance.md).

### Search

On a 13x13 board with a 204k-word list:

| Case | Median | p95 | Worst |
| --- | ---: | ---: | ---: |
| Mid-game, 7 tiles | 1.98 ms | 5.61 ms | 6.39 ms |
| Dense board, 2 blanks | 15.06 ms | 117.99 ms | 138.69 ms |

### Recognition

On synthetic boards across eight themes, including one held out from all tuning:

- 99.9–100% of squares are read correctly, and there were zero silent errors.
- 89–100% of rack tiles are read without help in seven themes, and 77% in `paper`, which has thin letters. The rest are flagged, never guessed.

On six manually labelled Letter League rack crops, the reader ranked all 42 letters correctly at native resolution and marked one uncertain. Four racks came from one game. Of the 42 tiles, 12 repeat an earlier tile in the same slot of that game, leaving 30 distinct examples. The smaller sizes reuse the same frames.

| Capture size | Top letter correct | Point value read | Read wrong |
| --- | ---: | ---: | ---: |
| Native | 42 / 42 | 38 / 42 | 0 |
| 80% | 42 / 42 | 39 / 42 | 0 |
| 65% and 50% (each) | 42 / 42 | 37 / 42 | 0 |

TileLens accepts a printed value only if two slightly different cuts of the tile agree. For the others it keeps the value it already knows for that letter.

On the one labelled Letter League board, all 18 tiles, one of them a blank, were correct at every size from 50% to 150%. The game had printed a number on 14 of them that differs from the letter's own value, and all 14 were read correctly at 100%, 125% and 150%. On smaller squares these numbers are not read, and TileLens counts the letter's own value.

[Search rerun](benchmarks/results/solver-2026-12-27.json) · [Recognition replay](benchmarks/results/real-replay.json) · [Synthetic boards](benchmarks/results/vision.json)

Settled-position timings and methodology: [docs/performance.md](docs/performance.md).

## Limits

TileLens maximizes this turn's score only (no strategy or opponent modeling). Its word list is an assumption about the game's dictionary, and live testing covered one machine (macOS 26.6, Apple silicon). Details: [docs/limits.md](docs/limits.md).

## Privacy

Everything runs locally. TileLens makes no network requests while you play and has no telemetry,
accounts, API keys or cloud models. The only download is optional: `tilelens words install-baseline` gets the
ENABLE word list from GitHub. Captured frames stay in memory and are never written to
disk unless you press **Save debug dump**, which writes the current capture and what was read from it to `~/Library/Application Support/tilelens/debug_dumps`. Your settings, calibration, imported word lists and search-graph cache are stored in
`~/Library/Application Support/tilelens` and `~/Library/Caches/tilelens`.

## Platform support

| Platform | Status |
| --- | --- |
| macOS 26, Apple silicon | Tested (capture, overlay exclusion, permission handling) |
| Other macOS versions or Intel Macs | Untested |
| Windows | Unsupported. The platform adapter raises a clear "not supported" error. |
| Linux | Untested generic capture; no permission or overlay-exclusion handling |

Packaging into an unsigned `TileLens.app` is described in [packaging/README.md](packaging/README.md).

## Development

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest -m "not gui and not slow"   # what CI runs on macOS and Ubuntu
uv run pytest                              # everything, including GUI and long randomized tests
```

Benchmarks live in `benchmarks/` and synthetic fixtures come from `src/tilelens/synth/`.

## License

MIT. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
