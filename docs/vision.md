# Reading the board

Nothing game-specific ships with TileLens. The recognizer learns what your game looks like
from your own screen during calibration.

## Calibration

1. Select the screen region that contains the board and the rack.
2. Drag a rough rectangle around the board grid. Within about a third of a cell is enough.
3. Type the letters on the board (`.` for empty, lowercase for a blank) and the rack from left
   to right (`?` for a blank). One screen works; two or three cover more letters.

From that, TileLens learns:

- **Grid.** The rectangle is refined by finding the cell pitch and origin whose inner cell
  boundaries carry the most edge energy (horizontal and vertical Sobel projections, smoothed in
  proportion to the cell size).
- **Square and tile colors.** It records the median color of an inner ring and of the outer
  band of each cell. Empty squares are grouped by premium type, and played tiles are clustered
  into committed and highlighted states.
- **Glyph templates.** The letter is separated from the tile background. The corner
  point-value mark and fragments at the tile edge are dropped, and the result is normalized to
  a 24x24 binary-shape template. Rack tiles are resampled to the board's cell resolution first,
  so rack and board glyphs pass through the same pipeline.
- **Blank style.** It learns the ink color of blanks, whether normal tiles carry a value mark,
  and the color of a normal value. A calibration saved before December 27, 2026 has no value
  color. If the game draws a 0 in a color of its own on blanks, calibrate it again.
- **Empty-square labels.** It learns the labels printed on premium squares, so a label is not
  mistaken for a tile.

Calibration re-reads its own screens and refuses to save if more than 3% of squares disagree
with what you typed. That usually means the rectangle or the typed board is wrong.

The same thing is available from the command line, for screenshots you saved yourself:

```bash
uv run tilelens calibrate --profile my.toml --image a.png --board a.txt --rack "AEINRST" \
  --rect 120,80,600,600 --out my-calibration.json
uv run tilelens read --profile my.toml --calibration my-calibration.json --image b.png
```

## Automatic calibration

When the profile has an `[appearance]` section, the board does not need to be centered, whole
or uncovered, and no rectangle is drawn. Nothing is typed either: the rack is read from
stock-font letter shapes (below), and you are only asked about tiles that read unclearly.

- **Letters never seen yet.** `src/tilelens/vision/priors.npz` holds every letter and digit
  drawn in eight common bold fonts (regenerate with `tools/make_priors.py`; only shape vectors
  are stored). A glyph that no learned template explains is matched against them, and a letter
  with no learned template is named only if its best stock shape scores at least 0.85 and
  leads the next letter by 0.07. A learned shape that a stock shape agrees with is trusted
  at a lower score than one it contradicts. Every confirmed tile then becomes a learned
  template, saved with the calibration, so the stock shapes matter less each game.
- **Round letters.** C, D, G, O and Q differ only by a small stroke, and a small picture can lose
  it. A G can then look more like a known O than like a G of another size. For that reason a round
  letter needs more proof, unless its shape is nearly the same as a learned one (0.98). It must
  lead the next letter by 0.05. Its stock shape must also lead each other round letter by 0.12,
  or be at most 0.08 behind if TileLens knows both letters. If not, the tile is asked about.
- **Point values.** The digits printed on rack tiles are read with the digit shapes and
  voted per letter; a value seen three times with 80% agreement replaces the profile's value
  (kept in `<profile>.learned.json`, never in the profile itself). Board tiles are not used for
  this: they print the points the tile scored, with premiums applied.
- **A number must be certain.** A wrong number changes every score with that tile, and a still
  picture gives the same wrong number three times. So TileLens needs more proof, on the rack
  and on the board. Two slightly different cuts of the tile must give the same number, and no
  other number may be possible. The digits must be at least 8 screen pixels tall.
- **Stamped values on the board.** Letter League counts the number printed on a played tile
  whenever the tile is used again (an N from a triple-word play counts 3, not 1). TileLens
  reads that number off every played tile at full resolution, accepts it only if it is the
  letter's value times 2s and 3s (which settles 3 against 5 on a thick font), and scores
  crossing words and extensions with it. A digit can touch the letter, like the 1 of a 16 above
  an F. The number's color shows that, and the digit is then cut free of the letter. If that
  fails, or if two numbers would fit, the number is not read. A tile whose number cannot be read
  counts at the letter's own value. Checked against a real game: this model reproduces the
  game's score (90 after three turns, and 11 for a play the plain values scored 8).
- **The whole number or no number.** A thin stroke is fainter than the rest of a digit, so a
  digit can lose a part or fall apart. Then 32 could read as 3. For that reason TileLens does
  not read a number if more of its ink lies beside the digits that it found. That is another
  shape there, or more than 20% of the digits' own ink. A 1 and a 7 must match better than the
  other digits: a narrow 3, 4 or 8 can look like a 1, and a slanted 1 like a 7.
- **A board that grows.** Letter League adds columns and rows as words near an edge (a 27x19
  board became 30x19, and later grew taller). With `board.expand` and `board.period` in the
  profile, the layout repeats into room around the board. The board's edges are measured on
  the squares themselves, every 0.7 s while tracking, without finding the board again. A board
  that cannot grow always has the edges of its layout.
  - Only squares that show an empty square's own color count. Plain squares must match the
    plain color closely, because the background around the board is almost the same.
  - The board is the dense stretch of such squares. A few stray squares elsewhere (a panel's
    corner) do not stretch it, and a line that is covered only a little still belongs to it.
  - A side is the board's edge only when the line just beyond it shows the plain background, and
    when no squares show further out. The background has one flat color. So a row of tiles, or a
    window over the board, is not an edge, and that side stays open (unknown).
  - In one view, the board does not get smaller. An edge stays until squares show beyond it, and
    a line that showed squares before cannot become an edge. After a new game starts, the edges
    are measured from the beginning.
  - Only squares in the measured stretch are read, so nothing outside the board is taken for
    a tile or used to check alignment. A change in the edges counts as a change in the
    position, so the search runs again for the larger board.

  A repeating pattern fits at offsets one period apart. The star on the start square, a tile
  on that square, or the place where tiles were last seen shows which one is right. If the
  squares did not move, the offset stays the same, unless the squares of the known tiles are
  empty now. A window over these tiles does not change the offset. If nothing else shows the
  offset, the one nearest to the last place counts, also in a new game or while the board was
  hidden. If the star then lies one period away from the start square and no tile is in view,
  TileLens forgets the remembered tiles and finds the board again.

  A board only grows, so its edges are never inside its layout. If a view as large as the layout
  lies at a place where it would cut the layout, TileLens moves it by whole periods. It does not
  do this if the board did not move, or if at least three known tiles are at that place. If an
  edge of the board cuts the layout, TileLens moves the view in these cases too. A window in the
  color of the background can look like such an edge. This matters only on a board that grew by a
  whole period.
- **The starting round.** Before the first word the start square shows a spinning purple star.
  A star on a square that still has its own color is read as an empty square (never as an
  unreadable tile, which used to leave the start square unknown and block every suggestion
  until the animation stopped), and it means no word has been played: tile-like shapes
  elsewhere are treated as tiles being placed, not as played ones. Once a tile covers the
  square the star is gone and the board is read as usual. The star stays inside its square.
  Purple that comes in from a side is a popup over the square, and then the square is not read.
  Another game can show another sign there. A first word also has a tile beside the start square.
  So while the squares beside it are empty and the rack is full, what the start square shows is
  the sign of the game, and the square is empty. The first tile of a word can also be alone there
  for a moment. So the reader keeps the picture of the sign only after the loop confirmed the
  position. The square is then also empty while the player lays the first tiles elsewhere, and a
  tile on it looks different. Rescan forgets the picture.
- **Squares only inside the game's canvas.** Squares must lie inside the area where board
  colors are common, so the sidebar, the letterbox bars and video tiles that surround an
  activity are never read as tiles.

- **Finding the board.** Pixels are classified against the square colors. The cell pitch is
  the period whose grid lines (light lines between squares, or edges when there are none) give
  the strongest on-line versus between-line contrast, tried over a fine log-spaced range and at
  twice each peak. The size from the last look is also tried. For each candidate lattice, the
  visible premium squares are registered against the profile layout. The best registration must
  agree on at least 60% of the visible premium squares and beat the runner-up offset clearly.
  Three of four squares often fit by chance. So at least five squares must agree, or all of them,
  unless the board is where it was in the last look. In a small view, squares that are a few
  percent too small or too large can fit the pattern as well. Among sizes within 12%, the one
  whose grid lines fit best counts. Colors that cannot be told apart (a start square drawn like a
  double word) count as one class. Blocks of one premium color wider than a square are treated as
  interface panels.
- **Tracking.** While a sample of visible squares still shows the expected colors, and the lines
  in them are where they were, the last position is reused. A zoom, pan or resize triggers a new
  search. A small movement leaves most squares their color, also if it is along one side only, but
  it moves the lines in all of them. So the lines in at least half of the squares must be in place.
  Weak noise and another brightness move no lines. Strong noise, or a picture that was scaled
  once more, can start a search on each look.
- **What is read.** Only squares fully on screen are read. The reader marks a square unseen when it
  detects a panel, popup or floating rack over it or its glyph runs off the square. A small
  overlap can fall outside the fitted grid square and go undetected. The search treats unseen
  squares as unavailable, so suggestions are the best among the visible squares.
- **Panels and other windows.** Where dark or foreign colors show again and again, TileLens
  keeps the place on the screen for some looks. A square there is read only if its picture is
  the same as at the look before. So a video, or the board that moves under a panel, is not
  read as tiles. A square beside a panel, or one that a closed window uncovered, is read at
  the second look. A panel can have nearly the color of an empty square, but it hides the grid
  lines too. So TileLens does not read a square that is a little off its color and has no grid
  line on one side. This rule applies only if the other squares show their right colors.
- **Corrections stick.** What you enter in the correction grid is kept with the glyph it was
  entered for, per square and per rack tile, so the next frames read it the same way even when
  the match is not strong enough on its own. An answer never names a tile that is nearer to
  another letter. In the rack the next tile can be a similar letter, so there the answer counts
  only for a tile that looks the same. A square whose tile is remembered from an earlier
  confirmed reading keeps that letter (played tiles never change). An unclear square's guess
  is not part of the position's signature, so a guess that changes from frame to frame does
  not restart the reading.
- **A named square after a restart.** The calibration keeps the tiles that were known on the
  board at the last answer for a square, with the tiles that the player named. The reader for
  automatic calibrations also keeps each of these answers with its shape: the square, the
  letter and whether the tile is a blank. After a restart TileLens knows those tiles again. It
  then reads the named square as before, also if the picture does not show that the tile is a
  blank. If those squares show other tiles, the board is another game, and the answers end with
  the old game. Rescan does not delete them. A new calibration by hand does, and a new
  automatic calibration keeps them. In some views the reader takes a shape that is no letter
  for something that lies over the square. A new session then leaves the named square out of
  the suggestions, as it does with each square that it did not see yet. The answer counts in the
  first view that shows the square. The reader for a calibration by hand keeps no shape with
  the answer. It knows a blank only by its look. So there the answer "blank" for a tile that
  looks normal does not hold, in the session of the answer and after a restart.
- **Not a tile.** The answer is kept with the calibration: the shape, its color, the color
  under it, its square and its place on the screen. The same picture is then left out when the
  board moves, at another zoom and in the next game. A picture that clearly matches a letter is
  a tile all the same, unless it is the one that the answer was about. At that place of the rack
  the rest of a covered picture is no tile either, unless a whole letter is there. Rescan deletes
  these answers.
- **When the calibration file is written.** Each answer in the panel or in the correction grid
  goes to the file at once, and so does a Rescan. What TileLens learns from play goes there at
  most every 5 seconds, and when TileLens quits or loads another profile or word list. The end
  of a game, which takes the named squares away, goes there in the same way.
  If a write fails, TileLens keeps the changes in memory for that file and profile. It retries
  before loading that calibration again and on quit. Changes still unwritten at quit are lost.
- **The game's own icons.** A shape counts as a rack tile only if it fills its box like a tile
  and has the size of the rack tiles that were seen before. On the board, a color that runs
  across the edge of a square belongs to something that lies over the board. A letter on it is
  no tile. A tile that it hides in part is not read, and suggestions avoid that square until it
  is clear. The border of the board or a tile beside it can have that color too. So this rule
  does not apply to a clear letter with its value, or to a tile that shows its whole outline.
  A letter on a shape that is smaller than 0.8 of a square, with the empty square around it, is on
  a tile in your hand. It is not read either.
- **The places of the rack.** A rack that floats over a zoomed board can look like a word on it,
  and a word can look like a rack. So TileLens remembers where the rack tiles lay, measured from
  the picture and from the board. While the board stays, it looks for tiles at all places that this
  rack can have, also behind a gap. A row that fills squares is the rack if a tile lies at one of
  these places, or if its step is not the step of the squares. A row as long and as large as a
  whole rack counts if its step is nearer to the step of the rack. Three tiles beside the squares
  that lie elsewhere show that the rack has a new place. One or two count only if they have the
  size of a rack tile. If the window has another size, the places scale with it, and only tiles of
  exactly the new size count there. A first rack that can also be a word gives no place to remember.
- **Something over the rack.** Each rack tile must show by itself that nothing hides a part of it,
  because one cover can cut most of the row. Its four corners are open and alike, and it is about
  as wide as it is high. An empty tile must have corners as round as those of the tiles with a
  letter. A tile that was seen before must also have kept its edges. It is cut if one edge moved
  inward by two pixels or more, the other three did not move, and the corners on that side are less
  round or too small to tell it. If the rack is drawn in another size, more than one edge moves or
  the corners stay round, so its tiles stay in play. All tiles that fail are left out.
- **The number of covered tiles.** TileLens remembers which places of the rack had a tile. Such a
  place counts as covered if it has no tile in play and at least a twentieth of it still has the
  color of a tile. So one bar over several tiles counts each of them. A place that shows only the
  color of the rack has lost its tile. A place with the answer "Not a tile" does not count.
- **A covered rack while the board moves.** If no whole tile is in view after the board moved, the
  rack is at its old place or it moved with the board. TileLens keeps a picture of each tile from
  when it was whole. At least a tenth of the lines of one tile, its outline and its letter, must be
  at one of the two places, and some of them must run up and some across. If neither place shows
  that, the rack is gone and nothing counts.
- **A rack that changes its size.** TileLens remembers where the rack was in each size in which it
  read it. A tile that is too small for the last size is in the rack if it has one of the older
  sizes and lies at the place that belongs to it.
- **Squares under the rack.** The backing of the rack hides a square only if it ends on all sides
  and the tiles lie in its middle. If its color goes on into the area beside the board, at most a
  quarter of a tile around the tiles counts.
- **Played tiles beside the rack.** The rack, or the edge of the picture, can hide one side of a
  played tile. Such a shape counts as a tile on the board if it would fill a square when it was
  whole. The outline of a new word makes its tiles look smaller, so a row of smaller shapes in the
  middle of squares is a word too. A shape that the search zone cuts does not count. A rack has no
  more places than it can hold tiles, so a played tile one step before the first place is not in it.
  A tile on a square that is smaller than the rack tiles on both sides is not in it either.
  A red premium square has nearly the color of a rack tile. A shape that fills such a square is a
  rack tile only if its own color is nearer to the rack tiles than to the square.
- **Which letters are offered.** `src/tilelens/vision/answers.py` puts every letter in order by
  its likeness to the stock-font shapes. A letter that this game has shown before would match
  its own shape almost exactly, so a lower match counts against it. A letter that makes no word
  through the square goes back, and so does one with no tile left in the set. This order only
  decides what the player can tap. It never settles a tile.
- **Square labels.** Tiles carry point values and labels do not. The bottom of a value is above
  or below the bottom of its letter. A small sign that stands on the same line as the first one,
  such as the L of a "2L", is a part of the label. A glyph in the label ink color without a value
  mark on a premium square is a label unless it is clearly a letter; then it is asked about (a
  blank tile also has no value) instead of being read as a tile.
- **Learning.** Letter shapes come from the typed rack. Premium-square labels are learned by
  clustering the glyphs that repeat on squares of one type (glyphs with a point value are
  tiles, not labels). The blank's value mark color comes from a `?` in the rack.

## Learning every letter from a tile chart

Some games have a screen that lists the whole tile set: one tile per letter in alphabetical
order and the blank last. After the first calibration, open that screen and press Capture
again, then Learn. TileLens finds the rack-colored tiles, orders them by rows, checks there
is one per letter (plus an optional blank), refuses a chart whose tiles repeat a shape, and
learns every letter in the game's own font. The alphabet order is the profile's letters
sorted.

## Rules that keep wrong letters out

- Matching board glyphs against rack or chart shapes needs a score of 0.92 and a lead of 0.04;
  board shapes kept from confirmed positions are then matched like for like.
- A blank is told apart by its value mark: a normal value is gray or drawn in the letter's
  color, so its pixels lie between that and the tile's color; a blank's mark does not. The
  purple 0 of a blank and a green tile mix to nearly gray. So a digit that is a little off gray,
  and far from the color of the letter, is asked about.
- Tile background colors are learned. Played tiles can be white, take their square's color,
  or be highlighted (the last word played). A background shared in one frame by three or more
  squares that each show a point value and a clearly matching letter is learned on the spot;
  a tile color on fewer squares is asked about once. A glyph on any other background is
  covered by something and is not read.
- A square is partly covered, and not read, when a corner differs from the rest of it, two
  corners differ from each other, or a band along one side has another color (a panel edge
  cutting a letter in half).
- A blank is also recognized by a letter drawn in a color of its own instead of black or
  white.
- Labels are only learned from squares showing their own color.

## Reading a frame

For each square, color and glyph evidence are combined:

- An empty-looking color with no glyph, or with the square's known label, is read as empty.
- A glyph that is not that label is a tile. The tile's background color decides whether it is
  committed, highlighted or unknown, and the glyph is matched against every template by
  correlation. A tile that is nearer to the rack's color than to the color of played tiles is
  unknown: it is on the board but not submitted.
- A letter is accepted only when its best score is at least 0.8 and clearly ahead of the
  runner-up. If some letters have no template yet, the bar rises to 0.95 so an unseen letter
  is not read as a lookalike. A glyph that touches the edge of its square is never accepted: it can
  be the edge of a tile that lies over the square.
- The blank decision combines three cues: a missing value mark, the color of the letter, and
  the color of the value mark. Small digits mix with the tile's color, so a normal mark lies on
  the line between the tile's color and the color of normal values or of the letter. A mark well
  off that line is a blank, also when its letter looks like every other letter. If the cues
  disagree, a mark is only a little off, or a blank style was never seen, the square is flagged
  rather than treated as a normal letter. It is also flagged if the color of the mark goes on to
  the tile's edge: then a window lies over the number.

Anything uncertain goes to the correction grid: a tile in an unknown color, an unclear letter,
a possible blank, a square that matches nothing, or more clear copies of a letter than the set
contains. Corrections are learned immediately as new templates, colors or label shapes. If the
board's size changes by more than 3% since calibration, no result shows until you recalibrate or
the board has its old size again.

## Measured accuracy

`uv run python benchmarks/bench_vision.py --scenes 60` on synthetic boards (Apple M5 Pro,
December 29, 2026, `26c05c3`; raw JSON in `benchmarks/results/vision.json`). Each theme is
calibrated on three of its own screens and read on 60 others at the same size. `ember` is the
held-out theme: no threshold or rule was tuned while looking at its results.

| Theme | Squares correct | Squares flagged | Silent errors | Rack exact | Rack flagged | Positions fully read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| meadow | 100% | 0% | 0 | 98.1% | 1.9% | 88.3% |
| slate | 99.87% | 0.13% | 0 | 97.6% | 2.4% | 63.3% |
| candy | 100% | 0% | 0 | 100% | 0% | 100% |
| paper | 100% | 0% | 0 | 76.9% | 23.1% | 15.0% |
| harbor | 100% | 0% | 0 | 89.4% | 10.6% | 50.0% |
| mosaic | 100% | 0% | 0 | 97.6% | 2.4% | 85.0% |
| apricot | 99.95% | 0.05% | 0 | 97.6% | 2.4% | 80.0% |
| **ember (held out)** | **100%** | **0%** | **0** | **95.7%** | **4.3%** | **75.0%** |

With eight calibration screens instead of three, the flagged rack tiles fall to 0% in meadow, slate,
candy and harbor, 1.9% in apricot, 2.4% in mosaic and ember and 4.1% in paper. There are still no
silent errors.

Rack tiles are matched first against templates taken from the rack itself. A letter only seen on the
board can still be accepted on the rack, but only with a score of at least 0.92 and a lead of 0.04
over the next letter. After three calibration screens, each theme has 167 such rack tiles. TileLens
read 89 to 100% of them without a question in six themes, 74% in harbor and 43% in paper, and none
wrong. The others are flagged, and one answer teaches the letter.

- Each theme has 10,140 squares, and 60 positions with 416 rack tiles.
- "Positions fully read" means the board and rack were read with nothing flagged. Every other
  position had at least one flagged tile and no silent error. In 15 of them the doubt was on the
  board only: 12 in slate and 3 in apricot.
- A second run per theme with tentative tiles on the board found no tentative tile read as
  played.
- Reading a frame takes 18 to 26 ms (median), and calibrating takes under a second.

Because there were no silent errors, no learned classifier was added.

### The letters that a question offers

`uv run python benchmarks/bench_keys.py --first-seed 100` counts how often the letter keys of the
panel hold the letter that the tile really shows. The calibrations know few letters, as in a
first game. The order was tuned on other boards. Raw JSON is in `benchmarks/results/keys.json`,
and for the code before in `benchmarks/history/before-929ae90/keys.json`.

| Pictures | Questions now | Correct letter first, before | after | Among the keys, before | after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zoomed and covered drawn views | 789 | 28.9% | 89.6% | 95.6% | 99.6% |
| Whole drawn boards | 213 | 42.3% | 97.2% | 42.3% | 100.0% |
| Real board and racks, resampled | 173 | 38.2% | 96.5% | 100.0% | 100.0% |
| **All** | 1175 | 32.5% | 92.0% | 84.9% | 99.7% |

Before, 36 of the questions were about played tiles that were taken for the rack. Now none is. The
real board and racks gave 89 questions before. TileLens now also asks about a letter that looks
unlike a normal font to it, which it left out without a word before.

### Zoomed and covered views

The second part of the benchmark tests the automatic calibration. TileLens calibrates on up to six
screens of a theme, with a typed rack for each. Then the live loop reads 60 other views. They are
zoomed or moved, and panels lie over a part of the board. Nobody answers the questions. The reader
marks the tiles that it doubts. The word list settles some of them, and the panel asks about the
others. "Not read" counts the tiles in view that stay unknown without a question. In this part and
in the next one, `ember` is not held out.

| Theme | Views found | Tiles in view | Doubted by the reader | Asked about | Not read | Wrong letter | Shown as empty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| meadow | 50 of 60 | 1,470 | 232 | 214 | 111 | 0 | 0 |
| slate | 53 of 60 | 1,509 | 36 | 15 | 289 | 0 | 0 |
| candy | not calibrated | | | | | | |
| paper | not calibrated | | | | | | |
| harbor | 53 of 60 | 1,482 | 6 | 4 | 1,425 | 0 | 1 |
| mosaic | 56 of 60 | 1,560 | 55 | 21 | 183 | 0 | 0 |
| apricot | 55 of 60 | 1,542 | 219 | 56 | 109 | 0 | 0 |
| ember | 53 of 60 | 1,513 | 212 | 102 | 216 | 1 | 0 |
| **all** | | **9,076** | **760** | **412** | **2,333** | **1** | **1** |

No empty square was shown as a tile, and none of the 275 blanks as a normal tile. Two tiles were
wrong without a question. In `ember`, the word list settled an unclear Y as a T. In `harbor`, a light
panel covers an A, and the square was shown as empty.

The calibration refuses `paper` and `candy`. Most played tiles of `harbor` stay unknown.
[Limits](limits.md) gives the reasons.

### Racks after one typed rack

The third part types one rack and then reads the racks of 20 other views, for four first racks in
each theme. It answers each question, as a player does. TileLens asked about 376 of 3,140 rack tiles
and read none of the others wrong. `paper` and `candy` are not in these numbers, because the
calibration refuses them.

### What these numbers do not show

- The boards come from TileLens's own renderer. Real games add animations, shadows, textures
  and fonts this renderer does not draw. The few frames from a real game are in
  [performance](performance.md).
- In the first table, calibration and test screens share a theme and cell size. If the board is
  resized after a manual calibration, more squares are flagged and similar letters can be
  swapped. For that reason no result shows after a size change until you recalibrate or the board
  has its old size again.
- Without a rectangle from you, a manual calibration could place the grid one or two cells off.
  For that reason it asks for a rough rectangle.
