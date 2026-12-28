# Live loop

The live loop turns screen captures into at most one current result. A result made for an
older position is never shown.

## States

| State | Meaning |
| --- | --- |
| Reading | The board changed and is being re-read, or it has not stopped changing yet. "Waiting for board" means tiles are placed but not submitted, or a tile is being dragged. "Aligning" means the board moved (zoom, pan, resize) and is being found again. |
| Solving | The position is stable and confirmed; the search runs in the worker process. |
| Ready | The cards show the top placements for exactly the position on screen. A **banner** under the cards says when a tile is unsure or a letter was settled by the word list; the cards stay live. |
| Holding | You clicked a card (or chose it with Ctrl+Shift+1, 2 or 3). The suggestion and its ghost tiles stay frozen while you place your tiles, and tracking resumes by itself when the rack refills. |
| Check tiles | Only for what cannot be worked around: a board size change, a rack tile with no readable letter, more copies of a letter than the set holds. The check dialog lists the squares that need an answer. |
| Paused | Capturing is stopped and the search is cancelled. |
| Game not visible | Capture failed (often a missing permission) or the board is not in view. |

The panel names these as Tracking, Aligning, Reading rack, Calculating, Holding, Check tiles
and Board obscured, each with the action to take, as one banner under the cards. Its pill is the
only thing that animates, and only while a read or search has no result to show.

## Unclear tiles do not stop the cards

When a tile is unclear the loop works in this order before it asks anything:

1. **Remembered tiles.** Played tiles never change, so a remembered square settles an unclear
   read of the same square, and a confirmed rack tile settles a later unclear read of the same
   glyph.
2. **Word list.** Every run of two or more tiles is a word. For unclear squares (and weakly
   read letters inside a word that is not in the list) the next-best letters are tried until
   all words through the square are valid. A letter settled this way is reported in a notice.
3. **Neighbors.** A tile always joins the others, so a lone unclear square with no tile beside
   it is part of the game's interface and is ignored without asking.
4. **Walls and questions.** What is still unclear after about 0.6 s (so animations and hover
   states can pass) is carried on: an unclear board square becomes a wall that no suggestion
   may touch, and an unclear rack tile is left out of the search. In a new position the plays
   without an unclear rack tile do not wait for the 0.6 s. The panel shows the best candidates
   as letter buttons, a small letter for a blank, and the overlay rings that tile in amber; the
   compact panel shows an amber dot. One tap teaches the tile, and the next look at the same
   picture uses it. Nothing is asked while a play is held.

## Holding a suggestion

Clicking a card selects it and holds it (`LiveController.hold_move`). While held, the loop only
follows the board's position so the ghost tiles stay aligned; it does not recompute. It lets go
only when all of these hold: the rack was seen short for three frames (tiles were placed), it is
full again, and at least one tile is not in the rack that was held, for three frames in a row.
Things that do not release it: a shuffle, a flicker or misread of one tile, a hand or dragged
tile hiding the board (the last alignment is kept for four seconds), taking tiles back, or a
newly learned tile value. Clicking the held card again, Rescan or Pause also releases it.

Every start and release is written, with its reason, to `events.log` in the data folder
(`~/Library/Application Support/tilelens/` on macOS), so an unexpected release can be traced.

## Per tick

1. **Capture.** The selected region is captured 8 to 12 times a second (10 by default).
   After two quiet seconds it drops to four times a second in Ready and Check tiles, and to
   twice a second while the game is not visible. The first change brings the full rate back.
   While a search runs it looks every 40 ms, so a finished result does not wait. Naming an
   unclear tile, Rescan, Resume and letting go of a held play make it look at once. Frames are
   never written to disk.
2. **Change check.** A cheap pixel diff runs over the board and rack only. The timer, chat and
   anything else outside them never matter, and masked rectangles inside them are ignored
   too. The diff is taken from the last frame that counted as changed, so the small steps of a
   slow fade add up. If nothing changed and the state has settled, nothing else happens.
3. **Read.** The recognizer reads the board and rack. If what it reads differs from the
   position currently shown, the preview is cleared on that same frame. While a position
   settles, the calibrated reader does not read a frame again that is equal in every pixel to
   the one before it; its reading would be the same.
4. **Stability.** The same reading must appear on three consecutive frames before anything is
   decided or shown. When the second one agrees and every tile is clear, the search starts
   early, so its result is usually there when the third frame confirms the position. If the
   third frame differs, that result is dropped. Fades, drags and shuffles seldom give two equal
   frames of a new position, so they seldom start a search.
5. **Decision.**
   - Tentative tiles (a learned tentative color, or an unknown tile color while the rack has
     shrunk) show "Waiting for board".
   - A rack with fewer tiles than the confirmed one also shows "Waiting for board" if nothing
     else changed. When the missing tiles are on the board, the loop waits until they are
     submitted or taken back. When they are not there, they are in the player's hand; after 5
     seconds the loop accepts the short rack. Unclear rack tiles count too.
   - When the bag is empty, the rack stays short after a submit. The position then moves on if
     the new tiles, and no others, have the highlight of the last move.
   - Anything uncertain is worked around as described above; only what cannot be goes to
     Check tiles.
   - Otherwise the position is confirmed.
6. **Identify.** The position ID is a hash of the board letters and blank flags, the rack
   multiset, the profile fingerprint and the word-list version. Complete results are cached by
   that ID, so recalling tiles or shuffling the rack shows the cached result again without a
   new search.
7. **Search.**
   - The worker process (`ProcessSolver`) runs one search at a time and holds at most one
     waiting position.
   - A newer position cancels the running search through a shared generation counter.
   - Each result carries its position ID. A result is shown only while the loop is still
     solving that same ID, and every other result is dropped.

## Zoomed and partial views

With a profile that has an `[appearance]` section and an automatic calibration, the board is
found by color on every frame where it moved. No region is used: the whole display that shows
the board is captured (calibration tries each display and keeps the one where the board is
found), and the rack is looked for across the lower part of it. The change check then covers the whole capture.

- **Squares out of view** are remembered from earlier views and kept while nothing can have
  changed where you cannot see:
  - after your own move (the rack changed), the others move next, possibly out of view, so
    remembered squares are dropped;
  - a change in view that you did not make starts a new record, and panning or zooming fills
    it in.
- **Coverage** is shown with every result. The overlay's brackets flash when the board is
  found and stay only while the view is partial:
  - *whole board in view*: nothing to say; the brackets fade out.
  - *Partial view, tracking*: every square is in view or remembered. The result is the best
    on the whole board.
  - *Partial view, zoom out briefly*: some squares are unknown. They are walls for the search,
    so every move shown is legal and scored correctly, but it is only the best among the
    squares in view. The panel says so; zooming out once fixes this.
- **Steady results.** While a result is shown, a new frame that contradicts nothing keeps it
  in view: zooming, panning, a known tile that is unclear for less than 0.6 s, and tiles the
  player moves out of the rack (dragged, or placed but not submitted) do not clear it. The
  panel then says the suggestion stays until submit. A contradiction clears it on that frame: a
  tile that vanished, a tile that changed while the rack is complete, a new letter in the rack,
  a new tile while the rack is unchanged (someone else moved), or a newly highlighted tile
  (just played). While the rack is short, a tile that changed is under the player's hand.
- **Revealed squares.** When panning reveals squares that were unknown and the board gains
  only those, the search runs again in the background and the old result stays until the new
  one is ready.
- **Remembered tiles** settle a read of the same square when it is unclear, or when it is a
  lookalike whose runner-up candidates include the remembered letter (G read as O after a
  zoom). The glyph is then learned as the remembered letter at the new zoom. Tiles removed
  from the board mean a new game: memory and square-level corrections are cleared.

## Guarantees and how they are tested

`tests/test_live.py` replays the scripted fake game (`tilelens.synth.game`) through the real
renderer, recognizer and controller. It checks the true position on every state change and
after every tick, and fails if a shown result's ID differs from the ID of what is on screen.

- **Opponent move with a 4-frame fade:** the preview clears on the first changed frame, and
  exactly one search runs, for the final position.
- **Slow fade:** a tile that fades in over 8 or 20 frames still replaces the result.
- **Early search:** the search starts on the second equal frame, nothing shows before the third,
  and an early result is never shown after the board has moved on.
- **Drag and tentative placement:** the suggestion stays in view with no search, then the
  new result shows after submit.
- **Recall and rack shuffle:** the cached result returns, with no new search.
- **Two positions while a slow search runs:** the older result is counted as stale and
  dropped.
- **Six randomized replays:** a random mix of opponent moves, shuffles, placements, submits,
  recalls and timer ticks, with solver delays of 1 to 7 ticks.
- **Other states:** pause, resume, lost board, failed capture, corrections, a dead solver,
  rescan and capture-rate limits.
- **Worker process:** submitting three positions back to back delivers only the newest.

`tests/test_tracking.py` covers memory rules, zooming in on a confirmed board (same result, no
new search), a pan and zoom path during which the result never leaves Ready, a new tile in
view clearing the result at once, a change while zoomed in (moves only on squares in view),
placement keeping the suggestion, and corrections that stick.

## Known limits

- A game that draws tentative tiles exactly like played ones gives no color difference to
  detect. Such tiles are treated as played until the rack shrinks without a color change.
- After the game window is resized, results are held with "Board size changed; recalibrate"
  until you recalibrate. Recalibration starts from the last confirmed position.
- The cursor is not part of macOS screen captures. If it ever is, hovering over a square for
  more than three frames could send that square to Check tiles.
