# Live loop

The live loop turns screen captures into at most one current result. A result made for an
older position is never shown.

## States

| State | Meaning |
| --- | --- |
| Reading | The board changed and is being re-read, or it has not stopped changing yet. "Waiting for board" means tiles are placed but not submitted, or a tile is being dragged. "Aligning" means the board moved (zoom, pan, resize) and is being found again. |
| Solving | The position is stable and confirmed; the search runs in the worker process. |
| Ready | The cards show the top placements for exactly the position on screen. A **banner** under the cards says when a tile is unsure or a letter was settled by the word list; the cards stay live. |
| Holding | You clicked a card (or chose it with Ctrl+Shift+1, 2 or 3). The suggestion and its ghost tiles stay frozen until the turn is over, while the tiles are [placed](overlay.md#a-click-places-the-play). On macOS TileLens moves them itself: Discord forbids automation of a normal account and can ban it for this, and the setting **Place the play that you click** turns it off. Tracking resumes by itself when the view shows another position, for example after the rack refills. |
| Check tiles | Only for what cannot be worked around: a board size change, a rack tile with no readable letter, more clear copies of a letter than the set holds. The check dialog lists the squares that need an answer. The answers count only for the position that the dialog shows: if the position or the order of the rack changed while it was open, nothing is applied. |
| Paused | Capturing is stopped and the search is cancelled. |
| Game not visible | Capture failed (often a missing permission) or the board is not in view. |

The panel names these as Tracking, Aligning, Reading rack, Calculating, Holding, Check tiles
and Board obscured, each with the action to take, as one banner under the cards. Its pill is the
only thing that animates, and only while a read or search has no result to show.

## Unclear tiles do not stop the cards

When a tile is unclear the loop works in this order before it asks anything:

1. **Remembered tiles.** Played tiles never change, so a remembered tile settles an unclear
   read of its square if the shape there can be its letter. If more tiles look as before than
   differ, it settles every unclear shape there: something then lies over a part of the tile, for
   example a score. A confirmed rack tile settles a later unclear read of the same glyph.
   In a board that the app finds itself, a number in the color of a blank is stronger. If nothing
   lies over that number and the squares have the same size as before, the panel asks about the
   tile: a blank that fades in shows a normal number at first.
2. **Word list.** Every run of two or more tiles is a word. For unclear squares (and weakly
   read letters inside a word that is not in the list) the next-best letters are tried. A letter
   is settled if it is the only one that makes all words through the square valid. If another
   candidate does so too, the tile stays unclear, unless its shape matches the letter well.
   If only the blank is in doubt, a well-read letter stays as it is.
   A letter settled this way is reported in a notice. It is not remembered: the next look
   decides again.
3. **Neighbors.** A tile always joins the others, so a lone unclear square with no tile beside
   it is part of the game's interface and is ignored without asking. A lone tile with a certain
   letter is left out too, also if it may be a blank, until another tile is beside it.
4. **Walls and questions.** What is still unclear after about 0.6 s (so animations and hover
   states can pass) is carried on: an unclear board square becomes a wall that no suggestion
   may touch, and an unclear rack tile is left out of the search. In a new position the plays
   without an unclear rack tile do not wait for the 0.6 s. The panel offers the
   likeliest letters, all letters, and "Not a tile", and the overlay rings that tile in amber;
   the compact panel shows an amber dot. One answer teaches the tile, and the next look at the
   same picture uses it. Nothing is asked while a play is held. A question belongs to the position on
   show. When that position goes, the question goes with it, and the loop asks again if the
   tile is still unclear.

## Holding a suggestion

Clicking a card selects it and holds it (`LiveController.hold_move`). While held, the loop only
follows the board's position so the ghost tiles stay aligned; it does not recompute. On macOS the
click also moves the tiles of the play from your rack to the board. Discord forbids automation of a
normal account and can ban it for this. The setting **Place the play that you click** turns placing
off: a click then only holds.

The hold ends after at least three looks in a row show a change. At least two of those looks
must show a clear change, or the change must last 5 seconds. A look that fits the held position
starts both counts over. A picture that does not change counts as a new look each time.
These things show another position:

- The rack is full and has a new letter. If the rack was never seen short, it must have two new
  letters, because one can be a misread. An unclear rack tile proves nothing here, and it does
  not hide a new clear one.
- A tile left the board or changed, or the board has a new tile that you did not place.
- The view was placed wrongly, because the pattern of the board repeats.
- Something that is hard to read does not fit the held position. This change is not clear. It must
  stay for 5 seconds, unless two looks in the same row show a clear change:
  - an unclear new tile on the board
  - an unclear rack tile that cannot be the old one
  - one new letter in a rack that was never seen short
  - a new tile while your own tiles are out of the rack, if it cannot be one of them
  - another letter on a tile that was read in a nearer view, while more tiles look as before

These things do not end it:

- a shuffle, or tiles that you take back
- a flicker of less than three looks
- one new letter that lasts less than 5 seconds, in a rack that was never seen short, while no two
  looks in the same row show a clear change
- a hand or dragged tile that hides the board
- a tile that you drag over a played one, or over up to four empty squares (2 x 2)
- a label on the board that looks like a letter, in any color, while no tile is beside it. At the
  edge of the view, a tile that you do not see can be beside it. Then the hold ends after 5 seconds.
- a letter that the word list corrected, or a newly learned tile value

If the board stays hidden for more than four seconds, the ghost tiles go and the hold stays.
A look that fails with an error stops the hand if it moves tiles, and keeps the hold. The loop starts
again without it after more than five such looks in a row, if the first of them was at least 0.5
seconds ago. Tile values that were learned during a
hold count after it. **Resume tracking** on the banner, Rescan or Pause also releases it.

A click on the held card releases the hold only if TileLens has no tile left to move: every tile of
the play lies on the board, you must choose the letter of a blank, or placing is off or not
possible. In each other case that click moves the tiles that are left from your rack to the board,
also if a shortcut or a key held the play. There is one exception: if TileLens stopped while a rack
tile can still be selected in the game, the first click moves nothing, and the panel asks you to
look at [that tile](overlay.md#a-click-places-the-play). Discord forbids automation of a normal account and can
ban it for this. The setting **Place the play that you click** turns placing off.

Every start and release is written, with its reason, to `events.log` in the data folder
(`~/Library/Application Support/tilelens/` on macOS), so an unexpected release can be traced.

## Per tick

1. **Capture.** The selected region is captured 8 to 12 times a second (10 by default).
   After two quiet seconds it drops to four times a second in Ready and Check tiles, and to
   twice a second while the game is not visible. The first change brings the full rate back.
   While it waits for the first plays it looks every 40 ms, so a finished result does not wait.
   The longer list of plays wakes it through the result pipe, or is looked for every 40 ms where
   there is no pipe to watch. A failed look is not repeated before the usual pause. Naming an
   unclear tile, Rescan, Resume and letting go of a held play make it look at once. Frames are
   never written to disk.
2. **Change check.** A cheap pixel diff runs over the board and rack only. The timer, chat and
   anything else outside them never matter, and masked rectangles inside them are ignored
   too. The watched area is set again for a frame of another size, for example after you select
   another region or change the resolution of the display. The diff is taken from the last frame
   that counted as changed, so the small steps of a slow fade add up. If nothing changed and the
   state has settled, nothing else happens, with two exceptions for a board that TileLens finds
   itself. Where a window or panel lies over the board, or was a moment ago, a changed square is
   read only when its new picture stays for a second look, so the loop looks once more. And 0.8
   seconds after the last change it looks again, because the edges of a growing board are
   measured only every 0.7 seconds.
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
     shrunk) show "Waiting for board". The loop does not search the board without them, also if
     the player says in the check dialog that a tile is not submitted. A shape with an unclear
     letter in one of these colors can also be a label, or a square under the tile in your hand.
     So such shapes count only if they are new, a tile left the rack, and the rack misses one for
     each of them.
   - In the first look at a game nothing is new. An unclear shape with the tentative color then
     counts if another shape is beside it, or if nobody has played yet. A shape in an unknown
     color leads to a question if a played tile is beside it.
   - A rack with fewer tiles than the confirmed one also shows "Waiting for board" if nothing
     else changed. When the missing tiles are on the board, the loop waits until they are
     submitted or taken back. When they are not there, or one of them lies over a played tile,
     they are in the player's hand; after 5 seconds the loop accepts the short rack. Unclear rack
     tiles count too.
   - A new tile on the board counts as a missing one only if it shows a letter that left the
     rack. If only the blank status or color is in doubt, a tile beside another shape can
     come only from that letter or a blank. The reader's other guesses do not count.
     A blank, a tile with an unclear letter on the board, and a rack tile that was unclear
     in the confirmed position can be any letter. That rack tile is still the same one if an
     unclear tile in the rack can be it. Other unclear tiles in the rack prove nothing, because your hand
     can cover a part of them. A new tile that does not match is someone else's move, so the old
     plays go on that same frame.
   - The tile in your hand can lie over 2 x 2 squares. If the letter on one of them is unclear,
     and was not so while all tiles were in the rack, the unclear squares and at most one clear
     letter there count as one tile. That letter proves nothing: the edge of a tile can look like
     an I. If these squares were empty, the loop waits with the old plays for as long as the tile
     lies there. If two tiles are out of the rack, one of them can lie under the other.
   - The reader can also say that something lies over these squares, and read no letter there. It
     is the tile in your hand if it is new, if it lies over 2 x 2 squares at most, and if the rack
     misses a tile that is not on the board. The loop then waits for up to 15 seconds. After that,
     it is more likely a sign of the game over a played tile.
     A tile that you laid can also look like that. It has the color and the size of a rack tile. If
     such things over squares that were empty explain all missing tiles, the loop waits for as
     long as they lie there.
   - The rack can still show the tile that you hold. If what lies over an empty square has the color
     and the size of a rack tile, and nothing else changed, the loop also waits for up to 15
     seconds. After that, it looks for plays that leave that square out.
   - When the bag is empty, the rack stays short after a submit. The position then moves on if
     the new tiles, and no others, have the highlight of the last move.
   - Anything uncertain is worked around as described above; only what cannot be goes to
     Check tiles.
   - Otherwise the position is confirmed.
6. **Identify.** The position ID is a hash of the board letters and blank flags, the printed
   numbers that change a score, the board's edges, the rack multiset, the letter values, the
   profile fingerprint and the word-list version. Complete results are cached by
   that ID, so recalling tiles or shuffling the rack shows the cached result again without a
   new search.
7. **Search.**
   - The worker process (`ProcessSolver`) runs one search at a time and holds at most one
     waiting position.
   - A newer position cancels the running search through a shared generation counter.
   - Each result carries its position ID. A result is shown only while the loop is still
     solving that same ID, and every other result is dropped.
   - The first search finds the best three plays. A second one then finds the best 30, while the
     three are already on show. Its list replaces the three only while the panel still shows that
     position, also while a play is held or placed. The first three stay the same. If the second
     search is cut short, the list keeps the first three in front and says "best found so far".
     If a newer position stopped it, it runs again when the old position returns.

## Zoomed and partial views

With a profile that has an `[appearance]` section and an automatic calibration, the board is
found by color on every frame where it moved. No region is used: the whole display that shows
the board is captured (calibration tries each display and keeps the one where the board is
found), and the rack is looked for across the lower part of it. If the board is on no display,
TileLens stays on the display that it used. The change check then covers the whole capture.

- **Squares out of view** are remembered from earlier views and kept while nothing can have
  changed where you cannot see:
  - after your own move (the rack changed), the others move next, possibly out of view, so
    remembered squares are dropped;
  - a change in view that you did not make starts a new record, and panning or zooming fills
    it in;
  - an unclear new tile is such a change too. Its square stays a wall, also when it was empty
    the last time.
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
  panel then says the suggestion stays until submit. If the known tile is clear again and then
  unclear again, the 0.6 s start again. A contradiction clears it on that frame: a
  tile that vanished, a tile that changed while the rack is complete, a new letter in the rack,
  a new tile while the rack is unchanged (someone else moved), or a newly highlighted tile
  (just played). While the rack is short, a tile that changed is under the player's hand.
- **Revealed squares.** When panning reveals squares that were unknown and the board gains
  only those, the search runs again in the background and the old result stays until the new
  one is ready.
- **Remembered tiles** settle a read of the same square when it is unclear, or when it is a
  lookalike at another zoom (G read as O). A lookalike has the remembered letter as one of its
  candidates, and the look that remembered it matched it better. At the same zoom a clear other
  letter is another tile. A clear lookalike can also belong to another game. It counts as
  unclear, unless more tiles in view look as before than differ. Then the word list decides, or
  the panel asks which of the two letters it is.
- **Printed numbers.** A played tile shows what it scored, and that number counts when the tile
  is used again. From afar it is too small to read. When a zoom makes it readable, the scores
  change, so the loop searches again and shows "Updating" until the new plays are there. This
  search goes on while you place your tiles. A number that was read once stays with its tile
  while it cannot be read, but not when the tile is in doubt. A number must fit the
  value of its letter. When TileLens learns another value from the rack, it reads the numbers
  again, and squares out of view are unknown until you show them.

## Another game

A played tile never leaves its square, and its letter and its number never change. The loop
compares each look with the tiles that it knows, before those tiles settle anything. It takes the
board for another one (a new game, or a play that was taken back) when three looks in a row show
one of these:

- A known tile's square is empty, or the tile there is not submitted.
- A tile clearly shows another letter or another number. A tile that may be a blank counts too,
  if its letter is clear.
- At least as many tiles differ from the known ones as are the same. This also counts signs that
  prove nothing alone:
  - an unclear shape that cannot be the known letter
  - a similar letter at another zoom
  - the square of an unclear tile, if it clearly shows a letter that the tile could not be
  - that square, if it is empty now and there is another sign, because something else than a tile
    can pass over a square

The loop then forgets the known tiles, the answers for squares, the numbers and the open question.
It reads the same picture again without them.

**The player's hand.** The loop knows which tiles the player has. A tile that left the rack and is
not on the board can be in the hand, and it can lie over a played one:

- The played tile is still there, and the loop reads it as before. For this, at least two other
  tiles must look as before. Each changed square needs its own tile in the hand, and it must show
  one of the player's tiles. The rack must have no tile that is new to the loop.
- Otherwise the loop checks if all that is new can be the player's tiles. If so, a changed square
  is no proof for 5 seconds. After that, the loop takes the board for another one.
- The tile in the hand can cover a part of up to 2 x 2 squares. If one of them has an unclear
  letter that was not so while all tiles were in the rack, the unclear squares and at most one
  clear letter there count as one tile, and that letter proves nothing.
- A new letter on these squares can be a part of the tile in the hand. So the loop does not
  remember it as a played tile while a tile is out of the rack.
- An unclear shape proves nothing while the rack misses a tile, also if the rack was filled again
  or an opponent plays at the same time.

**The place of the board.** The board of Letter League repeats its pattern, so a view of a part of
it can fit at several places. A new game does not move the board, and a play that was taken back
does not move it either. So the loop keeps the last place, and it can place a near view without
known tiles. After a view was placed wrongly, the known tiles turn up some periods off. The loop
then moves the tiles, answers and numbers that it knows to the right squares. If only the tiles
out of view turn up that far off, it starts without them. The tiles of the old game can put the
first look at a new one in the wrong place. So when a new game starts, the loop goes back to the
place of the last confirmed look. On an empty board the [star on the start square](vision.md)
shows a wrong place. The next look then finds the board without the old tiles and the old place.

Answers and numbers also go when a confirmed look shows their square empty. Numbers can come from
looks that were never confirmed, for example of a board that was in view for a moment. They go as
soon as one of their tiles is gone. A look confirms the number of a tile only if it shows the tile
clearly. It is not enough that the word list settles the letter.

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

`tests/test_random_events.py` plays random games without pictures (`tests/livegame.py`). The
events are plays by both sides, draws, exchanges, undos, lifted tiles, held cards, answers, zooms,
unclear tiles, a covered board, pauses and new games. The games run with changing and with equal
frames, and with both kinds of reader. For the calibrated reader, the board also changes its size,
and the check dialog is open while the game goes on. A second set of games adds these events:

- a play that is taken back in a near view
- a small movement of the board
- a label that looks a little like a letter
- a tile in the hand that lies exactly over a played one, whose letter must stay
- a tile that is dragged over up to 2 x 2 squares and leaves a part of them in view, or rests on
  empty squares for 6 seconds, while the plays must stay
- a known tile that is unclear for 0.4 seconds, three times, while the plays must stay

After each game the view stays still until the loop must have settled. Then the player must see
what a new loop shows that only saw the last view. The test permits only these differences:

- An answer of the player that still applies, and a tile or number that was read clearly in
  another view of the same board. After a play is taken back, the loop can have forgotten those
  tiles and numbers.
- An unclear tile that is taken for the known one, while nothing in view tells the games apart.
- A question about a clear tile that can also be the known one, seen at another zoom.
- A known tile, while its square shows the letter of the tile in the player's hand.
- The plays from before, while the player's tiles are out of the rack and on the board. A new label
  can look like one of them, and an unclear tile that was alone can look like a label.
- A held play, while the view fits its position, or while one tile in the hand can explain the
  unclear squares.
- A question that is asked again although it was answered, if a new loop would ask it too.
- A position that the player checked, while the reader still warns about it.

`tests/test_hold.py` has one test for each rule above, `tests/test_check_window.py` tests the
check dialog, `tests/test_growth.py` tests the place and the edges of the board, and
`tests/test_real_board.py` tests the numbers and answers on a picture of the real game.

`tests/test_tracking.py` covers memory rules, zooming in on a confirmed board (same result, no
new search), a pan and zoom path during which the result never leaves Ready, a new tile in
view clearing the result at once, a change while zoomed in (moves only on squares in view),
placement keeping the suggestion, and corrections that stick.

## Known limits

- A game that draws tentative tiles exactly like played ones gives no color difference to
  detect. Such tiles are treated as played until the rack shrinks without a color change.
- With a calibration by hand, no result shows after the game window is resized. The panel says
  "Board size changed; recalibrate" until you recalibrate or the window has its old size again.
  Recalibration starts from the last confirmed position.
- An unclear tile that can be the known one is taken for it. So is a clear lookalike at another
  zoom, if more tiles in view look as before than differ. A blank and a normal tile with the same
  letter are lookalikes too. If another game has such a tile on the same square, and nothing else
  in view differs, the loop cannot tell the games apart.
- A game that is in view for less than three looks can go unseen. If the next game then has the
  same letters on the same squares, it keeps the numbers of the one before.
- An opponent can play the same letter that you hold in your hand. The loop can then take the new
  tile for yours, and the old plays stay until your tile is back in the rack. If a play was taken
  back and that letter is now on the square of a known tile, the loop keeps the known tile until
  then.
- When two or more tiles are out of the rack, an opponent can play two clear letters beside
  an unclear one in the same 2 x 2 block. The loop can take both letters for parts of the tile
  in your hand and keep the old plays while the tiles are out.
- With an empty bag, a submitted play looks like tiles that are only placed, if the game does not
  highlight the last move. The loop then says "Waiting for board" until the board or the rack
  changes. An unclear tile that had no tile beside it counts as a label there.
- A letter that looks like another letter from afar, without a doubt, ends a held play after 5
  seconds.
- The first look at a board can come while a tile in your hand lies over it. Then the loop does not
  know that a tile is out of the rack. A part of that tile can look like a letter. If the played
  tile below it is unclear, the loop keeps the wrong letter until it sees the played tile clearly.
- While a tile is in your hand, a new lone shape that looks a little like a letter can be taken for
  that tile. The plays for all your tiles then stay until the tile is back in the rack or on the
  board.
- The loop can confirm a rack while one of your tiles is out of it, for example in your hand beside
  the window. If you then place that tile and its letter is unclear, the tile counts as a label. Its
  square is a wall, and the plays for the rest of the rack stay until the letter is clear.
- While a tile is out of your rack, an opponent's new tile that may be a blank, or that has an
  unknown color, ends the old plays only if a tile beside it can be read. At the edge of a zoomed
  view, or with your hand over that tile, the old plays stay until it can be read.
- Two rack tiles can look the same to the reader, for example two unclear tiles with the same best
  guess. If only these two change places while the check dialog is open, the loop does not see it.
  The answers can then teach the wrong letter for both tiles.
- If a warning is gone for one look in the same moment as a shuffle, the check goes away. The loop
  shows plays for about a second and then asks again.
- With more than two players, someone can play out of view after the move that you saw. The panel
  can then say "Partial view, tracking" although a square out of view changed.
- The cursor is not part of macOS screen captures. If it ever is, hovering over a square for
  more than three frames could send that square to Check tiles.
