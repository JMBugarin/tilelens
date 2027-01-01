# Limits

- **Dictionary mismatch.** The baseline is an assumption about the game's dictionary. If it
  differs, suggestions can be words the game rejects (block them) and some valid plays will be
  missing (allow them). The word list is also used to settle
  unclear letters, so a play the list lacks can make TileLens doubt a correctly read tile; the
  panel says when it changed a letter.
- **The board must be on screen.** A menu, popup or another window over the board reads as
  "Board obscured". Suggestions avoid squares TileLens sees behind the timer or rack. If the grid is
  slightly off, it can still read a square that the edge of a panel barely overlaps.
- **Things that look like tiles.** TileLens can still ask about a sign that has the shape, the
  color and the size of a tile and lies beside one. Answer **Not a tile**.
  - The answer is about one picture. If the game changes the picture much, or shows it in
    another color, TileLens can ask once more.
  - If the picture looks exactly like a letter, the answer holds only for its square and for its
    place on the screen.
  - TileLens keeps the last 40 of these answers. **Rescan** and a new calibration by hand delete
    them. A new automatic calibration keeps them.
  - The answer **Not a tile** for a rack place also holds if something then covers a part of that
    sign. So a real tile that comes to the same place later is not counted as covered while a
    cover hides much of it.
  - A board tile that an icon hides in part is not read until the icon is gone, unless it was read
    before.
  - On squares smaller than about 25 screen pixels, TileLens can leave out a tile that nothing
    covers, without a question. Suggestions avoid that square. Zoom in on the board then.
  - If the rack was hidden since the start, a row of played tiles in the lower part of the screen
    can be taken for it.
- **Something over the rack.** TileLens leaves a cut rack tile out of plays or asks about it, even
  if it read the tile before. A tile that loses only a thin line at its edge can stay in play, and
  its letter is then read like that of a whole tile. The check used pictures with something over
  138,768 drawn tiles and over 23,273 tiles of one real rack in other sizes.
  - TileLens read one drawn letter wrong without a question, on two pictures. The calibration did
    not know that letter. No letter of the real rack was wrong.
  - It did not find the 6,722 drawn tiles that were 20 pixels large in four of the six themes. It
    does not find these when nothing covers them either.
  - The panel says how many rack tiles are covered. If TileLens saw the whole rack before and
    something hides at most 85% of each tile, the number is never lower than the number of covered
    tiles that are out. This was so on all 23,293 pictures of that kind. If more is hidden, the
    number can be too low. The board can move or be zoomed under the cover, and the whole game can
    move. If the whole game or its window changes its size while something covers tiles, the number
    can be too low until they are in full view again.
  - If something in the color of the rack hides a whole tile, that tile looks played. TileLens then
    counts it again only after it was in full view, or when enough of it shows by itself.
  - At the first look TileLens does not know how many tiles there are. If something covers four or
    more of them, the number was too low on 3,264 of 7,255 pictures. The panel can then say that
    the rack is empty. If something covers one to three, it was too low on 403 of 5,497.
  - The number can be too high. TileLens can also leave out and count a whole tile beside the
    cover, mostly if the cover has the color of the tiles. With one to three tiles in the rack, the
    number was one to three too high on 55 of 8,064 pictures.
  - If only the rack changes its size, by about a tenth or more, and the board does not, TileLens
    can lose the last one or two tiles, and the panel can say that they are covered. They are back
    when the rack has a size again in which TileLens read them, unless the whole game moved in the
    meantime.
  - Two cases are known in which the last tile of the rack is lost until it is in full view again.
    If two things hide about 80% of it in two separate parts and you move the board, the panel can
    say that the rack is empty. If only this tile is left, you move it to another place of the rack
    and the rack then gets a size that it had before, the panel can say that the tile is covered.
  - An empty shape in the color of the tiles counts as a blank only if its corners are as round as
    those of the other tiles. On rack tiles smaller than 32 pixels in the picture, TileLens can
    leave out a blank that nothing covers, and the panel says that it is covered. This was so for
    16 of 624 drawn blanks. Make the game window larger then.
- **Letter keys.** The right letter can be missing from the keys, mostly on small squares.
  **All letters** always has it.
- **Blank tiles.** A blank scores zero, so a blank that is read as a normal tile makes a
  suggested score too high, and the word list cannot notice it. TileLens knows a blank by the
  color of its letter, by the color of its printed 0, or by a missing value.
  - On the [one labelled board](../benchmarks/results/real-replay.json), all 18 tiles, one of
    them a blank, were right at each size from 50% to 150%. At 45% one letter was missed. One
    blank in one game is little evidence.
  - A manual calibration that was saved before December 27, 2026 does not know the color of the
    printed values. If the letter of a blank looks like every other letter, such a calibration
    can still read it as a normal tile without a warning. Calibrate that game again. Letter
    League uses the automatic calibration and does not need this.
  - On [synthetic zoomed views](../benchmarks/results/vision.json) with panels over the board, the
    reader for automatic calibrations doubted 20 of 275 blanks. The panel asked about 15 of them,
    and the word list settled the others. No blank was shown as a normal tile.
- **Tile values.** Rack tiles show a letter's own value, which TileLens learns if it can read the
  number without a doubt. Until then it uses the value in the profile. Played tiles show
  the value they scored (premiums applied) and Letter League counts that number when the tile is
  used again, so TileLens reads it per tile. A number it cannot read falls back to the letter's
  own value, which scores such a play too low. No number is read on squares smaller than 44
  screen pixels: enlarge the game's window then. On the labelled board it reads all 14 numbers that
  differ from the letter's value at 100%, 125% and 150%. At some sizes between them it misses one.
  In a few fonts with thin or unusual digits, a number can still be read as another one.
- **Similar letters.** C, D, G, O and Q look nearly the same in a small picture. TileLens asks
  about them more often than about other letters, until it has seen each of them. Until then it
  can, in rare cases, take one for another without a question, for example a G for an O. If a panel
  hides a part of a tile, the rest can look like another letter, for example an N like an I.
- **Automatic calibration needs clear colors.** It finds the board by the colors of its squares
  and by the light lines between them. It refuses `paper`, which has nearly white squares, and
  `candy`, where white tiles look like those lines. In `harbor` a played tile looks like a rack
  tile or a button that lies over the board, so most played tiles stay unknown. The
  [table of synthetic views](vision.md#zoomed-and-covered-views) shows all three. Calibrate such a
  game by hand.
- **A small part of a packed board.** A zoomed view can show few premium squares, and a window can
  leave only a small part in view. TileLens cannot always tell which part of the board that is.
  Then it says that it cannot find the board. If a side of the view has few empty squares, the
  outer row or column can count as not seen.
- **A board that jumps.** The pattern of the board repeats every 12 squares. If only a part of
  the board is in view and it moves far between two looks, all known tiles can be out of view.
  TileLens can then take the view for the part 12 squares away. The same can happen if it moves
  while a window covers all known tiles, or if the first view of a game shows only a part of the
  board. When known tiles come into view 12 squares off, TileLens moves what it knows to the right
  squares. If only some of them are off, it forgets the tiles outside the view. In rare cases the
  view stays 12 squares off, and a part of the board can then be missing: if a play is taken back
  while you drag a near view or hold a suggestion, or if a window covers one side of a board that
  grew by about 12 squares.
- **Letter League was tested live on one machine** (macOS 26.6, Apple silicon, Discord's
  windowed and maximized view). Discord's own fullscreen could not be driven from the test
  setup; the panel, overlay and dialogs were verified over a native fullscreen window of
  another app, which is the same macOS mechanism. No blank came up in that live test.
- **Tentative tiles.** A game that draws placed-but-unplayed tiles exactly like played ones
  cannot be told apart by color. TileLens then goes by the rack: the suggestion stays while
  tiles are missing from it. A tile that you hold in your hand for more than 5 seconds, away from
  the board, counts as gone. A held suggestion stays, so your own placing never
  counts as a change. If a label appears on the board while a tile is missing from the rack,
  TileLens can take it for that tile. If the letters of your placed tiles are unclear, or if one of
  them stands alone, TileLens can take one new tile of the other player for a tile of yours. A
  held suggestion then stays until you submit or take your tiles back. If a play is taken back and
  you put a tile down less than a second later, TileLens can take your tile for a played one.
- **Placing was used in one real game so far** (December 31, 2026), where it laid 13 plays ([each
  end of the hand](../benchmarks/results/live-placing.json)). It stopped there when a laid L
  looked like an I. TileLens now accepts a laid tile that looks like a part of its letter, if the
  rack shows that this tile left it and no other tile can look the same. The first version of that
  rule laid six of the 13 plays and did not stop for this reason. The final rule is stricter and
  was tested only in our test game. How the game asks for the letter of a blank was not seen; the
  [list for the first real game](manual-verification.md#the-first-game-with-placing) says what to
  check. If the game asks with a list of letters, you choose the letter: TileLens cannot see such
  a list in a picture yet, and it does not click where it cannot see a letter. A click on a play
  moves the tiles on macOS only, and you submit the turn. Discord forbids automation of a normal
  account and can ban it for this. The setting **Place the play that you click** turns placing
  off.
- **A tile under the game's speech bubble or its play button** is not proof that it landed. If
  TileLens cannot see the square for 2 seconds after the drop, it stops and the panel asks you to
  check that square. A blank there gets no letter from TileLens. You then move the tiles that are
  left yourself, because a new click needs each square of the play in view. Discord forbids
  automation of a normal account and can ban it for this. The setting **Place the play that you
  click** turns placing off.
- **The end of a game.** When the bag is empty, the rack does not refill after your move. With
  automatic calibration, or in a game that does not highlight the last move, TileLens cannot
  know that the move is complete. It keeps the old suggestion with "Waiting for board" until
  the next player's tiles are on the board. If some of the new tiles are unclear or behind a
  panel of the game, it can wait longer. A held suggestion stays held; press **Resume tracking**
  to let it go.
- **One turn only.** TileLens maximizes this turn's score, with no strategy, rack-leave
  evaluation or opponent modeling.
