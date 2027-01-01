# Panel, overlay and windows

The look is described in [design-system.md](design-system.md). This page says what each window
shows and does while a game is on.

## Results panel

A small pane of glass floats beside the board. It never takes focus, so the game keeps the
keyboard. It is placed on the side of the board and rack with the most free room (right, left,
below, above), keeps that side unless another is clearly better so it does not hop, and scales
a little with the height of the game window. Drag it anywhere: the position is saved relative
to the capture region, so it follows the game window. The overflow menu has **Move beside the
board** once it was dragged, and **Compact view** (a single play with arrows) is remembered.

- **Header:** the app mark, a status pill (Tracking, Aligning, Reading rack, Calculating,
  Holding, Check tiles, Board obscured, Paused, Setup, No capture), pause, compact view and the
  overflow menu. The menu holds Pause or Resume, Rescan, Check tiles, Calibrate, Settings and
  the shortcuts.
- **Three cards:** rank, word, total score, starting square with direction and tile count. The
  selected card also shows the per-word breakdown, crossing words and blanks. The pointer over a
  card shows that play on the board; when it leaves, the play that was on show comes back. A
  card click [places the play](#a-click-places-the-play) and **holds** it: nothing is recomputed
  until the turn is over, and tracking resumes by itself when your rack refills. Press Resume
  tracking to let go early. A click on the held card moves the tiles that are left, and it lets go
  only if none is left or placing is off. The arrows of the compact view hold the next play and
  place nothing; a click on its word places it. Discord forbids automation of a normal account and
  can ban it for this. To keep a click from moving tiles, turn off **Place the play that you
  click** in the settings.
- **More plays:** the arrows above the cards replace the three cards with the next or the previous
  three plays by score, up to play 30. The text between them says which plays are on show, for
  example `4 to 6`. An arrow is off when there is no page on its side. The board then shows the
  first play of the new page. A held play stays held and on the board while you look at other
  pages, and a click on another play places and holds that one. A new position starts at the
  first page. The arrows of the compact view step through the same list, one play at a time.
  Placing is automation: Discord forbids automation of a normal account and can ban it for this.
  With **Place the play that you click** off in the settings, a click only holds.
- **One banner at a time** for what needs you: an unsure tile, a partial view, a hold, a
  calibration problem, or no Screen Recording permission. The action is a button on the banner.
- **Unsure tile:** the cards stay live and the banner names the tile. Up to five letter keys
  under the cards offer what it can be, the likeliest first ("C blank" is a blank that shows a
  C). Two more keys are always there:
  - **All letters** puts A to Z in the place of the cards, and the blank. On the board it also
    has each letter as a blank tile. **Show plays** brings the cards back.
  - **Not a tile** is the answer when the game drew something that is no tile. The square then
    counts as empty, or the place in the rack as no tile, and the search runs again.

  Each answer needs one or two clicks. The panel never takes the focus for it. The compact view
  does not ask: it shows an amber dot, and the full view has the question.
- **Before the game is learned,** a short checklist replaces the cards: allow screen capture,
  choose a word list, open the game. Each row turns into a check mark and has one button.
- **Footer:** how old the result is and the shortcut hint.

Nothing in the panel loops while a result is showing. Changes take at most 180 ms and are
instant with **Reduce motion**. The status spinner only runs while a read or search has no result
yet.

## Overlay

The overlay is a frameless, transparent, always-on-top window exactly over the capture region.
It ignores all input (`WindowTransparentForInput` and transparent mouse events). A play that it
shows is not on the game's board: only a click on the play's card
[moves tiles](#a-click-places-the-play). Discord forbids automation of a normal account and can ban
it for this. To keep a click from moving tiles, turn off **Place the play that you click** in the
settings. The overlay stays visible when another app (the game) is clicked: macOS normally hides an
app's tool windows when the app is not frontmost, and TileLens turns that off.

It draws only what the suggested play adds:

- **Ghost tiles** for the selected play: smoked glass with a light rim, so they differ from
  every tile and premium colour of the board, with the letter and its point value. A blank's
  letter is marked. Tiles sit exactly on their squares at any window size, display scale or
  zoom, because the squares come from the grid found in the newest frame.
- **A soft bar** under the letters already on the board that the word runs through.
- **One score tag** beside the play: `+34 pts`, and its place in the whole list when there is a
  choice, for example `4 of 30`. It keeps off the game's own tiles when it can.
- **Guides** (board corner brackets, the rack outline and a short label) flash for 180 ms when
  the lock changes (the board was found again, moved or resized, the rack was read) and fade
  out after 1.4 s. They stay only while something needs attention: a partial view, a view being
  tracked from memory, or a rack that is not fully read. The **Alignment guides** setting is
  Automatic, Always or Off.
- **One soft amber ring** around the tile the panel is asking about.

Tiles that were read are never highlighted, in any colour. The overlay does not mark what
was recognized.

While a click [places the play](#a-click-places-the-play), the ghost tiles, the bar and the tag are
hidden, so only the game's own tiles are on the board. They come back if TileLens stops before
every tile is laid.

Hiding the suggestions (the **Show suggestions on the board** switch, or Ctrl+Shift+H) removes
the ghost tiles and the tag and leaves the guides to the setting above.

## A click places the play

> Discord forbids automation of a normal account and can ban it for this. To keep the mouse to
> yourself, turn off **Place the play that you click** in the settings. A click then only holds
> the play. Placing was used in one real game so far.

A click on a card holds the play and moves its new tiles from your rack to their squares, the
lowest first and blanks last. Then TileLens stops. You submit the turn: TileLens never presses the
game's play button, and it confirms nothing except the letter of a blank. Shortcuts and arrows only
show and hold a play. They never move a tile, and they change nothing while tiles move.

**What counts as a click.** The left button alone goes down and comes up on the same card. In the
compact view both happen on the letters of the word. The free room beside the word, the line below
it and the rest of the bar place nothing: there you take the bar to move it. When the button comes
up, the card must still show the same play of the same position. If the card got another play in
between, also for a moment, nothing is placed. The same applies if the panel moved away from under
the pointer or went out of view, or if a menu or modal dialog opens, even briefly. If a dialog
takes the release, that click is over: a button that then goes down on an arrow or on another part
of the panel places nothing, wherever it comes up. The right and the middle button place nothing.
A key on a card (Space, Return or Enter) shows and holds its play as a shortcut does.

The first tile moves 0.25 seconds after the click. Until then the panel takes a second click, so a
double-click does not reach the game. A click on another card in that time chooses that play.
TileLens watches you from the click on, not from the first tile: if you press Escape, press a
mouse button outside TileLens or move more than eight points from the click, even if you come
back, no tile moves and the pointer stays
where you left it. If the plays, the board or the rack change in that time, no tile moves either,
and the panel asks you to click the play again.

**Before the first tile** the newest frame must show the position that the play was found for. A
square counts as unchanged if it looks the same to the reader as it did then, also if TileLens
dropped or corrected that letter.
Each square of the play and each rack tile that it needs must be in view, and the game must be the
window at each of these places, with no panel of TileLens over it. The game must also be the app in
front. Something can cover a part of a rack tile that the play does not need, before the first tile
or later: the tiles of the play move all the same. If such a tile goes out of view completely while
tiles move, TileLens takes it for a tile that you laid, and stops. If a tile of your rack lies on a
square outside the play, no tile moves and the panel asks you to take it back.
This check does not work if played tiles look like rack tiles and TileLens cannot read them.

**Before each press, drop, click and letter key** TileLens checks again, in that same moment: you
touched nothing since your click, the game is the app in front, the game is the window under the
pointer, and no panel of TileLens lies over it. A look at the game that is newer than the last
movement of the pointer must show the position of the play. For a pickup it must show the letter of
this tile under the pointer. For a drop it must show the square of this tile under the pointer. The
pointer is on a tile or a square if it is not farther from the middle than a quarter of its width.
A tile that the look shows on that square is another tile, and TileLens stops, also if the tile is
hard to read or a blank. In a drag this holds while the tile in the hand is more than two squares
away. When it is nearer, the look shows the tile in the hand there. So a tile that comes then is
not noticed if it is hard to read or has the same letter. The game puts the tile of the hand back
in the rack, and TileLens stops after that.
If the rack changed its order, the pointer goes to the new place of the tile. If the board moved a
little, the pointer goes to the new place of the square. A little is at most a fifth of a square
and at most 3 % in size, measured at the first square in view and against the first look of this
click. If the board moved more, TileLens stops. If a check fails for half a second, TileLens stops
too. Then it sends nothing more to the game: a tile in the hand goes back to the rack, also when
the board is out of view.

**Each tile** trails behind the pointer in Letter League, and it drops on the square under its own
middle. So TileLens holds the button for at least 0.15 seconds, until a look at the game shows the
tile on its square, and for at most 0.8 seconds.

**After each tile** TileLens looks at the game again and plans the rest from what it sees. So a
rack that closes its gaps, two equal letters or a tile of the play that you laid yourself need no
special care. A tile counts as laid only when a look shows it out of the rack and on its square. A
shorter rack alone is no proof. A letter on the square alone is no proof either: if more letters
of the play show on their squares than tiles left the rack, TileLens waits half a second for a
look that agrees, and then it stops. A rack tile that something covers in part is still in the
rack, also if TileLens cannot read it. The game's outlines, puffs, speech bubble and growing play
button can hide the square: TileLens waits up to 2 seconds for it. If the square is still hidden
then, TileLens stops, and the panel asks you to check that square in the game. It does not say
that the word is on the board. A tile that a look showed on its square stays laid if something
hides it later, as long as the rack agrees. A tile that the game puts back in the rack gets one
more try.

A laid tile can read as another letter, for example an L as an I when its foot is hidden. TileLens
takes it for the right tile only if all of these are true: the letter that shows can be a part of the
right one, TileLens reads the whole rack, the right tile left the rack, and no tile with the letter
that shows left the rack without a square of its own. For a tile that
you laid, or that an earlier click laid, one more thing must be true: no other tile that left the
rack can look like the letter that shows, for example an I, an E or a blank for an I. A blank with
another letter always stops it.

**If something is not as expected,** TileLens stops, puts the pointer back where it was, and the
panel says why. A reason that lasts less than half a second is an effect of the game and stops
nothing. Click the card again to go on with the tiles that are left.

If a release fails repeatedly, the panel warns that the mouse button may still be down.
TileLens retries at the return point and waits for a successful release before moving the pointer
home or accepting another play. It tries again on quit, then stops retrying.
No program can guarantee a release if the system keeps refusing it.

**You stop it** when you move the mouse, press Escape or press a mouse button, and when the board
moves. The second half of a double click does not start it again. TileLens knows a move of the mouse from the place of the pointer: it stops when the pointer
is more than 8 points from where TileLens put it. A finger that leaves the mouse moves it less.
While the pointer travels, its two places before count too, because the system can show the
pointer late. Before each press, drop, click and letter key only the last place counts.
A tile in the air goes back to its place in the rack first, which takes about 0.7 seconds. If the
rack moved too, the other rack tiles or the board tell where that place is now. If no look shows the
board any more, the last look that showed it tells the place. TileLens does not see a move of the
board after that look: the tile then goes to a place where the rack was. The other tiles can change
their places at the same time, and a place that they tell can then lie on a square. So if that place
is not between two rack tiles and the board can lie there, TileLens lets the tile go on the place of
another rack tile: the rack is there. The last tile has no others beside it. If the board lies under
its old place now, TileLens holds the tile over the middle of the board for half a second and looks
at that place. A square in view there shows that the rack moved with the board. No square in view
shows that the rack is still there. If TileLens cannot tell, it lets the tile go beside the board,
and from there it goes back to the rack too. TileLens then looks for the rack where it was, because
you can pan and zoom the board alone, and beside the board, because the whole window can move. So
the next click goes on.

A game with `placing.tiles = "click"` holds a rack tile selected after the first click on it. If
TileLens stops at that moment, it sends no second click: the panel names the tile and asks you to
click it once in the game, which puts it back. TileLens cannot see that selection in a picture of
the game: the test games draw a selected tile like each other tile, and how a real game marks it
was not seen. So the next click on a card moves nothing: the panel asks you to look at that tile
first. The click after that starts the work, if it comes at least 0.25 seconds later: the second
half of a double-click answers nothing. A new position on the board ends this question. A change of
the settings or the calibration does not.

**A click on a held play** places it or goes on, but the first click after a rack tile stayed
selected only asks about that tile. A click lets go of the play if every tile lies on the board, if
you must choose the letter of a blank, or if placing is off or not possible.

**A blank** scores nothing, so it is not the same as another tile of its letter. If a look shows
a blank on a square where the play has another tile, TileLens moves nothing, and the panel asks
you to take the blank back. A look that cannot tell a blank with a letter from another tile does
not notice this: the reader for automatic calibrations cannot tell it for the tiles of an open
turn.

**A blank** needs its letter. TileLens gives it only after a look shows the blank on its square. By
default it presses the key of the letter. A profile can name
the game's list of letters instead, or leave the choice to you: see
[`placing`](profile-format.md). TileLens clicks in that list only if a look shows the letter
there, and no reader shows the list yet: the panel then asks you to choose the letter. If the
letter does not show on the tile, or the tile looks the same as before, the panel asks you to
choose it in the game. TileLens gives no letter if you gave it first, or if the game put the blank
back in the rack: then it lays the blank once more. If a blank is hard to read and TileLens did not
give its letter in this run, for example after a stop, the panel asks you to check that letter.

**Permission.** macOS needs the Accessibility permission for this, for the app that launches
TileLens. Without it a click only holds the play. The panel says so once and has a button that
opens the correct page of the system settings. On other systems TileLens does not place tiles.

The plan is a pure function in `src/tilelens/placing/plan.py`; `placer.py` carries it out and
`macos.py` sends the events. `ViewReader.laid()` sees the tiles of an open turn, which look like
rack tiles. The tests use `src/tilelens/synth/lively.py`, a test game that trails, raises and covers
tiles as a recording of a real game shows.

A tile takes a median 0.96 seconds and at worst 1.9 seconds, the letter of a blank included. A
play of five tiles takes a median 5.9 seconds from the click, and at worst 6.3. This is from 300
plays in that test game (December 30, 2026), on a simulated clock with 40 ms for each look at the
game. The look before each press and each drop costs about 0.06 seconds for each tile.

## Settings window

A sheet of glass that takes focus, opened from the tray, the panel menu or the first run. The
first run shows the checklist (screen capture, word list, game area, learning the game) and
**Show all settings** skips it. After that it has Status, Preview, Overlay (capture mode,
guides, suggestions, placing, compact panel, panel position), Appearance (Auto, Light or Dark, Reduce
motion), Game (profile, word list, region), Shortcuts, Calibration and Diagnostics. Settings
apply at once and are saved on every change. Confirmations such as "Region saved" or "Word list
changed" appear as short toasts under the panel; anything that has to stay until it is dealt
with is a banner.

Shortcuts work while a TileLens window is in front. The panel does not take focus, so while the
game is in front the cards are chosen by clicking. System-wide hotkeys are not implemented.
A shortcut only shows and holds a play, and a click also moves its tiles. Discord forbids
automation of a normal account and can ban it for this. The setting **Place the play that you
click** turns placing off.

| Action | Default |
| --- | --- |
| Pause or resume | Ctrl+Shift+P |
| Rescan | Ctrl+Shift+R |
| Hide suggestions | Ctrl+Shift+H |
| Next play | Ctrl+Shift+N |
| Choose play 1, 2 or 3 | Ctrl+Shift+1, 2, 3 |
| Check tiles | Ctrl+Shift+C |
| Recalibrate | Ctrl+Shift+K |

## Dialogs

Calibration, automatic calibration, check tiles and the region selector use the same sheet,
header, buttons and inputs. The check dialog lists only the squares that are unclear, with the
guess highlighted and the other candidates as keys, and the rack. Apply is enabled once every
square without a guess has an answer. **Not a tile** is a key on each row and beside the rack. In
the rack field, a dash is a place without a tile and a question mark is a blank. The calibration pictures outline the board once and
number the rack tiles; they mark no individual square.

## Windows that float over the game

Every window TileLens owns (panel and its menu, overlay, settings sheet, dialogs, toasts) is
given a native blur behind the glass where the platform has one (`NSVisualEffectView` on
macOS, acrylic on Windows) and a more opaque body where it does not. On each show the session
puts the window over other apps' full-screen Spaces on every Space and, in `exclude` mode,
out of screen capture, before the blur is requested; the three are independent and are checked
together in `tests/test_session_wiring.py` on real Cocoa windows. Light or dark and the fill
strength follow the brightness and detail of the game behind the panel, sampled from the newest
frame at most once a second; when the panel sits outside the captured region the system
appearance is kept. macOS keeps ordinary Qt tool windows out of other apps' full-screen Spaces,
so the windows get the non-activating panel style that lets them in.

Positions come from the grid found in the latest frame, scaled from captured pixels to
screen points. Retina capture is twice the point size, and the transform is recomputed when
displays are added or removed, change geometry or change scale.

### Keeping the overlay out of what is read

On macOS every capture is built from the windows of other apps only, so the overlay, the glass
panel, the control window and any open dialog are never in a capture, whatever the window's
sharing setting does on a given macOS version. The modes below remain as a second layer.

| Mode (setting) | How | Cost |
| --- | --- | --- |
| `exclude` (default, "Hidden from capture") | Sets the macOS window sharing type to none through pyobjc so screen captures skip the overlay. | None. If setting it fails, TileLens switches to `suppress` and says so. |
| `suppress` ("Hide while capturing") | Sets the overlay's opacity to zero for the moment of each capture. | Per capture, the overlay was hidden for under 50 ms in tests. Visible flicker on a real screen has not been measured. |
| `panel_only` ("Panel only") | No overlay; the panel is the only interface and shows no board preview. | None |

Tested:

- The overlay window's sharing type is set to none in a real Cocoa window.
- In two 40-event runs with real screen capture on macOS 26.6 (December 28, 2026), the overlay
  drew ghost tiles over the fake game window and never showed up in 280 sampled captures.
- An overlay that leaks into a capture is never read as played tiles. Its squares come back
  uncertain or in an unknown tile color, so a leak can only cause Check tiles, never a wrong
  position.
- In `suppress` mode the overlay is hidden for every capture and restored afterwards.

Not verified:

- other macOS versions, where capture exclusion may behave differently;
- how much on-screen flicker `suppress` mode causes, since only how long the overlay stays
  hidden was measured.

See the manual checklist in `docs/manual-verification.md`.

## Windows over the board

Other windows (the Discord frame, the game's own panels, TileLens's panel when it is not excluded
from capture) are never read as tiles. Dark colors are not tile colors, a square that keeps
reading as something other than a tile is remembered as an obstruction and skipped, and only
letters that form valid words are learned into the calibration. A calibration poisoned by an
earlier version is cleaned on load.
