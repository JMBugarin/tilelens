# Permissions and manual verification

## Screen Recording permission (macOS)

TileLens reads the screen through macOS screen capture, which needs the Screen Recording
permission for the app that launches it. That is your terminal when you use `uv run tilelens`,
or TileLens.app for the packaged build.

1. Run `uv run tilelens doctor`. It prints `screen capture granted`, `denied` or `unknown`,
   along with versions and data folders.
2. If it is denied, open **System Settings > Privacy & Security > Screen & System Audio
   Recording** and turn on your terminal (Terminal, iTerm, or the editor you launch from) or
   TileLens.app.
3. Quit and reopen that app. macOS only applies the change to new processes.

While the permission is missing, TileLens shows **Game not visible: Screen Recording permission
is missing**, asks macOS to show its prompt once, and captures nothing. It checks again every
two seconds, so granting it while TileLens is open is picked up after a relaunch of the
terminal.

## Accessibility permission (macOS)

TileLens needs it only to [put a play on the board](overlay.md#a-click-places-the-play). Without it
a click on a play holds the play and moves nothing. Discord forbids automation of a normal account
and can ban it for this. With **Place the play that you click** off in the settings, TileLens moves
no tile and does not ask for this permission.

1. Click a play. macOS asks once, and the panel has an **Open Settings** button.
2. In **System Settings > Privacy & Security > Accessibility**, turn on the app that launches
   TileLens: your terminal, or TileLens.app.
3. Click the play again. If nothing moves, quit and reopen that app.

## What was verified during development

On an Apple M5 Pro with macOS 26.6 and Python 3.13.16:

- **Real screen capture.** With Screen Recording granted to the launching terminal, a capture
  of the fake game window matched the rendered frame to a mean pixel difference of 1.2.
- **Overlay exclusion.** In two 40-event on-screen runs with the overlay drawing ghost tiles
  (December 28, 2026, `929ae90`), sampled captures of the ghost-tile squares matched the game's
  own frame to within a mean difference of 5.2 over 280 checks. The overlay was not in the
  capture.
- **On-screen latency.** The slower of the two runs measured 252 ms median, 294 ms p95 and
  388 ms worst over 20 position changes. The other measured 197, 288 and 302 ms over 23. No
  stale result was shown, and every change got its result.
- **A bug found on screen.** An earlier on-screen run found a rack letter misread silently. It
  is fixed and covered by tests.
- **Sharing type.** A real Cocoa overlay window reported sharing type "none" after
  `exclude_from_capture`.

## The first game with placing

Discord forbids automation of a normal account and can ban it for this. Use a private game. So far
placing was used in one real game, where it laid 13 plays. You submit each turn yourself. The setting **Place the
play that you click** turns placing off.

Try it without Discord first: `uv run tilelens demo`, then click a card. The tiles must move from
the rack to the board of the fake game.

Then, in the real game, on your turn:

1. **Hover.** Point at each card while the game has the focus. The board shows that play. Point
   away: the play that was on show comes back.
2. **A play without a blank.** Click its card and take your hand off the mouse. Each tile must
   land on its ghost tile, the pointer must go back, and the game must not submit the play.
   Outlines and flying pieces must not stop it. If the larger PLAY button or the speech bubble
   hides a square that just got a tile, the panel must ask you to check that square. Measure a
   play of five tiles: about six seconds is normal.
   - If no tile leaves the rack, set `tiles = "click"` under `[placing]` in the profile and try
     again.
   - If the panel says that a tile did not land although it did, note the text.
3. **Your turn to submit.** Press the game's play button. The panel must resume by itself when your
   rack refills.
4. **Stop.** Click a card and move the mouse while a tile is in the air. The tile must go back to
   the rack, and no tile may stick to the pointer. Do the same with Escape and with a mouse button.
   Click the card again: the other tiles must follow.
5. **Double-click** a card. The tiles must move as after one click, and the game must not react to
   the second one.
6. **A tile of your own.** Lay one tile beside the play by hand, then click a card. No tile may
   move, and the panel must ask you to take yours back.
7. **A play with a blank.** Look at how the game asks for the letter. TileLens presses the key of
   the letter. If the game does not take it, choose the letter yourself, and set `blank = "ask"`
   in the profile. If the game shows a
   [list of letters](profile-format.md#a-list-of-letters-for-blanks), note how it looks: TileLens
   does not click in a list that it cannot see.
8. **Two equal letters** in one play, and a zoomed board. Each tile must land on its square.
9. **Off.** Turn off **Place the play that you click** in the settings. A click must only hold.

## Please verify by hand

1. **Permission flow.**
   - With Screen Recording off for your terminal, run `uv run tilelens`. You should see the
     permission banner and "Game not visible".
   - Grant the permission, reopen the terminal, and run `uv run tilelens doctor`. It should
     print `granted`.
2. **Your real game.**
   - Select the region around the board and rack.
   - Calibrate from two or three screens that together show many letters, and include a blank
     if you can.
   - Check that the cards and ghost tiles match what you expect. Letter League was tried live
     on one computer; no other game was.
3. **Overlay on your display.** On your own setup (including a second monitor or a scaled
   Retina mode, if you use them), check that:
   - ghost tiles sit on the right squares;
   - they move correctly when the game window moves or the display scale changes;
   - the board is not misread while the overlay is showing (no flips to Check tiles while
     nothing changes).
4. **Suppress mode.** If the overlay ever shows up in captures on your macOS version, switch
   the overlay mode to `suppress`. Check whether the brief hide on each capture causes visible
   flicker. If it does, use `panel_only`.
5. **Tentative tiles.** In your game, drag tiles onto the board without submitting. The panel
   should say "Waiting for board" and keep the same suggestion until you submit or recall, also
   while you hold a tile still.
6. **Resizing.** Resize the game window. TileLens should hold results with "Board size changed;
   recalibrate" until you recalibrate. The calibration dialog is pre-filled with the last
   confirmed board.
7. **Packaged app.** If you build TileLens.app (see `packaging/README.md`), it needs its own
   Screen Recording permission. Gatekeeper will warn, because the app is unsigned.
