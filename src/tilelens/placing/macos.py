from __future__ import annotations

import math
import os
import subprocess

import AppKit
import objc
import Quartz

from tilelens.placing.hand import PRESSED, SHAKE, Hand
from tilelens.placing.plan import Point
from tilelens.platforms.macos import _native_window

SETTINGS = "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
MARK = 0x711E  # on each event that TileLens sends, to tell it from the player's
ESCAPE = 53
# places on the keyboard, which is what games read; the letter itself goes along
KEYS = dict(
    zip(
        "ASDFHGZXCVBQWERYTOUIPLJKNM",
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 31, 32, 34, 35, 37, 38, 40,
         45, 46),
        strict=True,
    )
)  # fmt: skip


def _accessibility(prompt: bool) -> bool:
    found: dict = {}
    path = "/System/Library/Frameworks/ApplicationServices.framework"
    bundle = AppKit.NSBundle.bundleWithPath_(path)
    objc.loadBundleFunctions(bundle, found, [("AXIsProcessTrustedWithOptions", b"Z@")])
    return bool(found["AXIsProcessTrustedWithOptions"]({"AXTrustedCheckOptionPrompt": prompt}))


class MacHand(Hand):
    available = True

    def __init__(self):
        self._games: set[int] = set()
        self._down = False
        self._touched = ""
        self._monitor = self._local = self._origin = None
        # its own state, so keys that the player holds do not change what is sent
        self._source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)

    def allowed(self) -> bool:
        return _accessibility(prompt=False)

    def ask(self) -> None:
        _accessibility(prompt=True)

    def open_settings(self) -> None:
        subprocess.run(["/usr/bin/open", SETTINGS], check=False)

    # events

    def _post(self, event) -> None:
        Quartz.CGEventSetIntegerValueField(event, Quartz.kCGEventSourceUserData, MARK)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)

    def _mouse(self, kind: int, at: Point) -> None:
        event = Quartz.CGEventCreateMouseEvent(self._source, kind, at, Quartz.kCGMouseButtonLeft)
        if kind != Quartz.kCGEventMouseMoved:
            Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventClickState, 1)
        self._post(event)

    def position(self) -> Point:
        at = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return at.x, at.y

    def move(self, at: Point) -> None:
        self._mouse(
            Quartz.kCGEventLeftMouseDragged if self._down else Quartz.kCGEventMouseMoved, at
        )

    def press(self, at: Point) -> None:
        self._down = True
        self._mouse(Quartz.kCGEventLeftMouseDown, at)

    def release(self, at: Point) -> None:
        self._down = False
        self._mouse(Quartz.kCGEventLeftMouseUp, at)

    def type(self, letter: str) -> None:
        if letter not in KEYS:
            return  # the player is asked for it
        for down in (True, False):
            event = Quartz.CGEventCreateKeyboardEvent(self._source, KEYS[letter], down)
            Quartz.CGEventKeyboardSetUnicodeString(event, 1, letter.lower())
            self._post(event)

    # windows

    def include(self, win_id: int) -> None:
        window = _native_window(win_id)
        if window is not None:
            self._games.add(int(window.windowNumber()))

    def let_through(self, win_id: int, on: bool) -> None:
        window = _native_window(win_id)
        if window is not None:
            window.setIgnoresMouseEvents_(on)

    def window_at(self, at: Point) -> int | None:
        # AppKit counts from the bottom of the main display
        height = AppKit.NSScreen.screens()[0].frame().size.height
        window = AppKit.NSWindow.windowNumberAtPoint_belowWindowWithWindowNumber_(
            (at[0], height - at[1]), 0
        )
        own = self._owner(window) in (None, os.getpid())
        return None if own and window not in self._games else int(window)

    @staticmethod
    def _about(window: int) -> dict | None:
        info = Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionIncludingWindow, window)
        return info[0] if info else None

    def _owner(self, window: int) -> int | None:
        about = self._about(window)
        return about and int(about["kCGWindowOwnerPID"])

    def frame_of(self, window: int) -> tuple[float, float, float, float] | None:
        about = self._about(window)
        sides = ("X", "Y", "Width", "Height")
        return about and tuple(float(about["kCGWindowBounds"][side]) for side in sides)

    def in_front(self, window: int) -> bool:
        app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        return app is not None and app.processIdentifier() == self._owner(window)

    # the player

    def watch(self) -> None:
        if self._monitor is not None:
            return  # what the player did since the first call still counts
        self._touched = ""
        self._origin = self.position()
        motion = (
            AppKit.NSEventMaskMouseMoved
            | AppKit.NSEventMaskLeftMouseDragged
            | AppKit.NSEventMaskRightMouseDragged
            | AppKit.NSEventMaskOtherMouseDragged
        )
        mask = (
            motion
            | AppKit.NSEventMaskLeftMouseDown
            | AppKit.NSEventMaskRightMouseDown
            | AppKit.NSEventMaskOtherMouseDown
            | AppKit.NSEventMaskKeyDown
        )
        self._monitor = AppKit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
            mask, self._saw
        )

        self._local = AppKit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
            motion, self._local_motion
        )

    def moving(self) -> None:
        self._origin = None

    def _local_motion(self, event):
        self._saw(event)
        return event

    def _saw(self, event) -> None:
        raw = event.CGEvent()
        if Quartz.CGEventGetIntegerValueField(raw, Quartz.kCGEventSourceUserData) == MARK:
            return
        if event.type() in (
            AppKit.NSEventTypeMouseMoved,
            AppKit.NSEventTypeLeftMouseDragged,
            AppKit.NSEventTypeRightMouseDragged,
            AppKit.NSEventTypeOtherMouseDragged,
        ):
            if (
                self._origin is not None
                and math.dist(self._origin, Quartz.CGEventGetLocation(raw)) > SHAKE
            ):
                self._touched = "You moved the mouse"
        elif event.type() != AppKit.NSEventTypeKeyDown:
            self._touched = PRESSED
        elif event.keyCode() == ESCAPE:
            self._touched = "You pressed Escape"

    def unwatch(self) -> None:
        if self._local is not None:
            AppKit.NSEvent.removeMonitor_(self._local)
            self._local = None
        if self._monitor is not None:
            AppKit.NSEvent.removeMonitor_(self._monitor)
            self._monitor = None

    def touched(self) -> str:
        hardware = Quartz.kCGEventSourceStateHIDSystemState
        if not self._touched and Quartz.CGEventSourceKeyState(hardware, ESCAPE):
            self._touched = "You pressed Escape"
        return self._touched
