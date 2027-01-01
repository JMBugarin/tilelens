"""What fails while the loop runs: looks, an event of the hand at the end, the longer search."""

import contextlib
import socket
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

from test_later_plays import TwoSteps  # noqa: E402
from test_place_on_click import calibration, qapp, start  # noqa: E402, F401

from tilelens.solver.movegen import SearchResult  # noqa: E402
from tilelens.state.controller import Coverage, Status  # noqa: E402
from tilelens.ui.main_window import MainWindow  # noqa: E402
from tilelens.ui.session import FAILED_FOR, FAILED_LOOKS  # noqa: E402


class Pipe(TwoSteps):
    """The first plays at once, the later ones when the test says so, with a descriptor."""

    def __init__(self, gen):
        super().__init__(gen)
        self.reader, self.writer = socket.socketpair()
        self.result_fd = self.reader.fileno()
        self.closed = False
        self.reader.setblocking(False)
        self.fatal = None

    @property
    def busy(self):
        return bool(self.waiting) or super().busy

    def finish(self):
        self.release = True
        self.writer.send(b"!")

    def poll(self):
        if self.release:
            with contextlib.suppress(BlockingIOError):
                self.reader.recv(100)
        return super().poll()

    def close(self):
        self.closed = True


@pytest.fixture
def later(start):  # noqa: F811
    pipes = []

    def make(**kw):
        p = start(**kw)
        s = p.session
        pipe = Pipe(p.game.gen)
        pipes.append(pipe)
        s.solver = s.controller.solver = pipe
        s.controller.cache.clear()
        s.rescan()
        p.until(lambda: s.snapshot.status == Status.READY and s.snapshot.result.more)
        assert len(p.moves) == 3 and s._later is not None
        p.pipe = pipe
        return p

    yield make
    for pipe in pipes:
        pipe.reader.close()
        pipe.writer.close()


def fail_for(p, monkeypatch, seconds):
    """Each look fails for this time. Returns when they did, and when the held play went."""
    ctrl, look, times, lost = p.session.controller, p.session._look, [], None

    def fail(now):
        times.append(time.monotonic())
        raise RuntimeError("one bad look")

    def keeps():
        with contextlib.suppress(RuntimeError):
            look()

    begin = time.monotonic()
    with monkeypatch.context() as broken:
        broken.setattr(ctrl, "_observe", fail)
        broken.setattr(p.session, "_look", keeps)
        while time.monotonic() < begin + seconds:
            p.qapp.processEvents()
            time.sleep(0.001)
            if lost is None and ctrl.hold is None:
                lost = time.monotonic() - begin
    return times, lost


@pytest.mark.parametrize("pending", [False, True], ids=["no result waits", "a result waits"])
@pytest.mark.parametrize("placing", [False, True], ids=["held", "the hand works"])
@pytest.mark.parametrize("seconds", [0.06, 0.25, 0.4])
def test_a_short_time_of_failed_looks_keeps_the_held_play(
    later, monkeypatch, pending, placing, seconds
):
    p = later(rack="STONEAR", place_on_click=placing)
    p.click(p.panel.cards[0])
    if placing:
        p.until(lambda: p.hand.down)
    if pending:
        p.pipe.finish()
    times, lost = fail_for(p, monkeypatch, seconds)
    assert lost is None and p.session.controller.hold is not None
    assert len(times) <= seconds / 0.04 + 2, "no look follows a failed one at once"
    p.until(lambda: not p.session.snapshot.result.more) if pending else None


def test_a_long_time_of_failed_looks_drops_the_held_play(later, monkeypatch):
    p = later(rack="STONEAR", place_on_click=False)
    p.click(p.panel.cards[0])
    times, lost = fail_for(p, monkeypatch, 3)
    assert lost is not None and lost >= FAILED_FOR and len(times) > FAILED_LOOKS


@pytest.mark.parametrize("end", ["stop", "reload"])
@pytest.mark.parametrize("what", ["release", "let_through"])
@pytest.mark.parametrize("times", [1, 1000])
def test_a_session_ends_although_an_event_of_the_hand_fails(later, end, what, times):
    p = later(rack="STONEAR")
    p.click(p.panel.cards[0])
    p.until(lambda: p.hand.down)
    works, left = getattr(p.hand, what), [None] * times

    def broken(*args):
        if left and (what == "release" or not args[1]):
            left.pop()
            raise RuntimeError("no event")
        works(*args)

    setattr(p.hand, what, broken)
    getattr(p.session, end)()
    setattr(p.hand, what, works)
    assert p.pipe.closed and not p.session.placing
    if end == "stop":
        assert not p.session.timer.isActive() and not p.panel.isVisible()
    if times == 1:
        assert not p.hand.down


@pytest.mark.parametrize("detail", ["", "Updating"])
@pytest.mark.parametrize("coverage", list(Coverage))
def test_the_window_says_that_an_empty_list_is_not_complete(detail, coverage):
    result = SearchResult([], False, 0, 0.0)
    snap = SimpleNamespace(status=Status.READY, result=result, coverage=coverage, detail=detail)
    assert MainWindow._preview_label(snap, []) == "Search incomplete"
    snap.result = replace(result, complete=True)
    assert MainWindow._preview_label(snap, []) == (detail or "No legal placement")
