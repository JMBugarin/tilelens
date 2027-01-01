"""The plays after the first three: found by a second search, and dropped with their position."""

import queue
import socket
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_live import Harness
from test_live import calibration as calibration

from tilelens.rules.profile import demo_profile_dir
from tilelens.solver.movegen import MoveGenerator
from tilelens.state import worker
from tilelens.state.controller import HELD, WAITING, Status
from tilelens.state.worker import FIRST, PLAYS, InlineSolver, ProcessSolver

EMPTY = ["." * 13] * 13
PROFILE = demo_profile_dir() / "demo_garden.toml"


class TwoSteps(InlineSolver):
    """Gives the first plays at once and the longer list when the test says so."""

    def __init__(self, gen):
        super().__init__(gen)
        self.waiting, self.release = [], False

    def cancel(self):
        super().cancel()
        self.waiting.clear()

    def poll(self):
        out = super().poll()
        if out:
            self.waiting = out
            result = out[0].result
            return [replace(out[0], result=replace(result, moves=result.moves[:FIRST], more=True))]
        if self.release:
            out, self.waiting = self.waiting, []
        return out


@pytest.fixture
def live(calibration):
    h = Harness(calibration)
    h.solver = h.ctrl.solver = TwoSteps(h.game.gen)
    return h


def plays(snap):
    return [(m.tiles, m.score) for m in snap.result.moves]


def all_plays(h):
    result = h.game.gen.solve(*h.game.position(), top_k=PLAYS)
    return [(m.tiles, m.score) for m in result.moves]


def test_the_later_plays_join_the_first_three(live):
    first = live.settle()
    assert first.status == Status.READY and plays(first) == all_plays(live)[:FIRST]
    live.solver.release = True
    live.tick()
    snap = live.ctrl.snapshot
    assert plays(snap) == all_plays(live) and len(snap.result.moves) > FIRST
    assert snap == replace(first, result=snap.result), "nothing else changes"
    assert live.ctrl.searches_started == 1 and live.ctrl.stale_discarded == 0


def test_later_plays_of_an_old_position_are_dropped(live):
    live.settle()
    old = live.solver.waiting
    move = live.game.opponent_move(frames=4)
    next(move)
    live.solver.release = True
    live.tick()
    assert live.ctrl.snapshot.status == Status.READING and not live.solver.waiting
    live.solver.release = False
    for _ in move:
        live.tick()
    snap = live.settle()
    assert snap.pid == live.truth_pid() != old[0].pid
    live.solver.waiting, live.solver.release = old, True
    live.tick()
    assert plays(live.ctrl.snapshot) == all_plays(live)[:FIRST]
    assert not live.violations


def test_the_later_plays_reach_a_held_play_and_keep_the_hold(live):
    live.settle()
    assert live.ctrl.hold_move(1)
    live.solver.release = True
    live.tick()
    snap = live.ctrl.snapshot
    assert snap.held == 1 and snap.detail == HELD and plays(snap) == all_plays(live)
    assert live.ctrl.hold_move(4)
    assert live.ctrl.snapshot.held == 4


def test_the_later_plays_reach_a_suggestion_that_waits_for_the_submit(live):
    live.settle()
    want = all_plays(live)
    live.run(live.game.place_best(frames_per_tile=3))
    assert live.ctrl.snapshot.detail == WAITING
    live.solver.release = True
    live.tick(2)
    assert live.ctrl.snapshot.detail == WAITING and plays(live.ctrl.snapshot) == want


def test_a_position_that_returns_gets_the_later_plays_that_were_cancelled(live):
    first = live.settle()
    live.ctrl.pause()
    assert not live.solver.waiting
    live.ctrl.resume()
    live.solver.release = True
    live.ctrl.rescan()
    snap = live.settle()
    live.tick(2)
    assert snap.pid == first.pid and plays(live.ctrl.snapshot) == all_plays(live)
    searches = live.ctrl.searches_started
    live.ctrl.rescan()
    assert plays(live.settle()) == all_plays(live)
    assert live.ctrl.searches_started == searches, "the whole list comes from the cache"


def test_failed_later_plays_leave_the_first_three(live):
    first = live.settle()
    live.solver.waiting = [replace(live.solver.waiting[0], result=None, error="boom")]
    live.solver.release = True
    live.tick()
    snap = live.ctrl.snapshot
    assert snap == replace(first, result=replace(first.result, complete=False, more=False))
    assert "boom" in live.ctrl.events[-1][1]


@pytest.mark.parametrize("held", [None, 1])
def test_a_solver_that_ends_during_the_longer_search_leaves_an_incomplete_list(live, held):
    first = live.settle()
    if held is not None:
        assert live.ctrl.hold_move(held)
    live.solver.fatal = "solver process stopped"
    live.tick(3)
    snap = live.ctrl.snapshot
    assert snap.status == Status.READY and snap.held == held
    assert snap.result.moves == first.result.moves
    assert not snap.result.complete and not snap.result.more
    assert sum("no later plays" in text for _, text in live.ctrl.events) == 1


def run_worker(monkeypatch, second):
    """One job through the worker's own loop; second changes the result of the longer search."""
    generation = SimpleNamespace(value=1)
    solve = MoveGenerator.solve

    def patched(self, board, rack, top_k=3, should_stop=None):
        result = solve(self, board, rack, top_k, should_stop)
        return second(result, generation) if top_k == PLAYS else result

    monkeypatch.setattr(MoveGenerator, "solve", patched)
    jobs, results = queue.Queue(), queue.Queue()
    jobs.put((1, "a", EMPTY, "AEINRST", (), None))
    jobs.put(None)
    worker._worker_main(str(PROFILE), None, jobs, results.put, generation, 10.0)
    return [results.get_nowait() for _ in range(results.qsize())][1:]


def test_a_longer_search_that_is_cut_short_keeps_the_first_plays_in_front(monkeypatch):
    def cut(result, _generation):
        return replace(result, moves=result.moves[1:9], complete=False)

    first, last = run_worker(monkeypatch, cut)
    assert first[0] == "first" and first[3].complete and first[3].more
    assert last[0] == "done" and not last[3].more
    assert last[3].moves[:FIRST] == first[3].moves and len(last[3].moves) == 9
    assert last[3].label == "best found so far"


def test_a_longer_search_is_dropped_when_a_newer_position_arrives(monkeypatch):
    def newer(result, generation):
        generation.value += 1
        return result

    first, last = run_worker(monkeypatch, newer)
    assert first[0] == "first" and last == ("cancelled", 1, "a")


def collect(solver, pid, limit=60):
    out, end = [], time.monotonic() + limit
    while time.monotonic() < end and not any(o.pid == pid and not o.result.more for o in out):
        out += solver.poll()
        time.sleep(0.0005)
    return out


def test_the_worker_process_gives_the_first_plays_then_the_whole_list():
    solver = ProcessSolver(PROFILE)
    try:
        assert solver.wait_ready(60), solver.fatal
        solver.submit("a", EMPTY, "AEINR??")
        first, last = collect(solver, "a")
        assert first.result.more and len(first.result.moves) == FIRST
        assert last.result.moves[:FIRST] == first.result.moves
        assert len(last.result.moves) == PLAYS and not solver.busy
        solver.submit("b", EMPTY, "TONES??")
        while not (out := solver.poll()):
            time.sleep(0.0005)
        assert solver.busy == out[0].result.more
        solver.submit("c", EMPTY, "TONESA")
        assert not any(o.pid == "b" and not o.result.more for o in collect(solver, "c"))
    finally:
        solver.close()


def test_a_search_that_is_cut_short_has_no_later_plays():
    solver = ProcessSolver(PROFILE, time_limit=0.0)
    try:
        assert solver.wait_ready(60), solver.fatal
        solver.submit("a", EMPTY, "AEINR??")
        (only,) = collect(solver, "a")
        assert only.result.label == "best found so far" and not only.result.more
    finally:
        solver.close()


@pytest.mark.gui
@pytest.mark.parametrize("changed,delay", [(False, 0), (False, 15), (True, 5)])
def test_later_plays_wake_the_panel_before_the_next_look(live, changed, delay):
    qt = pytest.importorskip("PySide6.QtCore")
    from PySide6.QtWidgets import QApplication

    from tilelens.ui.session import LiveSession
    from tilelens.ui.settings import Settings

    app = QApplication.instance() or QApplication([])
    session = LiveSession(Settings(hz=8), region_provider=lambda: None)
    reader, writer = socket.socketpair()
    live.solver.result_fd = reader.fileno()
    session.controller = live.ctrl
    session.solver = live.solver
    live.ctrl.hz = 8
    live.ctrl.on_update = session._on_update
    updates = []
    session.updated.connect(lambda snap: updates.append((qt.QThread.currentThread(), snap)))
    try:
        first = live.settle()
        assert first.result.more and live.ctrl.interval() == 0.125
        assert not session.panel.pager.next.isEnabled()
        updates.clear()
        session.timer.start(1000)
        if changed:
            move = live.game.opponent_move(frames=4)
            next(move)

        def finish():
            live.solver.release = True
            writer.send(b"!")

        qt.QTimer.singleShot(delay, finish)
        loop = qt.QEventLoop()
        session.updated.connect(loop.quit)
        qt.QTimer.singleShot(300, loop.quit)
        loop.exec()
        assert updates and all(thread == app.thread() for thread, _ in updates)
        if changed:
            assert all(snap.result is None for _, snap in updates)
            assert not session.panel.calm
        else:
            assert session.panel.pager.next.isEnabled()
            assert plays(session.snapshot) == all_plays(live)
    finally:
        session.stop()
        reader.close()
        writer.close()


@pytest.mark.parametrize("rack", [None, "AEINR??", "TONES"])
def test_closed_solver_has_no_results_or_descriptor(rack):
    solver = ProcessSolver(PROFILE)
    try:
        assert solver.wait_ready(60)
        if rack:
            solver.submit("a", EMPTY, rack)
    finally:
        solver.close()
    for _ in range(2):
        assert solver.poll() == []
        assert solver.result_fd is None
        assert not solver.busy
        solver.close()


@pytest.mark.gui
@pytest.mark.parametrize("action", ["stop", "reload"])
def test_closing_during_a_look_does_not_resume_the_old_solver(live, action, monkeypatch, tmp_path):
    widgets = pytest.importorskip("PySide6.QtWidgets")
    from tilelens.ui.session import LiveSession
    from tilelens.ui.settings import Settings

    app = widgets.QApplication.instance() or widgets.QApplication([])
    session = LiveSession(Settings(calibration=str(tmp_path / "missing.json")))
    first = live.settle()
    solver = ProcessSolver(PROFILE)
    session.controller = live.ctrl
    session.solver = live.ctrl.solver = solver
    try:
        assert solver.wait_ready(60)
        session._watch_later(first)
        monkeypatch.setattr(live.ctrl, "_observe", lambda now: getattr(session, action)())
        monkeypatch.setattr(solver, "poll", lambda: pytest.fail("polled after close"))
        session._tick()
        assert session._later is None and not session.timer.isActive()
        session._tick()
        assert session._later is None and not session.timer.isActive()
    finally:
        session.stop()
        app.processEvents()
