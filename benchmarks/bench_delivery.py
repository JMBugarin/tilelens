"""Measure a longer search from solver completion to a usable next arrow at 8 Hz."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from bench_solver import hardware, stats
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from tilelens.capture.source import CallableSource
from tilelens.state.controller import Status
from tilelens.state.worker import ProcessSolver
from tilelens.synth.game import FakeGame, calibration_samples
from tilelens.ui.session import LiveSession
from tilelens.ui.settings import Settings
from tilelens.vision.recognizer import Recognizer, calibrate


class TimedSolver(ProcessSolver):
    finished = None

    def poll(self):
        outcomes = super().poll()
        for outcome in outcomes:
            if outcome.finished_at is not None:
                self.finished = outcome.finished_at
        return outcomes


def measure(session, repeats):
    ctrl, solver = session.controller, session.solver
    for _ in range(8):
        ctrl.tick()
        if ctrl.snapshot.status == Status.SOLVING:
            break
    position = ctrl.snapshot
    assert position.status == Status.SOLVING, position.detail
    samples = {"next_look": [], "wake": []}
    loop = QEventLoop()

    def delivered(snap):
        if snap.result and not snap.result.more and session.panel.pager.next.isEnabled():
            samples[mode].append(time.monotonic() - solver.finished)
            loop.quit()

    session.updated.connect(delivered)
    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(loop.quit)
    for i in range(repeats):
        for mode in ("wake", "next_look") if i % 2 else ("next_look", "wake"):
            if not solver.busy:
                ctrl._publish(replace(position, published_at=time.monotonic()))
                ctrl._search(position.pid, position.board, position.rack)
            deadline = time.monotonic() + 5
            solver.finished = None
            while ctrl.snapshot.status == Status.SOLVING and time.monotonic() < deadline:
                ctrl._drain(time.monotonic())
                time.sleep(0.0001)
            assert ctrl.snapshot.result.more and session._later is not None
            if mode == "next_look":
                session._later.setEnabled(False)
            session.timer.start(125)
            timeout.start(2000)
            loop.exec()
            session.timer.stop()
            timeout.stop()
            assert len(samples[mode]) == i + 1
    return {k: {**stats(v), "samples_ms": [t * 1000 for t in v]} for k, v in samples.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    app = QApplication.instance() or QApplication([])
    game = FakeGame(seed=1)
    game.rack = list("AEINR??")
    frame = game.frame()
    samples, hint = calibration_samples([71, 72, 73])
    session = LiveSession(
        Settings(hz=8), source=CallableSource(lambda: frame), region_provider=lambda: None
    )
    session.recognizer = Recognizer(calibrate(samples, game.profile, board_hint=hint), game.profile)
    session.solver = TimedSolver(session.profile.source)
    try:
        assert session.solver.wait_ready() and session.start()
        session.timer.stop()
        report = {"hardware": hardware(), "hz": 8, **measure(session, args.repeats)}
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        session.stop()
        app.processEvents()


if __name__ == "__main__":
    main()
