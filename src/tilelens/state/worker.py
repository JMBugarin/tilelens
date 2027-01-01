from __future__ import annotations

import contextlib
import multiprocessing as mp
import queue
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

from tilelens.rules.board import Board, parse_rack
from tilelens.solver.movegen import MoveGenerator, SearchResult

FIRST = 3
PLAYS = 30


@dataclass
class SolveOutcome:
    pid: str
    result: SearchResult | None
    error: str | None = None
    finished_at: float | None = None


def _solve(gen: MoveGenerator, rows, rack, stamps, bounds, should_stop, top_k) -> SearchResult:
    board = Board.from_rows(rows).with_stamps({(r, c): v for r, c, v in stamps})
    board = board.with_bounds(bounds)
    return gen.solve(board, parse_rack(rack), top_k, should_stop)


def _extend(first: SearchResult, longer: SearchResult) -> SearchResult:
    """The longer list, with the first plays in front also when its search was cut short."""
    moves = first.moves + [m for m in longer.moves if m not in first.moves]
    return replace(longer, moves=moves[:PLAYS], elapsed=first.elapsed)


class InlineSolver:
    """Solves on the calling thread during poll(). Used by tests and the CLI."""

    def __init__(self, generator: MoveGenerator):
        self.gen = generator
        self._pending: tuple | None = None
        self.submitted: list[str] = []

    @property
    def busy(self) -> bool:
        return self._pending is not None

    def submit(self, pid: str, rows: list[str], rack: str, stamps=(), bounds=None) -> None:
        self._pending = (pid, rows, rack, tuple(stamps), bounds)
        self.submitted.append(pid)

    def cancel(self) -> None:
        self._pending = None

    def poll(self) -> list[SolveOutcome]:
        if self._pending is None:
            return []
        pid, rows, rack, stamps, bounds = self._pending
        self._pending = None
        return [SolveOutcome(pid, _solve(self.gen, rows, rack, stamps, bounds, None, PLAYS))]

    def close(self) -> None:
        pass


def _worker_main(profile_path, words_path, jobs, send, generation, time_limit):
    try:
        from tilelens.rules.lexicon import lexicon_for
        from tilelens.rules.profile import load_profile

        profile = load_profile(profile_path)
        lexicon = lexicon_for(profile, words_path)
        gen = MoveGenerator(profile, lexicon, use_cache=True)
    except Exception as exc:
        send(("fatal", str(exc)))
        return
    send(("ready", lexicon.version))
    parent = mp.parent_process()
    while True:
        try:
            job = jobs.get(timeout=1.0)
        except queue.Empty:
            if parent is not None and not parent.is_alive():
                return
            continue
        if job is None:
            return
        g, pid, rows, rack, stamps, bounds = job
        if generation.value != g:
            send(("cancelled", g, pid))
            continue
        deadline = time.monotonic() + time_limit

        def stop(g=g, deadline=deadline):
            return generation.value != g or time.monotonic() > deadline

        try:
            finished_at = None
            res = _solve(gen, rows, rack, stamps, bounds, stop, FIRST)
            if generation.value == g and res.complete and len(res.moves) == FIRST:
                send(("first", g, pid, replace(res, more=True)))
                longer = _solve(gen, rows, rack, stamps, bounds, stop, PLAYS)
                finished_at = time.monotonic()
                res = _extend(res, longer)
        except Exception as exc:
            send(("error", g, pid, str(exc)))
            continue
        if generation.value != g:
            send(("cancelled", g, pid))
        else:
            send(("done", g, pid, res, finished_at))


class ProcessSolver:
    """Runs searches in a separate process with one job running and at most one waiting.

    Submitting a new position cancels the running search and replaces whatever was waiting,
    so only the newest position is ever worked on. The best plays are delivered first, then
    a second search delivers the longer list.
    """

    def __init__(
        self,
        profile_path: str | Path,
        words_path: str | Path | None = None,
        time_limit: float = 10.0,
    ):
        ctx = mp.get_context("spawn")
        self._generation = ctx.Value("q", 0)
        self._jobs = ctx.Queue()
        self._results, sender = ctx.Pipe(duplex=False)
        self._proc = ctx.Process(
            target=_worker_main,
            args=(
                str(profile_path),
                None if words_path is None else str(words_path),
                self._jobs,
                sender.send,
                self._generation,
                time_limit,
            ),
            daemon=True,
            name="tilelens-solver",
        )
        self._proc.start()
        sender.close()
        self._running: str | None = None
        self._pending: tuple | None = None
        self.ready = False
        self.lexicon_version: str | None = None
        self.fatal: str | None = None
        self.cancelled: list[str] = []

    @property
    def busy(self) -> bool:
        return self._running is not None or self._pending is not None

    @property
    def closed(self) -> bool:
        return self._results.closed

    @property
    def result_fd(self) -> int | None:
        return self._results.fileno() if not self.closed and sys.platform != "win32" else None

    def _send(self, pid, rows, rack, stamps, bounds) -> None:
        self._running = pid
        self._jobs.put((self._generation.value, pid, rows, rack, stamps, bounds))

    def submit(self, pid: str, rows: list[str], rack: str, stamps=(), bounds=None) -> None:
        if self.closed:
            return
        stamps = tuple(stamps)
        if self._running is not None:
            with self._generation.get_lock():
                self._generation.value += 1
            self._pending = (pid, rows, rack, stamps, bounds)
        else:
            self._send(pid, rows, rack, stamps, bounds)

    def cancel(self) -> None:
        self._pending = None
        if self._running is not None:
            with self._generation.get_lock():
                self._generation.value += 1

    def poll(self) -> list[SolveOutcome]:
        if self.closed:
            return []
        out: list[SolveOutcome] = []
        while not self.fatal and self._results.poll():
            try:
                msg = self._results.recv()
            except (EOFError, OSError):
                self.fatal = "solver process stopped"
                self._running = self._pending = None
                break
            kind = msg[0]
            if kind == "ready":
                self.ready = True
                self.lexicon_version = msg[1]
                continue
            if kind == "fatal":
                self.fatal = msg[1]
                self._running = None
                self._pending = None
                continue
            _, _g, pid = msg[:3]
            if pid == self._running and kind != "first":
                self._running = None
            if kind in ("first", "done"):
                if out and out[-1].pid == pid and out[-1].result is not None:
                    out.pop()
                out.append(
                    SolveOutcome(pid, msg[3], finished_at=msg[4] if kind == "done" else None)
                )
            elif kind == "error":
                out.append(SolveOutcome(pid, None, msg[3]))
            else:
                self.cancelled.append(pid)
            if self._running is None and self._pending is not None:
                job, self._pending = self._pending, None
                self._send(*job)
        if self._running is not None and not self._proc.is_alive():
            self.fatal = self.fatal or "solver process stopped"
            self._running = None
        return out

    def wait_ready(self, timeout: float = 30.0) -> bool:
        if self.closed:
            return False
        end = time.monotonic() + timeout
        while time.monotonic() < end and not self.ready and not self.fatal:
            if not self._results.poll(0.05):
                continue
            try:
                kind, value = self._results.recv()
            except (EOFError, OSError):
                self.fatal = "solver process stopped"
                break
            if kind == "ready":
                self.ready, self.lexicon_version = True, value
            else:
                self.fatal = value
        return self.ready

    def close(self) -> None:
        if self.closed:
            return
        self.cancel()
        with contextlib.suppress(OSError, ValueError):
            self._jobs.put(None)
        self._proc.join(timeout=2)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=2)
        self._results.close()
        self._running = None
        self.ready = False
