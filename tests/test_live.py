import copy
import os
import random
import time

import cv2
import numpy as np
import pytest

from tilelens.capture.change import ChangeDetector
from tilelens.capture.source import CallableSource
from tilelens.rules.profile import demo_profile_dir
from tilelens.state.controller import HAND_AFTER, WAITING, LiveController, Status
from tilelens.state.position import position_id
from tilelens.state.worker import PLAYS, InlineSolver, ProcessSolver, SolveOutcome
from tilelens.synth.game import FakeGame, calibration_samples
from tilelens.synth.render import RECENT, TENTATIVE
from tilelens.vision.recognizer import CellFix, Recognizer, calibrate


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class DelayedSolver:
    """Finishes each search a fixed number of polls after it starts; newest job wins."""

    def __init__(self, gen, delay=3):
        self.inner = InlineSolver(gen)
        self.delay = delay
        self.running = None
        self.pending = None
        self.submitted = []

    @property
    def busy(self):
        return self.running is not None

    def submit(self, pid, rows, rack, stamps=(), bounds=None):
        self.submitted.append(pid)
        if self.running is not None:
            self.pending = (pid, rows, rack, stamps, bounds)
        else:
            self.running = [self.delay, (pid, rows, rack, stamps, bounds)]

    def cancel(self):
        self.pending = None

    def poll(self):
        if self.running is None:
            return []
        self.running[0] -= 1
        if self.running[0] > 0:
            return []
        pid, rows, rack, stamps, bounds = self.running[1]
        self.inner.submit(pid, rows, rack, stamps, bounds)
        out = self.inner.poll()
        self.running = None
        if self.pending is not None:
            self.running, self.pending = [self.delay, self.pending], None
        return out

    def close(self):
        pass


@pytest.fixture(scope="module")
def calibration():
    samples, hint = calibration_samples([71, 72, 73], theme="meadow", cell=36)
    game = FakeGame(seed=71)
    return calibrate(samples, game.profile, board_hint=hint)


class Harness:
    def __init__(self, calibration, seed=1, solver_delay=0, theme="meadow", soft=False, cell=36):
        self.game = FakeGame(seed=seed, theme=theme, cell=cell)
        self.clock = Clock()
        self.recognizer = Recognizer(copy.deepcopy(calibration), self.game.profile)
        self.reads = 0
        original = self.recognizer.read

        def counted(img):
            self.reads += 1
            return original(img)

        self.recognizer.read = counted
        gen = self.game.gen
        self.solver = DelayedSolver(gen, solver_delay) if solver_delay else InlineSolver(gen)
        self.published = []
        self.violations = []
        self.corrections = 0
        self.lexicon_version = self.game.lexicon.version
        self.ctrl = LiveController(
            CallableSource(self.game.frame),
            self.recognizer,
            self.solver,
            self.game.profile,
            self.lexicon_version,
            clock=self.clock,
            on_update=self.check,
            soft=soft,
        )

    def truth_pid(self):
        board, rack = self.game.position()
        return position_id(board, rack, self.game.profile, self.lexicon_version)

    def check(self, snap):
        if snap.result is not None:
            self.published.append(snap.pid)
            if snap.pid != self.truth_pid():
                self.violations.append((self.clock.t, snap.pid, self.truth_pid()))

    def tick(self, n=1):
        for _ in range(n):
            self.clock.t += 0.1
            self.ctrl.tick()
            snap = self.ctrl.snapshot
            if snap.result is not None and snap.pid != self.truth_pid():
                self.violations.append(("after tick", self.clock.t))

    def run(self, action, settle=6):
        for _ in action:
            self.tick()
        self.tick(settle)

    def settle(self, limit=30, fix=True):
        for _ in range(limit):
            self.tick()
            snap = self.ctrl.snapshot
            if snap.status == Status.CHECK and fix and self.correct(snap):
                self.corrections += 1
                continue
            if snap.status in (Status.READY, Status.CHECK):
                return snap
        return self.ctrl.snapshot

    def correct(self, snap):
        """Answer the correction grid the way a user would, from the true position."""
        reading = snap.reading
        if reading is None:
            return False
        board = self.game.board
        fixes = {}
        for r, c in reading.uncertain_cells:
            if (r, c) in self.game.tentative:
                letter, blank = self.game.tentative[(r, c)]
                fixes[(r, c)] = CellFix(letter, blank, played=False)
            else:
                cell = board.get(r, c)
                fixes[(r, c)] = CellFix(cell[0], cell[1]) if cell else CellFix(None)
        truth_rack = [x for x in self.game.rack if x is not None]
        rack_fixes = {i: truth_rack[i] for i, t in enumerate(reading.rack) if t.uncertain}
        if len(reading.rack) != len(truth_rack):
            return False
        return self.ctrl.apply_corrections(fixes, rack_fixes=rack_fixes)


def test_reaches_ready_with_exact_result(calibration):
    h = Harness(calibration)
    snap = h.settle()
    assert snap.status == Status.READY, snap.detail
    board, rack = h.game.position()
    assert snap.board == board and snap.rack == rack
    direct = h.game.gen.solve(board, rack, top_k=PLAYS)
    assert [(m.tiles, m.score) for m in snap.result.moves] == [
        (m.tiles, m.score) for m in direct.moves
    ]
    assert snap.result.complete and snap.result.label == "highest scoring"
    assert not h.violations


def test_timer_and_chat_do_not_trigger_reads_or_searches(calibration):
    h = Harness(calibration)
    h.settle()
    reads, searches = h.reads, h.ctrl.searches_started
    for i in range(40):
        h.game.tick_timer()
        if i % 7 == 0:
            h.game.say(f"Bo: message {i}")
        h.tick()
    assert h.reads == reads
    assert h.ctrl.searches_started == searches
    assert h.ctrl.snapshot.status == Status.READY
    assert h.ctrl.interval() == pytest.approx(0.25)


def test_opponent_animation_clears_immediately_and_searches_once(calibration):
    h = Harness(calibration)
    h.settle()
    old_pid = h.ctrl.snapshot.pid
    searches = h.ctrl.searches_started
    anim = h.game.opponent_move(frames=4)
    next(anim)
    h.tick()
    assert h.ctrl.snapshot.result is None
    for _ in anim:
        h.tick()
    snap = h.settle()
    assert snap.status == Status.READY and snap.pid != old_pid
    assert h.ctrl.searches_started == searches + 1
    assert not h.violations


def test_the_search_starts_one_frame_before_its_result_may_show(calibration):
    h = Harness(calibration, solver_delay=2)
    h.settle()
    searches = h.ctrl.searches_started
    for _ in h.game.opponent_move(frames=4):
        pass
    h.tick()
    assert h.ctrl.searches_started == searches
    h.tick()
    assert h.ctrl.searches_started == searches + 1 and h.solver.submitted[-1] == h.truth_pid()
    assert h.ctrl.snapshot.status == Status.READING and h.ctrl.snapshot.result is None
    h.tick()
    snap = h.ctrl.snapshot
    assert snap.status == Status.READY and snap.pid == h.truth_pid()
    assert h.ctrl.searches_started == searches + 1 and h.ctrl.stale_discarded == 0
    assert not h.violations


def test_an_identical_frame_is_not_read_again_while_a_position_settles(calibration):
    h = Harness(calibration)
    h.settle()
    for _ in h.game.opponent_move(frames=4):
        pass
    frame = h.game.frame()
    h.ctrl.source = CallableSource(lambda: frame.copy())
    reads = h.reads
    h.tick()
    h.tick()
    assert h.reads == reads + 1
    x, y, w, h_px = h.recognizer.cal.grid.rect
    frame[round(y + h_px / 2), round(x + w / 2)] ^= 1
    h.tick()
    assert h.reads == reads + 2
    assert h.ctrl.snapshot.status == Status.READY and h.ctrl.snapshot.pid == h.truth_pid()


def test_a_search_started_early_is_never_shown_when_the_board_moves_on(calibration):
    h = Harness(calibration, solver_delay=2)
    h.settle()
    for _ in h.game.opponent_move(frames=4):
        pass
    h.tick(2)
    early = h.solver.submitted[-1]
    for _ in h.game.opponent_move(frames=4):
        pass
    snap = h.settle()
    assert snap.status == Status.READY and snap.pid == h.truth_pid() != early
    assert early not in h.published
    assert not h.violations


def test_a_solver_replaced_during_an_early_search_does_not_stop_the_loop(calibration):
    h = Harness(calibration, solver_delay=5)
    h.tick(2)
    assert h.solver.submitted == [h.truth_pid()]
    h.ctrl.solver = DelayedSolver(h.game.gen, 2)
    h.ctrl.cache.clear()
    h.ctrl.rescan()
    snap = h.settle()
    assert snap.status == Status.READY and snap.pid == h.truth_pid()


def test_drag_and_tentative_tiles_keep_the_suggestion_without_searching(calibration):
    h = Harness(calibration)
    shown = h.settle().pid
    searches = h.ctrl.searches_started
    for _ in h.game.place_best(frames_per_tile=3):
        h.tick()
        assert h.ctrl.snapshot.result is not None and h.ctrl.snapshot.pid == shown
    h.tick(8)
    assert h.ctrl.snapshot.status == Status.READY
    assert h.ctrl.snapshot.detail == WAITING
    assert h.ctrl.snapshot.pid == shown
    assert h.ctrl.searches_started == searches
    h.run(h.game.submit())
    snap = h.settle()
    assert snap.status == Status.READY
    assert snap.pid == h.truth_pid()
    assert not h.violations


@pytest.mark.parametrize("theme,cell,seed", [("harbor", 44, 4), ("ember", 52, 1)])
def test_placed_tiles_with_outlines_that_touch_are_seen(theme, cell, seed):
    samples, hint = calibration_samples([71, 72, 73], theme=theme, cell=cell)
    calibration = calibrate(samples, FakeGame(seed=71).profile, board_hint=hint)
    h = Harness(calibration, seed=seed, theme=theme, cell=cell)
    shown = h.settle().pid
    searches = h.ctrl.searches_started
    h.run(h.game.place_best(), settle=80)
    assert h.ctrl.snapshot.pid == shown
    assert h.ctrl.searches_started == searches


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_submit_with_an_empty_bag_moves_on_to_the_next_position(calibration, seed):
    h = Harness(calibration, seed=seed)
    h.settle()
    h.game.bag.clear()
    h.run(h.game.place_best(), settle=8)
    assert h.ctrl.snapshot.detail == WAITING
    h.run(h.game.submit())
    assert None in h.game.rack
    snap = h.settle()
    assert snap.status == Status.READY and snap.detail != WAITING
    assert snap.pid == h.truth_pid()
    assert not h.violations


def test_placed_tiles_with_the_highlight_of_the_last_move_still_wait_for_the_submit(calibration):
    h = Harness(calibration)
    h.settle()
    assert h.game.recent
    scene = h.game.scene

    def highlighted():
        drawn = scene()
        for square, (letter, blank, state) in drawn.tiles.items():
            if state == TENTATIVE:
                drawn.tiles[square] = (letter, blank, RECENT)
        return drawn

    h.game.scene = highlighted
    searches = h.ctrl.searches_started
    h.run(h.game.place_best(), settle=8)
    assert not h.ctrl.last_reading.tentative_squares()
    assert h.ctrl.snapshot.detail == WAITING
    assert h.ctrl.searches_started == searches
    assert not h.violations


@pytest.mark.parametrize("theme", ["meadow", "candy", "paper"])
@pytest.mark.parametrize("over", ["rack", "square", "corner", "tile"])
def test_a_tile_held_still_in_the_hand_keeps_the_suggestion(calibration, theme, over):
    if theme != "meadow":
        samples, hint = calibration_samples([71, 72, 73], theme=theme, cell=36)
        calibration = calibrate(samples, FakeGame(seed=71).profile, board_hint=hint)
    h = Harness(calibration, seed=3, theme=theme)
    shown = h.settle().pid
    searches = h.ctrl.searches_started
    slot = next(i for i, tile in enumerate(h.game.rack) if tile not in (None, "?"))
    letter = h.game.rack[slot]
    around = [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1)]
    row, col = next(
        (r, c)
        for r in range(2, 11)
        for c in range(2, 11)
        if all(h.game.board.get(r + dr, c + dc) is None for dr, dc in around)
    )
    if over == "tile":
        row, col = next((t.row, t.col) for t in h.game.board.tiles() if t.letter != letter)
    x, y, w, height = h.game.geometry.cell_rect(row, col)
    rack = h.game.geometry.rack
    place = {
        "rack": (rack[0] + rack[2] / 2, rack[1] - height * 0.6),
        "square": (x + w / 2, y + height / 2),
        "tile": (x + w / 2, y + height / 2),
        "corner": (x, y),
    }[over]
    h.game.rack[slot], h.game.drag = None, (*place, letter)
    for _ in range(12):
        h.tick()
        assert h.ctrl.snapshot.result is not None and h.ctrl.snapshot.pid == shown
    assert h.ctrl.snapshot.detail == WAITING
    h.game.drag, h.game.rack[slot] = None, letter
    assert h.settle().pid == shown
    assert h.ctrl.searches_started == searches
    assert not h.violations


@pytest.mark.parametrize("seed", [2, 4, 6, 9, 15])
def test_the_plays_stay_while_tiles_are_dragged_to_their_squares(calibration, seed):
    """On the way, a tile covers thin strips of the next squares that look like an I."""
    h = Harness(calibration, seed=seed, soft=True)
    plays = h.settle().result
    for tile in plays.moves[0].tiles:
        slot = h.game.rack.index("?" if tile.blank else tile.letter)
        for _ in h.game.drag_to(slot, (tile.row, tile.col), 10):
            h.tick()
            assert h.ctrl.snapshot.result is plays


@pytest.mark.parametrize(
    "seed, letter, square, at",
    [(101, "R", (4, 3), (0.99, 0.55)), (317, "F", (10, 1), (0.92, 0.32)),
     (323, "L", (1, 11), (-0.01, 0.58)), (1, "T", (9, 8), (1.35, 1.26))],
)  # fmt: skip
def test_a_strip_beside_the_tile_in_the_hand_is_no_other_letter(
    calibration, seed, letter, square, at
):
    """What stays in view of a played tile looks like an I, or the edge of the tile in the hand
    does so on the next empty square."""
    h = Harness(calibration, seed=seed, soft=True)
    plays = h.settle().result
    x, y, w, height = h.game.geometry.cell_rect(*square)
    h.game.rack[h.game.rack.index(letter)] = None
    h.game.drag = x + at[0] * w, y + at[1] * height, letter
    for _ in range(60):
        h.tick()
        assert h.ctrl.snapshot.result is plays


def test_a_rack_that_stays_short_without_a_new_tile_is_believed_after_a_while(calibration):
    h = Harness(calibration)
    shown = h.settle().pid
    h.game.rack[0] = None
    h.tick(12)
    assert (h.ctrl.snapshot.pid, h.ctrl.snapshot.detail) == (shown, WAITING)
    h.tick(round(HAND_AFTER / 0.1))
    snap = h.settle()
    assert snap.status == Status.READY and snap.detail != WAITING
    assert snap.pid == h.truth_pid() != shown


def test_recall_returns_to_cached_result(calibration):
    h = Harness(calibration)
    first = h.settle().pid
    searches = h.ctrl.searches_started
    h.run(h.game.place_best())
    h.run(h.game.recall())
    snap = h.settle()
    assert snap.pid == first and snap.status == Status.READY
    assert h.ctrl.searches_started == searches


def test_rack_shuffle_uses_cache(calibration):
    h = Harness(calibration)
    first = h.settle().pid
    searches = h.ctrl.searches_started
    h.run(h.game.shuffle(frames=3))
    snap = h.settle()
    assert snap.status == Status.READY and snap.pid == first
    assert h.ctrl.searches_started == searches
    assert not h.violations


def test_results_for_outdated_positions_are_discarded(calibration):
    h = Harness(calibration, solver_delay=6)
    for _ in range(4):
        h.tick()
    h.run(h.game.opponent_move(frames=2), settle=0)
    for _ in range(6):
        h.tick()
    h.run(h.game.opponent_move(frames=2), settle=0)
    snap = h.settle(60)
    assert snap.status == Status.READY and snap.pid == h.truth_pid()
    assert h.ctrl.stale_discarded >= 1
    assert not h.violations


@pytest.mark.parametrize("seed", range(6))
def test_random_replays_never_publish_stale_results(calibration, seed):
    rng = random.Random(seed)
    h = Harness(calibration, seed=seed + 10, solver_delay=rng.choice([1, 2, 4, 7]))
    for _ in range(10):
        roll = rng.random()
        if roll < 0.3:
            h.run(h.game.opponent_move(frames=rng.randint(1, 4)), settle=rng.randint(0, 5))
        elif roll < 0.5:
            h.run(h.game.shuffle(frames=rng.randint(1, 3)), settle=rng.randint(0, 5))
        elif roll < 0.7:
            h.run(h.game.place_best(frames_per_tile=rng.randint(1, 3)), settle=rng.randint(0, 4))
            if rng.random() < 0.5:
                h.run(h.game.submit(), settle=rng.randint(0, 4))
            else:
                h.run(h.game.recall(), settle=rng.randint(0, 4))
        else:
            for _ in range(rng.randint(1, 8)):
                h.game.tick_timer()
                h.tick()
    if h.game.tentative:
        h.run(h.game.submit())
    snap = h.settle(80)
    assert not h.violations
    assert snap.status in (Status.READY, Status.CHECK)
    if snap.status == Status.READY:
        assert snap.pid == h.truth_pid()


def test_pause_resume_and_not_visible(calibration):
    h = Harness(calibration)
    pid = h.settle().pid
    h.ctrl.pause()
    h.tick(3)
    assert h.ctrl.snapshot.status == Status.PAUSED and h.ctrl.snapshot.result is None
    h.ctrl.resume()
    assert h.settle().pid == pid
    frames = {"blank": False}
    real = h.game.frame
    h.ctrl.source = CallableSource(lambda: np.full_like(real(), 40) if frames["blank"] else real())
    frames["blank"] = True
    h.tick(2)
    assert h.ctrl.snapshot.status == Status.NOT_VISIBLE and h.ctrl.snapshot.result is None
    frames["blank"] = False
    assert h.settle().pid == pid
    h.ctrl.source = CallableSource(lambda: None)
    h.tick()
    assert h.ctrl.snapshot.status == Status.NOT_VISIBLE


def test_the_loop_rests_while_the_game_is_hidden(calibration):
    h = Harness(calibration)
    pid = h.settle().pid
    game = h.ctrl.source
    hidden = np.full_like(h.game.frame(), 40)
    h.ctrl.source = CallableSource(lambda: hidden)
    h.tick(3)
    assert h.ctrl.snapshot.status == Status.NOT_VISIBLE
    assert h.ctrl.interval() == pytest.approx(0.1)
    h.tick(20)
    assert h.ctrl.interval() == pytest.approx(0.5)
    h.ctrl.source = game
    h.tick()
    assert h.ctrl.interval() == pytest.approx(0.1)
    assert h.settle().pid == pid


def test_the_loop_looks_more_often_while_a_search_runs(calibration):
    h = Harness(calibration, solver_delay=6)
    seen = set()
    for _ in range(12):
        h.tick()
        seen.add((h.ctrl.snapshot.status, h.ctrl.interval()))
    assert seen == {(Status.READING, 0.1), (Status.SOLVING, 0.04), (Status.READY, 0.1)}


def test_corrections_flow(calibration):
    cal = copy.deepcopy(calibration)
    h = Harness(cal)
    board, _ = h.game.position()
    letters = {t.letter for t in board.tiles() if not t.blank}
    missing = sorted(letters)[0]
    h.recognizer.cal.templates.pop(missing)
    h.recognizer.cal.rack_templates.pop(missing, None)
    h.recognizer._rebuild_templates()
    snap = h.settle(fix=False)
    assert snap.status == Status.CHECK
    reading = snap.reading
    assert reading.uncertain_cells
    assert not h.ctrl.apply_corrections({})
    fixes = {}
    for r, c in reading.uncertain_cells:
        cell = board.get(r, c)
        fixes[(r, c)] = CellFix(cell[0], cell[1]) if cell else CellFix(None)
    rack_fixes = {
        i: (t.letter if not t.blank else "?") for i, t in enumerate(reading.rack) if t.uncertain
    }
    truth_rack = [x for x in h.game.rack if x is not None]
    for i in rack_fixes:
        rack_fixes[i] = truth_rack[i]
    assert h.ctrl.apply_corrections(fixes, rack_fixes=rack_fixes)
    h.tick(3)
    snap = h.ctrl.snapshot
    assert snap.status == Status.READY and snap.pid == h.truth_pid()
    assert not h.violations


def test_rescan_and_interval_bounds(calibration):
    h = Harness(calibration)
    h.settle()
    h.ctrl.rescan()
    assert h.ctrl.snapshot.result is None
    assert h.settle().status == Status.READY
    assert LiveController(None, h.recognizer, h.solver, h.game.profile, "v", hz=50).hz == 12
    assert LiveController(None, h.recognizer, h.solver, h.game.profile, "v", hz=1).hz == 8


def test_change_detector_masks():
    base = np.zeros((100, 100, 3), np.uint8)
    det = ChangeDetector([(0, 0, 100, 100)], masks=[(60, 60, 40, 40)])
    assert det.update(base)
    moved = base.copy()
    moved[70:90, 70:90] = 255
    assert not det.update(moved)
    moved[10:30, 10:30] = 255
    assert det.update(moved)
    outside = ChangeDetector([(0, 0, 50, 50)])
    outside.update(base)
    other = base.copy()
    other[60:100, 60:100] = 200
    assert not outside.update(other)


@pytest.mark.parametrize("h, w", [(100, 100), (101, 103), (3, 5)])
def test_change_detector_sees_a_change_at_any_frame_size(h, w):
    base = np.zeros((h, w, 3), np.uint8)
    det = ChangeDetector([(0, 0, w, h)])
    assert det.update(base) and not det.update(base.copy())
    spot = base.copy()
    spot[h // 2 - 1 : h // 2 + 3, w // 2 - 1 : w // 2 + 3] = 255
    assert det.update(spot) and det.update(base)


def test_change_detector_adds_up_a_slow_fade():
    det = ChangeDetector([(0, 0, 40, 40)])
    frame = np.full((40, 40, 3), 50, np.uint8)
    assert det.update(frame)
    seen = 0
    for level in range(52, 152, 2):
        frame[8:16, 8:16] = level
        seen += det.update(frame.copy())
    assert seen >= 4 and not det.update(frame)


def test_a_move_is_seen_after_the_frame_got_another_size(calibration):
    """The player selects a larger region, or the display gets another resolution."""
    h = Harness(calibration, seed=1)
    scale = [0.6]

    def grab():
        frame = h.game.frame()
        size = [round(n * scale[0]) for n in frame.shape[1::-1]]
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)

    h.ctrl.source = CallableSource(grab)
    assert h.settle().status == Status.READY
    scale[0] = 1.0
    h.tick(8)
    for _ in range(4):
        h.run(h.game.opponent_move(frames=4), settle=8)
        snap = h.settle()
        assert snap.status == Status.READY and snap.pid == h.truth_pid()
    assert not h.violations


@pytest.mark.parametrize("frames", [8, 20])
def test_a_tile_that_fades_in_slowly_replaces_the_result(calibration, frames):
    h = Harness(calibration, seed=2)
    assert h.settle().status == Status.READY
    before = h.ctrl.snapshot.pid
    for _ in h.game.opponent_move(frames=frames):
        h.clock.t += 0.1
        h.ctrl.tick()
    snap = h.settle()
    assert snap.pid == h.truth_pid() != before


def test_process_solver_keeps_only_newest():
    from tilelens.rules.board import Board

    profile_path = demo_profile_dir() / "demo_garden.toml"
    solver = ProcessSolver(profile_path)
    try:
        assert solver.wait_ready(60), solver.fatal
        empty = ["." * 13] * 13
        solver.submit("a", empty, "AEINRST")
        solver.submit("b", empty, "AEINRS?")
        solver.submit("c", empty, "TONES??")
        outcomes: list[SolveOutcome] = []
        end = time.monotonic() + 60
        while time.monotonic() < end and not any(o.pid == "c" for o in outcomes):
            outcomes += solver.poll()
            time.sleep(0.01)
        pids = [o.pid for o in outcomes]
        assert pids[-1] == "c" and "b" not in pids
        result = outcomes[-1].result
        assert result.complete and result.moves
        assert Board.from_rows(empty).is_empty()
    finally:
        solver.close()
    assert not solver._proc.is_alive()


def test_solver_failure_is_reported(calibration):
    h = Harness(calibration)

    class Dead(InlineSolver):
        fatal = None

        def poll(self):
            self.fatal = "word list not found"
            return []

    h.ctrl.solver = Dead(h.game.gen)
    snap = h.settle(fix=False)
    assert snap.status == Status.CHECK and "Solver stopped" in snap.detail
    assert snap.result is None


def test_solver_worker_exits_when_parent_dies(tmp_path):
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        f"""
        import os, sys, time
        from tilelens.state.worker import ProcessSolver

        if __name__ == "__main__":
            s = ProcessSolver({str(demo_profile_dir() / "demo_pocket.toml")!r})
            s.wait_ready(60)
            print(s._proc.pid, flush=True)
            os._exit(0)
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    pid = int(out.stdout.strip().splitlines()[-1])
    deadline = time.monotonic() + 10
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.1)
    assert not alive


def test_holding_a_suggestion_through_placing_and_the_next_rack(calibration):
    h = Harness(calibration)
    h.settle()
    shown = h.ctrl.snapshot
    assert h.ctrl.hold_move(0)
    searches = h.ctrl.searches_started
    h.run(h.game.place_best(), settle=3)
    snap = h.ctrl.snapshot
    assert h.ctrl.hold is not None and snap.held == 0
    assert snap.pid == shown.pid and h.ctrl.searches_started == searches
    h.run(h.game.submit(), settle=3)
    for _ in range(40):
        if h.ctrl.hold is None:
            break
        h.tick()
    snap = h.settle(40)
    assert h.ctrl.hold is None and snap.held is None
    assert snap.status == Status.READY and snap.pid == h.truth_pid()
    assert snap.pid != shown.pid
