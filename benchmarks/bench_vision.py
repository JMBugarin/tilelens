"""Recognition accuracy on synthetic boards.

Usage: uv run python benchmarks/bench_vision.py [--scenes N] [--views N] [--racks N] [--out FILE]

Each theme is calibrated on three of its own screens (as a user would calibrate on their own
game) and then read on N other screens. "ember" is the held-out theme: no recognizer parameter
was tuned while looking at it. The same screens are then read after a calibration on eight.

The second part shows zoomed views with panels over the board to the live loop, with an automatic
calibration. It counts what the reader doubts, what the loop asks the player about after its
word list has settled what it can, and what is wrong without a question.

The third part types one rack and then reads the racks of other views. Each question is answered,
as a player would, so it also shows what the answers do to the next racks.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_solver import hardware

from tilelens.capture.source import CallableSource
from tilelens.rules.profile import BLANK, demo_profile
from tilelens.state.controller import LiveController
from tilelens.synth.render import render
from tilelens.synth.scenes import demo_engine, random_scene
from tilelens.synth.themes import THEMES
from tilelens.synth.views import ViewSpec, random_view, render_view, with_appearance
from tilelens.vision.autoread import ViewReader, add_screen, calibrate_auto
from tilelens.vision.evaluate import Score, calibrate_on, score_reading, truth_rack
from tilelens.vision.recognizer import UNSEEN, CalibrationError, Recognizer

VIEW_SIZES = [(700, 470), (960, 640), (1500, 1000)]


def run(theme: str, scenes: int, cell: int, tentative: bool, screens: int = 3) -> dict:
    profile = demo_engine("demo_garden")[0]
    t0 = time.perf_counter()
    cal = calibrate_on(theme, range(1000, 1000 + screens), cell)
    cal_s = time.perf_counter() - t0
    rec = Recognizer(cal, profile)
    only_on_board = set(cal.templates) - set(cal.rack_templates)
    crossed = {"tiles": 0, "asked_about": 0, "wrong_without_a_question": 0}
    total = Score()
    times = []
    for seed in range(scenes):
        img, labels = render(random_scene(seed, theme=theme, cell=cell, tentative=tentative))
        reading = rec.read(img)
        times.append(reading.elapsed)
        total.merge(score_reading(reading, labels, f"{theme}:{seed}"))
        for tile, truth in zip(reading.rack, truth_rack(labels), strict=True):
            if truth in only_on_board:
                crossed["tiles"] += 1
                crossed["asked_about"] += tile.uncertain
                crossed["wrong_without_a_question"] += not tile.uncertain and tile.letter != truth
    out = total.summary()
    out["rack_letters_seen_only_on_the_board"] = crossed
    out["calibration_s"] = round(cal_s, 2)
    out["read_median_ms"] = round(statistics.median(times) * 1000, 1)
    out["read_worst_ms"] = round(max(times) * 1000, 1)
    out["silent_error_examples"] = total.details[:5]
    return out


class NoSearch:
    def submit(self, *position) -> None: ...

    def cancel(self) -> None: ...

    def poll(self) -> list:
        return []


COUNTS = (
    "calibration_screens_not_read",
    "views_not_found",
    "views_without_a_position",
    "tiles",
    "tiles_doubted_by_the_reader",
    "tiles_asked_about",
    "tiles_in_view_not_read",
    "tiles_wrong_without_a_question",
    "tiles_shown_as_empty_squares",
    "blanks",
    "blanks_doubted_by_the_reader",
    "blanks_asked_about",
    "blanks_shown_as_normal_tiles",
    "empty_squares_shown_as_tiles",
)


def run_views(theme: str, views: int) -> dict:
    profile = with_appearance(demo_profile("demo_garden"), theme)
    lexicon = demo_engine("demo_garden")[1]
    n = dict.fromkeys(COUNTS, 0)
    cal = None
    for s in range(1000, 1006):
        scene = random_scene(s, theme=theme, cell=40, tentative=False, min_turn=8)
        img, labels = render_view(scene, ViewSpec())
        try:
            if cal is None:
                cal = calibrate_auto(img, profile, truth_rack(labels))
            else:
                add_screen(cal, img, profile, truth_rack(labels))
        except CalibrationError:
            n["calibration_screens_not_read"] += 1
    for seed in range(views if cal is not None else 0):
        scene = random_scene(seed, theme=theme, cell=48, tentative=False, min_turn=8)
        img, labels = render_view(scene, random_view(random.Random(seed), VIEW_SIZES[seed % 3]))
        first = ViewReader(copy.deepcopy(cal), profile).read(img)
        clock = [0.0]
        loop = LiveController(
            CallableSource(lambda img=img: img),
            ViewReader(copy.deepcopy(cal), profile),
            NoSearch(),
            profile,
            lexicon.version,
            clock=lambda clock=clock: clock[0],
            lexicon=lexicon,
        )
        for _ in range(30):
            clock[0] += 0.1
            loop.tick()
        shown = loop.snapshot
        if not first.visible or shown.board is None:
            n["views_without_a_position" if first.visible else "views_not_found"] += 1
            continue
        asked = {where for kind, where, *_ in shown.unsure if kind == "cell"}
        for r, row in enumerate(labels["board"]):
            for c, tile in enumerate(row):
                now = "unknown" if shown.board.is_unknown(r, c) else shown.board.cells[r][c]
                if tile is None:
                    n["empty_squares_shown_as_tiles"] += now not in (None, "unknown")
                    continue
                read = first.cells[r][c]
                if read.state == UNSEEN and not labels["view"]["visible"][r][c]:
                    continue
                n["tiles_in_view_not_read"] += now == "unknown" and (r, c) not in asked
                for kind in ("tiles", "blanks")[: 1 + tile["blank"]]:
                    n[kind] += 1
                    n[f"{kind}_doubted_by_the_reader"] += read.uncertain
                    n[f"{kind}_asked_about"] += (r, c) in asked
                if now != "unknown":
                    n["tiles_wrong_without_a_question"] += now != (tile["letter"], tile["blank"])
                    n["tiles_shown_as_empty_squares"] += now is None
                    n["blanks_shown_as_normal_tiles"] += bool(tile["blank"] and now and not now[1])
    return n


RACK_COUNTS = ("tiles", "asked_about", "wrong_without_a_question", "first_racks_not_read")


def tile_at(labels: dict, rect) -> str | None:
    """What the rack slot under the middle of a found tile really holds."""
    x, y = rect[0] + rect[2] / 2, rect[1] + rect[3] / 2
    for (sx, sy, w, h), tile in zip(labels["view"]["rack_slots"], labels["rack"], strict=True):
        if tile and sx <= x <= sx + w and sy <= y <= sy + h:
            return BLANK if tile["blank"] else tile["letter"]
    return None


def run_racks(theme: str, views: int) -> dict:
    profile = with_appearance(demo_profile("demo_garden"), theme)
    n = dict.fromkeys(RACK_COUNTS, 0)
    for first in (1000, 1001, 1002, 1003):
        scene = random_scene(first, theme=theme, cell=40, tentative=False, min_turn=8)
        img, labels = render_view(scene, ViewSpec())
        try:
            reader = ViewReader(calibrate_auto(img, profile, truth_rack(labels)), profile)
        except CalibrationError:
            n["first_racks_not_read"] += 1
            continue
        for seed in range(views):
            scene = random_scene(seed, theme=theme, cell=48, tentative=False, min_turn=8)
            img, labels = render_view(scene, random_view(random.Random(seed), VIEW_SIZES[seed % 3]))
            reading = reader.read(img)
            answers = {}
            for i, tile in enumerate(reading.rack):
                truth = tile_at(labels, tile.rect)
                if truth is None:
                    continue
                n["tiles"] += 1
                if tile.uncertain:
                    answers[i] = truth
                elif (BLANK if tile.blank else tile.letter) != truth:
                    n["wrong_without_a_question"] += 1
            n["asked_about"] += len(answers)
            reader.learn(img, reading, {}, answers)
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=60)
    ap.add_argument("--views", type=int, default=60)
    ap.add_argument("--racks", type=int, default=20)
    ap.add_argument("--cell", type=int, default=36)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    report = {"hardware": hardware(), "cell_px": args.cell, "scenes_per_theme": args.scenes}
    themes = {}
    for name, theme in THEMES.items():
        themes[name] = {
            "held_out": theme.held_out,
            "played_tiles_only": run(name, args.scenes, args.cell, False),
            "with_tentative_tiles": run(name, args.scenes // 2, args.cell, True),
            "with_eight_calibration_screens": run(name, args.scenes, args.cell, False, 8),
        }
        s = themes[name]["played_tiles_only"]
        print(
            f"{name:7s} held_out={theme.held_out!s:5s} cells {s['cell_accuracy_pct']}% "
            f"flagged {s['cell_flagged_pct']}% silent {s['cell_silent_error_pct']}% | rack "
            f"{s['rack_accuracy_pct']}% silent {s['rack_silent_error_pct']}% | positions exact "
            f"{s['position_exact_pct']}% silent {s['position_silent_error_pct']}% | read "
            f"{s['read_median_ms']} ms median",
            file=sys.stderr,
        )
    report["themes"] = themes
    report["zoomed_views_per_theme"] = args.views
    with multiprocessing.Pool(3) as pool:
        counts = pool.starmap(run_views, [(name, args.views) for name in THEMES], chunksize=1)
        racks = pool.starmap(run_racks, [(name, args.racks) for name in THEMES], chunksize=1)
    report["zoomed_views"] = dict(zip(THEMES, counts, strict=True))
    report["zoomed_views_total"] = {k: sum(n[k] for n in counts) for k in COUNTS}
    print("zoomed views", report["zoomed_views_total"], file=sys.stderr)
    report["racks_after_one_typed_rack"] = dict(zip(THEMES, racks, strict=True))
    report["racks_after_one_typed_rack_total"] = {k: sum(n[k] for n in racks) for k in RACK_COUNTS}
    print("racks", report["racks_after_one_typed_rack_total"], file=sys.stderr)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
