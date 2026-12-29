"""How often the letter keys under a question hold the letter that the tile really shows.

Usage: uv run python benchmarks/bench_keys.py [--views N] [--first-seed N] [--out FILE]

The live loop reads boards that it knows little about, as in a first game, and each tile that it
asks about is compared with the keys that the panel would offer. Three kinds of picture:

- zoomed and covered views of drawn boards in every theme, with an automatic calibration from
  one typed rack
- whole drawn boards in every theme, with a calibration by hand on one screen
- the real board and the real racks, at several sizes, with a calibration that has not seen
  some of their letters
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bench_real import CASES, ROOT, load_lexicon, resample
from bench_vision import VIEW_SIZES, NoSearch, tile_at

from tilelens.capture.source import CallableSource
from tilelens.rules.profile import BLANK, demo_profile, load_profile
from tilelens.state.controller import LiveController
from tilelens.synth.render import render
from tilelens.synth.scenes import demo_engine, random_scene
from tilelens.synth.themes import THEMES
from tilelens.synth.views import ViewSpec, random_view, render_view, with_appearance
from tilelens.ui.glass_panel import _letters
from tilelens.vision.autoread import ViewReader, calibrate_auto
from tilelens.vision.evaluate import calibrate_on, truth_rack
from tilelens.vision.recognizer import Calibration, CalibrationError, Recognizer

COUNTS = ("tiles_asked_about", "first_key_right", "right_key_shown", "asked_about_no_tile")
SCALES = (0.5, 0.6, 0.7, 0.85, 1.0, 1.25)
UNSEEN_SETS = 12


def questions(img, reader, profile, lexicon) -> tuple:
    clock = [0.0]
    loop = LiveController(
        CallableSource(lambda: img),
        reader,
        NoSearch(),
        profile,
        lexicon.version,
        clock=lambda: clock[0],
        lexicon=lexicon,
    )
    for _ in range(14):
        clock[0] += 0.1
        loop.tick()
    return loop.snapshot.unsure, loop.last_reading


def tally(n: dict, asked, truth_of, seen: list | None = None) -> None:
    for entry in asked:
        kind, where = entry[:2]
        truth, keys = truth_of(kind, where), _letters(entry)
        if truth is None:
            n["asked_about_no_tile"] += 1
            continue
        if truth == BLANK:
            continue
        n["tiles_asked_about"] += 1
        n["first_key_right"] += keys[:1] == (truth,)
        n["right_key_shown"] += truth in keys
        if seen is not None:
            seen.append((kind, where, truth, keys))


def shown(tile: dict | None) -> str | None:
    if tile is None:
        return None
    return tile["letter"].lower() if tile["blank"] else tile["letter"]


def drawn_views(theme: str, seeds: range, seen=None) -> dict:
    profile = with_appearance(demo_profile("demo_garden"), theme)
    lexicon = demo_engine("demo_garden")[1]
    n = dict.fromkeys(COUNTS, 0)
    for first in (1000, 1001):
        scene = random_scene(first, theme=theme, cell=40, tentative=False, min_turn=8)
        img, labels = render_view(scene, ViewSpec())
        try:
            cal = calibrate_auto(img, profile, truth_rack(labels))
        except CalibrationError:
            continue
        for seed in seeds:
            scene = random_scene(seed, theme=theme, cell=48, tentative=False, min_turn=8)
            img, labels = render_view(scene, random_view(random.Random(seed), VIEW_SIZES[seed % 3]))
            reader = ViewReader(copy.deepcopy(cal), profile)
            asked, reading = questions(img, reader, profile, lexicon)

            def truth_of(kind, where, labels=labels, reading=reading):
                if kind == "rack":
                    return tile_at(labels, reading.rack[where].rect)
                return shown(labels["board"][where[0]][where[1]])

            tally(n, asked, truth_of, seen)
    return n


def drawn_boards(theme: str, seeds: range, seen=None) -> dict:
    profile, lexicon, _ = demo_engine("demo_garden")
    n = dict.fromkeys(COUNTS, 0)
    for first in (1000, 1001):
        cal = calibrate_on(theme, [first], 36)
        for seed in seeds:
            img, labels = render(random_scene(seed, theme=theme, cell=36, tentative=False))
            rack = truth_rack(labels)
            asked, reading = questions(
                img, Recognizer(copy.deepcopy(cal), profile), profile, lexicon
            )

            def truth_of(kind, where, labels=labels, rack=rack):
                if kind == "rack":
                    return rack[where]
                return shown(labels["board"][where[0]][where[1]])

            tally(n, asked, truth_of, seen)
    return n


def real_pictures(first: int = 0, seen=None) -> dict:
    cases = json.loads(CASES.read_text())["cases"]
    board = next(c for c in cases if c["kind"] == "board")
    racks = [c for c in cases if c["kind"] == "rack"]
    profile = load_profile(ROOT / board["profile"])
    known = Calibration.load(ROOT / board["calibration"])
    lexicon = load_lexicon(profile)
    picture = cv2.imread(str(ROOT / board["frame"]))
    n = dict.fromkeys(COUNTS, 0)
    letters = sorted(profile.alphabet)
    for i in range(first, first + UNSEEN_SETS):
        cal = copy.deepcopy(known)
        for ch in random.Random(i).sample(letters, 13):
            cal.templates.pop(ch, None)
            cal.rack_templates.pop(ch, None)
        case = racks[i % len(racks)]
        strip = cv2.imread(str(ROOT / case["frame"]))
        frame = np.vstack([picture, np.full((230, picture.shape[1], 3), (178, 214, 242), np.uint8)])
        frame[1260 : 1260 + strip.shape[0], 500 : 500 + strip.shape[1]] = strip
        for scale in SCALES:
            img = resample(frame, scale)
            reader = ViewReader(copy.deepcopy(cal), profile)
            asked, reading = questions(img, reader, profile, lexicon)
            grid, first = reading.grid, scale * 251
            r0 = round((scale * 79 - grid.y0) / grid.pitch_y)
            c0 = round((first - grid.x0) / grid.pitch_x)
            tiles = {
                (t["r"] + r0, t["c"] + c0): t["letter"].lower() if t.get("blank") else t["letter"]
                for t in board["tiles"]
            }

            def truth_of(kind, where, reading=reading, case=case, tiles=tiles, scale=scale):
                if kind == "cell":
                    return tiles.get(where)
                x, _, w, _ = reading.rack[where].rect
                width = cv2.imread(str(ROOT / case["frame"])).shape[1]
                return case["letters"][int(((x + w / 2) / scale - 500) / width * 7)]

            tally(n, asked, truth_of, seen)
    return n


def total(parts: list[dict]) -> dict:
    out = {k: sum(p[k] for p in parts) for k in COUNTS}
    asked = max(1, out["tiles_asked_about"])
    out["first_key_right_pct"] = round(100 * out["first_key_right"] / asked, 1)
    out["right_key_shown_pct"] = round(100 * out["right_key_shown"] / asked, 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", type=int, default=12)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    with multiprocessing.Pool(3) as pool:
        seeds = range(args.first_seed, args.first_seed + args.views)
        jobs = [(name, seeds) for name in THEMES]
        real = pool.apply_async(real_pictures, (args.first_seed,))
        views = pool.starmap(drawn_views, jobs, chunksize=1)
        boards = pool.starmap(drawn_boards, jobs, chunksize=1)
        real = real.get()
    report = {
        "views_per_theme": args.views,
        "first_seed": args.first_seed,
        "drawn_views": dict(zip(THEMES, views, strict=True)),
        "drawn_boards": dict(zip(THEMES, boards, strict=True)),
        "drawn_views_total": total(views),
        "drawn_boards_total": total(boards),
        "real_pictures": total([real]),
        "all": total([*views, *boards, real]),
    }
    for key in ("drawn_views_total", "drawn_boards_total", "real_pictures", "all"):
        print(key, report[key], file=sys.stderr)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
