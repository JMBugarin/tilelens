"""Pictures of a whole game screen, put together from real ones: the board (zoomed and panned
under the interface), the rack, and the tile bag that the game draws in the rack's color."""

import random
from pathlib import Path

import cv2
import numpy as np

FIXTURES = Path(__file__).parent / "fixtures" / "discord"
SIZE = (1856, 1700)
BACKGROUND = (178, 214, 242)
TOP = 150  # the letterbox above the game
RACK_AT = (940, 1530)
RACK_TILE = 100
BAG_SCALE = 1.6  # the size of the bag where a rack tile is RACK_TILE wide
BAG_AT = (30, 1456)
FIRST_ROW, PITCH, ROWS = 79, 51.24, 12


def load(name, flags=cv2.IMREAD_COLOR):
    return cv2.imread(str(FIXTURES / name), flags)


def board():
    """The real board without the game's panels over its first two rows."""
    img = load("board-grown.png")
    top, below = FIRST_ROW, round(FIRST_ROW + ROWS * PITCH)
    height = round(2 * PITCH)
    clean = img[below : below + height].copy()
    img[: top + height] = BACKGROUND
    img[top : top + height] = clean
    img[1056:] = BACKGROUND
    return img


def lay(img, picture, at):
    """Put a picture with transparent parts on another one."""
    h, w = picture.shape[:2]
    x, y = at
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x0 >= x1 or y0 >= y1:
        return
    part = picture[y0 - y : y1 - y, x0 - x : x1 - x].astype(np.float32)
    alpha = part[:, :, 3:] / 255
    under = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = (part[:, :, :3] * alpha + under * (1 - alpha)).astype(np.uint8)


def bag(scale=BAG_SCALE, color=None, bubble=True, turn=0.0):
    """The bag, in another size, in the color of a drawn rack, or turned as when it moves."""
    img = load("bag.png", cv2.IMREAD_UNCHANGED)
    if not bubble:
        img = img[:, :157].copy()
        img[:100, 150:] = 0  # the bubble's tail
    if color is not None:
        body = np.linalg.norm(img[:, :, :3].astype(int) - (93, 132, 239), axis=2) < 60
        img[body, :3] = color
    h, w = img.shape[:2]
    how = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    if turn:
        spin = cv2.getRotationMatrix2D((w / 2, h / 2), turn, 0.9)
        img = cv2.warpAffine(img, spin, (w, h), flags=cv2.INTER_LINEAR)
    return cv2.resize(img, size, interpolation=how)


def rack(name="anjaikw", taken=()):
    """A real rack without the tiles that were taken out of it."""
    strip = load(f"rack-{name}.png")
    for i in taken:
        x = 24 + round(i * 112.8)
        strip[14:126, x - 3 : x + RACK_TILE + 4] = strip[70, 127:135].mean(axis=0)
    return strip


def screen(
    zoom=1.0, right=0, down=TOP, taken=(), bag_at=BAG_AT, look=None, name="anjaikw", world=None
):
    move = np.float32([[zoom, 0, right], [0, zoom, down]])
    img = cv2.warpAffine(
        board() if world is None else world,
        move,
        SIZE,
        flags=cv2.INTER_AREA if zoom < 1 else cv2.INTER_LINEAR,
        borderValue=BACKGROUND,
    )
    img[:TOP] = 0
    strip = rack(name, taken)
    x, y = RACK_AT
    img[y : y + strip.shape[0], x : x + strip.shape[1]] = strip
    if bag_at is not None:
        lay(img, bag() if look is None else look, bag_at)
    return img


def spots(count, seed, zoom=1.0, right=0, down=TOP):
    """Places of the bag over the edge of the board or a tile on it."""
    rng = random.Random(seed)
    x0, y0, x1, y1 = (v * zoom for v in (180, 300, 1500, 1000))
    return [
        (round(rng.uniform(x0, x1) + right), round(rng.uniform(y0, y1) + down))
        for _ in range(count)
    ]
