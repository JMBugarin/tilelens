from __future__ import annotations

import cv2
import numpy as np

Rect = tuple[int, int, int, int]


def _quarter(img: np.ndarray) -> np.ndarray:
    """Quarter size. OpenCV is 20 times faster when the factor is exactly 4, so up to three
    rows and columns at the edge are left out."""
    h, w = img.shape[:2]
    img = img[: h // 4 * 4 or h, : w // 4 * 4 or w]
    return cv2.resize(img, (w // 4 or 1, h // 4 or 1), interpolation=cv2.INTER_AREA)


class ChangeDetector:
    """Cheap pixel-change test on the board and rack, ignoring masked areas.

    Only decides whether a frame is worth reading again; what counts as a meaningful change
    is decided later from the recognized content.
    """

    def __init__(self, regions: list[Rect], masks: list[Rect] | None = None, threshold=6.0):
        self.regions = list(regions)
        self.masks = list(masks or [])
        self.threshold = threshold
        self._prev: np.ndarray | None = None
        self._shape: tuple[int, int] | None = None
        self._weight: np.ndarray | None = None

    def reset(self) -> None:
        self._prev = None

    def _build_weight(self, h: int, w: int) -> np.ndarray:
        weight = np.zeros((h, w), np.float32)
        for x, y, rw, rh in self.regions:
            weight[max(0, y) : max(0, y + rh), max(0, x) : max(0, x + rw)] = 1
        for x, y, rw, rh in self.masks:
            weight[max(0, y) : max(0, y + rh), max(0, x) : max(0, x + rw)] = 0
        return _quarter(weight) > 0.5

    def update(self, frame: np.ndarray) -> bool:
        """Return True if the watched pixels changed since the last call that returned True, so
        the small steps of a slow fade add up."""
        h, w = frame.shape[:2]
        if self._shape != (h, w):
            self._shape = (h, w)
            self._weight = self._build_weight(h, w)
            self._prev = None
        small = _quarter(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)).astype(np.int16)
        if self._prev is not None:
            if not self._weight.any():
                return False
            diff = np.abs(small - self._prev)[self._weight]
            if diff.max() <= self.threshold * 3 and diff.mean() <= self.threshold * 0.05:
                return False
        self._prev = small
        return True
