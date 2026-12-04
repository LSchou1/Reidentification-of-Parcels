"""Ink coverage and fingerprint of the label print."""

import cv2
import numpy as np

from .helpers import _quad_sides


def _rectify(gray, quad, height=64, length=None):
    """Warp a quad to an axis-aligned image with p0->p1 along X."""
    side_a, side_b = _quad_sides(quad)
    if length is None:
        length = int(round(height * side_a / max(side_b, 1.0)))
    size = (max(int(length), 1), max(int(height), 1))
    target = np.array([[0, 0], [size[0] - 1, 0], [size[0] - 1, size[1] - 1], [0, size[1] - 1]], np.float32)
    return cv2.warpPerspective(gray, cv2.getPerspectiveTransform(quad.astype(np.float32), target), size)


def _dhash(image):
    small = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << i for i, bit in enumerate(bits) if bit))


def measure_label_print(label, gray, ink):
    label.ink_ratio = float(ink[label.mask].mean()) if label.mask.any() else None
    rectified = _rectify(gray, label.corners_px)
    label.dhash = _dhash(rectified)
    label.dhash_180 = _dhash(cv2.rotate(rectified, cv2.ROTATE_180))
