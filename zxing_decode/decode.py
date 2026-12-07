"""Decode a barcode inside one YOLO oriented box on a full-resolution BGR image."""

from dataclasses import dataclass

import cv2
import numpy as np
import zxingcpp


@dataclass(frozen=True)
class Decoding:
    status: str
    text: str | None = None
    format: str | None = None


def decode_barcode(image, corners):
    """Return one valid reading inside the YOLO box, or an unread/ambiguous status."""
    quad = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
        return Decoding("unread")

    center = quad.mean(axis=0)
    padded = center + 1.15 * (quad - center)
    height, width = image.shape[:2]
    x0, y0 = np.floor(padded.min(axis=0)).astype(int)
    x1, y1 = np.ceil(padded.max(axis=0)).astype(int) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, width), min(y1, height)
    if min(x1 - x0, y1 - y0) < 2:
        return Decoding("unread")

    # Keep the original pixels and mask everything outside the padded OBB.
    origin = np.float32([x0, y0])
    crop = image[y0:y1, x0:x1].copy()
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    mask_points = np.rint(padded - origin).astype(np.int32)
    cv2.fillConvexPoly(mask, mask_points, 255)
    crop[mask == 0] = 255
    inner_box = quad - origin

    candidates = []
    for result in zxingcpp.read_barcodes(crop, text_mode=zxingcpp.TextMode.Plain):
        p = result.position
        points = (p.top_left, p.top_right, p.bottom_right, p.bottom_left)
        center_x = sum(point.x for point in points) / 4
        center_y = sum(point.y for point in points) / 4
        if result.valid and result.text and cv2.pointPolygonTest(inner_box, (center_x, center_y), False) >= 0:
            candidates.append(result)
    if len(candidates) != 1:
        return Decoding("ambiguous" if candidates else "unread")
    result = candidates[0]
    return Decoding("decoded", result.text, str(result.format))
