"""Decode a barcode inside one YOLO oriented box on a full-resolution BGR image."""

from dataclasses import dataclass

import cv2
import numpy as np
import zxingcpp

PREPROCESSING_METHODS = ("padded", "deskew", "sharpen", "combined")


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
    return _single_read(_crop_reads(image, quad, 1.15, masked=True))


def decode_preprocessing(image, corners) -> dict[str, Decoding]:
    """Compare padded, deskewed and sharpened crops without changing the source box."""
    quad = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
        return dict.fromkeys(PREPROCESSING_METHODS, Decoding("unread"))

    padded_reads = set(_crop_reads(image, quad, 1.40, masked=False))
    deskew_reads: set[Decoding] = set()
    sharpen_reads: set[Decoding] = set()
    center = quad.mean(axis=0)
    lengths = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    ordered = np.roll(quad, -int(np.argmax(lengths)), axis=0)
    for padding in (1.40, 1.75):
        padded = center + padding * (ordered - center)
        width = max(2, round(float(np.linalg.norm(padded[1] - padded[0]))))
        height = max(2, round(float(np.linalg.norm(padded[2] - padded[1]))))
        target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        transform = cv2.getPerspectiveTransform(padded, target)
        rectified = cv2.warpPerspective(image, transform, (width, height),
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        # Resize maps pixel centers, so project the original box with the same half-pixel offset.
        inner = (cv2.perspectiveTransform(quad[None], transform)[0] + 0.5) * 3 - 0.5
        gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
        for channel in (gray, rectified[:, :, 1]):
            blur = cv2.GaussianBlur(channel, (0, 0), 1.2)
            sharpened = cv2.addWeighted(channel, 2.0, blur, -1.0, 0)
            for pixels, reads in ((channel, deskew_reads), (sharpened, sharpen_reads)):
                enlarged = cv2.resize(pixels, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                reads.update(_reads_inside(enlarged, inner))

    return {
        "padded": _single_read(padded_reads),
        "deskew": _single_read(deskew_reads),
        "sharpen": _single_read(sharpen_reads),
        "combined": _single_read(padded_reads | deskew_reads | sharpen_reads),
    }


def _crop_reads(image, quad, padding, *, masked) -> list[Decoding]:
    center = quad.mean(axis=0)
    padded = center + padding * (quad - center)
    height, width = image.shape[:2]
    x0, y0 = np.floor(padded.min(axis=0)).astype(int)
    x1, y1 = np.ceil(padded.max(axis=0)).astype(int) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, width), min(y1, height)
    if min(x1 - x0, y1 - y0) < 2:
        return []

    origin = np.float32([x0, y0])
    crop = image[y0:y1, x0:x1]
    if masked:
        crop = crop.copy()
        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        mask_points = np.rint(padded - origin).astype(np.int32)
        cv2.fillConvexPoly(mask, mask_points, 255)
        crop[mask == 0] = 255
    return _reads_inside(crop, quad - origin)


def _reads_inside(image, box) -> list[Decoding]:
    candidates = []
    for result in zxingcpp.read_barcodes(image, text_mode=zxingcpp.TextMode.Plain):
        if not result.valid or not result.text:
            continue
        p = result.position
        points = (p.top_left, p.top_right, p.bottom_right, p.bottom_left)
        center_x = sum(point.x for point in points) / 4
        center_y = sum(point.y for point in points) / 4
        if cv2.pointPolygonTest(box, (center_x, center_y), False) >= 0:
            candidates.append(Decoding("decoded", result.text, str(result.format)))
    return candidates


def _single_read(candidates: list[Decoding] | set[Decoding]) -> Decoding:
    if len(candidates) != 1:
        return Decoding("ambiguous" if candidates else "unread")
    return next(iter(candidates))
