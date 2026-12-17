"""Helpers used only by the legacy feature prototypes."""

import numpy as np


def box_points(values):
    """Accept four consecutive OBB corners, either flat or as four [x, y] pairs."""
    points = np.asarray(values, dtype=float)
    if points.size != 8 or not np.isfinite(points).all():
        raise ValueError('An OBB must contain eight finite coordinates.')
    points = points.reshape(4, 2)
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    tolerance = 1e-4 * max(lengths)
    if (min(lengths) <= 1e-8
            or not np.allclose(edges[0], -edges[2], atol=tolerance)
            or not np.allclose(edges[1], -edges[3], atol=tolerance)
            or abs(np.dot(edges[0], edges[1])) > 1e-4 * lengths[0] * lengths[1]):
        raise ValueError('Expected rectangular OBB corners in clockwise or counterclockwise order.')
    return points


def measure(lab_image, boundary, excluded):
    import cv2

    mask = np.zeros(lab_image.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [boundary], -1, 1, cv2.FILLED)
    region_pixels = cv2.countNonZero(mask)
    mask[excluded != 0] = 0
    used_pixels = cv2.countNonZero(mask)
    return {
        'box_pixels': region_pixels,
        'used_pixels': used_pixels,
        'mean_lab': list(cv2.mean(lab_image, mask=mask)[:3]) if used_pixels else None,
    }
