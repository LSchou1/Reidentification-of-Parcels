"""Measure label and barcode orientation from the model's OBB pixel corners."""
import numpy as np

from features.label_placement.placement import box_points


def long_axis(points):
    """Angle of the longest OBB edge in image coordinates (degrees)."""
    corners = box_points(points)
    edges = np.roll(corners, -1, axis=0) - corners
    dx, dy = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    return np.degrees(np.arctan2(dy, dx))


def relative_angle(parcel_points, object_points):
    """Signed angle in [-90, 90). Positive means clockwise in the image."""
    difference = long_axis(object_points) - long_axis(parcel_points)
    # An OBB edge represents the same axis when reversed by 180 degrees.
    return float((difference + 90) % 180 - 90)
