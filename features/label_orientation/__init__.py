"""Measure label and barcode orientation from the model's OBB pixel corners."""
from math import atan2, degrees

import numpy as np

from features.label_placement.placement import box_points


def long_axis(points):
    """Angle of the longest OBB edge in image coordinates (degrees)."""
    corners = box_points(points)
    edges = np.roll(corners, -1, axis=0) - corners
    dx, dy = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    return degrees(atan2(dy, dx))


def relative_angle(parcel_points, object_points):
    """Signed angle in [-90, 90). Positive means clockwise in the image."""
    parcel_angle = long_axis(parcel_points)
    object_angle = long_axis(object_points)
    difference = object_angle - parcel_angle
    # An OBB edge represents the same axis when reversed by 180 degrees.
    return (difference + 90) % 180 - 90
