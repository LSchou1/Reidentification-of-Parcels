"""Image, conveyor and parcel-relative label orientation."""

import numpy as np

from .helpers import label_angle_on_parcel as label_angle_on_parcel


def _quad_angle_deg(quad):
    dx, dy = quad[1] - quad[0]
    angle = float(np.degrees(np.arctan2(dy, dx)))
    return (angle + 90.0) % 180.0 - 90.0


def measure_label_orientation(label, corners_uv, to_xyz, plane):
    long_axis = to_xyz(corners_uv[1]) - to_xyz(corners_uv[0])
    direction = long_axis @ plane.rotation.T
    label.orientation_deg = (float(np.degrees(np.arctan2(direction[1], direction[0]))) + 90.0) % 180.0 - 90.0
