"""Label height above the conveyor and tilt."""

import numpy as np


def measure_label_height_and_tilt(label, center_xyz, normal, plane):
    label.height_above_conveyor_mm = float(plane.heights(center_xyz))
    label.tilt_deg = float(np.degrees(np.arccos(np.clip(abs(normal @ plane.normal), -1.0, 1.0))))
