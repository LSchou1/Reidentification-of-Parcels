"""Orientation of the parcel footprint in conveyor coordinates."""

import cv2
import numpy as np


def measure_parcel_orientation(parcel, rect):
    corners = cv2.boxPoints(rect)
    edges = [corners[1] - corners[0], corners[2] - corners[1]]
    long_edge = max(edges, key=np.linalg.norm)  # grid x/y are conveyor x/y, so this angle is in conveyor XY
    parcel.orientation_deg = (float(np.degrees(np.arctan2(long_edge[1], long_edge[0]))) + 90.0) % 180.0 - 90.0
