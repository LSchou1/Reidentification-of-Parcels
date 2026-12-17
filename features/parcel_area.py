"""Parcel footprint areas used for the minimum-area filter."""

import cv2
import numpy as np


def get_parcel_area(parcel_contour):
    return cv2.contourArea(parcel_contour)


def measure_parcel_area(parcel, footprint, cell):
    parcel.area_mm2 = float(footprint.sum() * cell * cell)


def _visible_area_mm2(contour, xyz, plane):
    points = contour.reshape(-1, 2)
    outline = xyz[points[:, 1], points[:, 0]]
    outline = outline[np.all(np.isfinite(outline), axis=1)]
    if len(outline) < 3:
        return None
    flat = plane.to_plane_coords(outline)[:, :2].astype(np.float32)
    return float(cv2.contourArea(cv2.convexHull(flat)))
