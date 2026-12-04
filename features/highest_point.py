"""Highest parcel point and standalone camera-depth measurement."""

import cv2
import numpy as np


def measure_parcel_highest_point(parcel, xyz, heights, inside):
    smoothed = cv2.medianBlur(np.where(inside, heights, 0.0).astype(np.float32), 5)
    row, column = np.unravel_index(np.argmax(np.where(inside, smoothed, -np.inf)), smoothed.shape)
    parcel.highest_point_px = (int(row), int(column))
    parcel.highest_point_xyz_mm = xyz[row, column].tolist()


def find_highest_point(xyz, min_z=700.0, max_z=1700.0):
    """Return (row, column, XYZ in mm), or None when no valid point exists.

    Smallest camera-Z represents greatest height only when the camera looks
    straight down at a reference surface perpendicular to its Z axis.
    """
    if xyz.ndim != 3 or xyz.shape[2] != 3:
        raise ValueError("Expected an organized XYZ array with shape (height, width, 3).")
    if not np.isfinite([min_z, max_z]).all() or not 0 < min_z < max_z:
        raise ValueError("Depth limits must be finite and satisfy 0 < min_z < max_z.")

    depth = xyz[:, :, 2]
    valid = np.isfinite(xyz).all(axis=2) & (depth >= min_z) & (depth <= max_z)
    if not valid.any():
        return None

    index = np.argmin(np.where(valid, depth, np.inf))
    row, column = np.unravel_index(index, depth.shape)
    return int(row), int(column), xyz[row, column].copy()
