"""Parcel center coordinates and image bounds."""

import cv2
import numpy as np


def measure_parcel_center(parcel, xyz, inside):
    parcel.center_xyz_mm = xyz[inside].mean(axis=0).tolist()


def measure_footprint_center(parcel, origin, rect, cell):
    parcel.center_plane_mm = (origin + (np.asarray(rect[0]) + 0.5) * cell).tolist()


def _image_bbox(contour, mapping):
    scale = np.array([mapping.col_stride, mapping.row_stride, mapping.col_stride, mapping.row_stride])
    offset = np.array([mapping.col_offset, mapping.row_offset, 0, 0])
    return np.round(np.array(cv2.boundingRect(contour)) * scale + offset).astype(int).tolist()
