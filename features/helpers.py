"""Shared geometry and colour helpers for parcel features."""

import numpy as np


def _quad_sides(quad):
    return float(np.linalg.norm(quad[1] - quad[0])), float(np.linalg.norm(quad[2] - quad[1]))


def label_angle_on_parcel(label, parcel):
    angle = None
    if label.orientation_deg is not None:
        angle = round((label.orientation_deg - parcel.orientation_deg + 90.0) % 180.0 - 90.0, 1)
    return angle
