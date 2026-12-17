"""Parcel hue, saturation and brightness statistics."""

import cv2
import numpy as np


def get_parcel_hue_saturation(color_img, parcel_mask, min_saturation=40, min_value=40, color_hsv=None):
    """Return (hue_deg, mean_saturation, mean_value, colored_fraction) inside a bool mask.

    ``color_img`` is BGR, aligned with the mask. Hue is the circular mean over saturated, non-dark pixels
    (OpenCV hue 0-179 -> degrees 0-360) and ``None`` if fewer than 5 % of the pixels are coloured.
    """
    hsv = (cv2.cvtColor(color_img, cv2.COLOR_BGR2HSV) if color_hsv is None else color_hsv)[parcel_mask]
    if len(hsv) == 0:
        return None, None, None, None
    hue = hsv[:, 0].astype(np.float64) * 2.0
    saturation = hsv[:, 1].astype(np.float64)
    value = hsv[:, 2].astype(np.float64)
    colored = (saturation >= min_saturation) & (value >= min_value)
    colored_fraction = float(colored.mean())
    hue_deg = None
    if colored_fraction >= 0.05:
        radians = np.radians(hue[colored])
        weights = saturation[colored]
        hue_deg = float(np.degrees(np.arctan2(np.sum(weights * np.sin(radians)), np.sum(weights * np.cos(radians)))) % 360.0)
    return hue_deg, float(saturation.mean()), float(value.mean()), colored_fraction
