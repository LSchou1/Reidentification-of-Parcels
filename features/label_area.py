"""Area of a label in square millimetres."""

import cv2
import numpy as np


def measure_label_area(label, corners_uv):
    label.area_mm2 = float(cv2.contourArea(corners_uv.astype(np.float32)))
