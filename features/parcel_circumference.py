"""Parcel circumference from its outline."""

import cv2


def get_parcel_circumference(parcel_contour):
    return cv2.arcLength(parcel_contour, True)


def measure_parcel_circumference(parcel, outline, cell):
    parcel.circumference_mm = float(cv2.arcLength(outline, True) * cell)
