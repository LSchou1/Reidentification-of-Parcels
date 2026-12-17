"""Lab colour of the parcel material."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from label_features import Label, PixelMapping
    from parcel_features import Parcel


def mean_lab(color_img, mask, color_lab=None):
    """Mean CIE-LAB (OpenCV 8-bit scale) of BGR pixels under ``mask``, or None if it is empty."""
    lab = (cv2.cvtColor(color_img, cv2.COLOR_BGR2LAB) if color_lab is None else color_lab)[mask]
    return np.mean(lab, axis=0).astype(float).tolist() if len(lab) else None


def material_color(parcel: Parcel, labels: list[Label], cloud_bgr, mapping: PixelMapping, min_fraction=0.25,
                   color_lab=None, diagnostics=None, parcel_index=None):
    """Set ``parcel.color_lab`` to the colour of the parcel material, without its labels.

    Detected labels are excluded; undetected labels and glare are retained. The existing colour is kept if too
    little of the parcel remains after label removal.
    """
    if parcel.mask is None:
        return
    covered = np.zeros(parcel.mask.shape, bool)
    for label in labels:
        covered |= mapping.mask_to_cloud(label.mask, parcel.mask.shape).astype(bool)
    covered = cv2.dilate(covered.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)  # label edges/shadow
    if color_lab is None:
        color_lab = cv2.cvtColor(cloud_bgr, cv2.COLOR_BGR2LAB)
    minimum = min_fraction * np.count_nonzero(parcel.mask)
    material = parcel.mask & ~covered
    if np.count_nonzero(material) >= minimum:
        parcel.color_lab = mean_lab(cloud_bgr, material, color_lab)
        if diagnostics is not None and diagnostics.wants("assembly"):
            panels = np.hstack([parcel.mask.astype(np.uint8) * 255, covered.astype(np.uint8) * 255,
                                material.astype(np.uint8) * 255])
            diagnostics.record(
                "assembly", "material_color", image=panels, status="completed",
                explanation="Parcel material colour excludes detected labels.",
                parcel=parcel_index, strategy="labels_only",
                selected_fraction=float(np.count_nonzero(material) / max(np.count_nonzero(parcel.mask), 1)),
                minimum_fraction=min_fraction, color_lab=parcel.color_lab)
        return
    if diagnostics is not None and diagnostics.wants("assembly"):
        diagnostics.record("assembly", "material_color", status="fallback",
                           explanation="Too little material remained after exclusions; retained the existing parcel colour.",
                           parcel=parcel_index, minimum_fraction=min_fraction)
