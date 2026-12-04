"""Lab colour of the parcel material."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from label_features import Label, PixelMapping
    from parcel_features import Parcel


_PAPER_MIN_L = 204
_PAPER_MAX_AB = 12


def median_lab(color_img, mask, color_lab=None):
    """Median CIE-LAB (OpenCV 8-bit scale) of the BGR pixels under ``mask``, or None if it is empty."""
    lab = (cv2.cvtColor(color_img, cv2.COLOR_BGR2LAB) if color_lab is None else color_lab)[mask]
    return np.median(lab, axis=0).astype(float).tolist() if len(lab) else None


def _paper_mask(color_lab, min_l, max_ab):
    return ((color_lab[..., 0] >= min_l)
            & (np.abs(color_lab[..., 1].astype(np.int16) - 128) <= max_ab)
            & (np.abs(color_lab[..., 2].astype(np.int16) - 128) <= max_ab))


def material_color(parcel: Parcel, labels: list[Label], cloud_bgr, mapping: PixelMapping, min_fraction=0.25,
                   paper_min_l=_PAPER_MIN_L, paper_max_ab=_PAPER_MAX_AB, color_lab=None, paper_mask=None):
    """Set ``parcel.color_lab`` to the colour of the parcel material, without its labels.

    White labels pull the median colour of a box towards white, so the same box flipped onto its bare side
    would get another colour. Left out are the detected labels and all label-paper-white pixels (OpenCV LAB
    L >= ``paper_min_l``, i.e. L* >= 80, and nearly grey), which also covers undetected labels and glare.
    White bags measure L* 60-70 and are not affected. Kept unchanged if too little of the parcel remains.
    """
    if parcel.mask is None:
        return
    covered = np.zeros(parcel.mask.shape, bool)
    for label in labels:
        covered |= mapping.mask_to_cloud(label.mask, parcel.mask.shape).astype(bool)
    covered = cv2.dilate(covered.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)  # label edges/shadow
    if color_lab is None:
        color_lab = cv2.cvtColor(cloud_bgr, cv2.COLOR_BGR2LAB)
    if paper_mask is None:
        paper_mask = _paper_mask(color_lab, paper_min_l, paper_max_ab)
    minimum = min_fraction * np.count_nonzero(parcel.mask)
    for material in (parcel.mask & ~covered & ~paper_mask, parcel.mask & ~covered):
        if np.count_nonzero(material) >= minimum:
            parcel.color_lab = median_lab(cloud_bgr, material, color_lab)
            return
