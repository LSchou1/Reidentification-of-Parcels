"""The label center relative to the parcel in millimetres."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .helpers import label_angle_on_parcel

if TYPE_CHECKING:
    from label_features import ConveyorPlane, Label
    from parcel_features import Parcel


def label_pose_on_parcel(label: Label, parcel: Parcel, plane: ConveyorPlane):
    """Label centre and long-axis angle in the parcel's frame (x = parcel long axis), in mm/degrees.

    Independent of where the parcel lies and how it is turned on the belt, except that the parcel's long
    axis has no direction: a parcel turned by 180 deg gives the negated offsets (the matcher tries both).
    """
    if label.center_xyz_mm is None or parcel.center_plane_mm is None or parcel.orientation_deg is None:
        return None
    offset = plane.to_plane_coords(label.center_xyz_mm)[:2] - np.asarray(parcel.center_plane_mm)
    theta = np.radians(parcel.orientation_deg)
    along, across = np.array([np.cos(theta), np.sin(theta)]), np.array([-np.sin(theta), np.cos(theta)])
    angle = label_angle_on_parcel(label, parcel)
    return {"offset_along_mm": round(float(offset @ along), 1), "offset_across_mm": round(float(offset @ across), 1),
            "angle_deg": angle}
