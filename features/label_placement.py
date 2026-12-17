"""Place labels in fractions of a parcel's 2D bounding box."""

import cv2
import numpy as np

from .helpers import label_angle_on_parcel


def _parcel_frame(points):
    """Build the parcel coordinate system from its long and short sides."""
    next_corners = np.concatenate((points[1:], points[:1]), axis=0)
    edges = next_corners - points
    edge_lengths = np.linalg.norm(edges, axis=1)
    longest_length = edge_lengths.max()
    directions = []
    for edge, length in zip(edges, edge_lengths):
        if not np.isclose(length, longest_length, rtol=1e-6):
            continue
        direction = edge / length
        x, y = direction
        if x < -1e-8 or (abs(x) <= 1e-8 and y < 0):
            direction = -direction
        directions.append(direction)

    u_axis = max(directions, key=lambda axis: (round(float(axis[0]), 8), round(float(axis[1]), 8)))
    v_axis = np.array([-u_axis[1], u_axis[0]])
    axes = np.column_stack((u_axis, v_axis))
    corners_along_axes = points @ axes
    origin_on_axes = corners_along_axes.min(axis=0)
    side_lengths = corners_along_axes.max(axis=0) - origin_on_axes
    return axes, origin_on_axes, side_lengths


def _parcel_coordinates(pixel_points, frame):
    axes, origin_on_axes, side_lengths = frame
    return (pixel_points @ axes - origin_on_axes) / side_lengths


def label_placement_on_parcel(label, parcel, mapping):
    """Return the label centre as [u, v] fractions and its angle relative to the parcel."""
    parcel_box = cv2.boxPoints(cv2.minAreaRect(parcel.contour)).astype(np.float64)
    frame = _parcel_frame(parcel_box)
    center_image = np.asarray(label.center_px, dtype=np.float64)
    center_cloud = np.array([
        (center_image[0] - mapping.col_offset) / mapping.col_stride,
        (center_image[1] - mapping.row_offset) / mapping.row_stride,
    ])
    center_uv = _parcel_coordinates(center_cloud, frame).tolist()
    return {"center_uv": center_uv, "angle_deg": label_angle_on_parcel(label, parcel)}
