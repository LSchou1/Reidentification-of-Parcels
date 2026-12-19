"""Apply the report's colour sampling and align SDK barcode boxes to the result."""

import numpy as np

import _feature_path


def align_cloud_color(frame, xyz, bgr, speed, transform):
    # Reuse the report's projection and interpolation. Keep the source pixels so the
    # SDK's barcode boxes can be located in the corrected image using the same map.
    from features.Pre_Processing import (
        DEFAULT_COLOR_DELAY_S, conveyor_direction_in_camera_frame, estimate_intrinsics, project, sample_bilinear,
    )

    shift_mm = speed * DEFAULT_COLOR_DELAY_S
    direction = conveyor_direction_in_camera_frame(transform)
    valid = np.isfinite(xyz).all(axis=2)
    rows, cols = np.nonzero(valid)
    u, v = project(xyz[valid] - shift_mm * direction, estimate_intrinsics(frame))
    height, width = bgr.shape[:2]
    inside = (u >= -0.5) & (u <= width - 0.5) & (v >= -0.5) & (v <= height - 0.5)
    rows, cols = rows[inside], cols[inside]
    u = np.clip(u[inside], 0, width - 1)
    v = np.clip(v[inside], 0, height - 1)

    corrected = bgr.copy()
    corrected[rows, cols] = sample_bilinear(bgr, u, v)
    source_pixels = np.full((height, width, 2), np.nan, np.float32)
    source_pixels[rows, cols] = np.column_stack((u, v))
    return corrected, source_pixels, {
        "applied": True, "speed_mm_s": float(speed), "delay_ms": DEFAULT_COLOR_DELAY_S * 1000,
        "shift_mm": shift_mm, "points_outside": int(valid.sum()) - len(rows),
    }


def register_barcode_box(box, source_pixels, mapping):
    """Find the corrected-image pixels which sampled colours inside an SDK box."""
    x, y, width, height = box
    x, y = (x - mapping.col_offset) / mapping.col_stride, (y - mapping.row_offset) / mapping.row_stride
    width, height = width / mapping.col_stride, height / mapping.row_stride
    source_x, source_y = source_pixels.transpose(2, 0, 1)
    rows, cols = np.nonzero((source_x >= x) & (source_x < x + width) &
                           (source_y >= y) & (source_y < y + height))
    if not len(rows):
        return None
    col, row = int(cols.min()), int(rows.min())
    return (round(col * mapping.col_stride + mapping.col_offset),
            round(row * mapping.row_stride + mapping.row_offset),
            max(2, round((int(cols.max()) - col + 1) * mapping.col_stride)),
            max(2, round((int(rows.max()) - row + 1) * mapping.row_stride)))
