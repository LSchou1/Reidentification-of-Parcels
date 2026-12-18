"""Connect the original report measurements to the Zivid frame data."""

import warnings

import numpy as np

import _feature_path
from features.label_orientation import relative_angle
from features.label_placement.placement import position_on_parcel


def measure_parcel_geometry(parcel, heights, frame, belt_distance):
    from features.bounding_cube.parcel_bounding_cube import getBoundingCube
    from features.volume.parcel_volume import getVolume

    args = parcel.contour, heights, frame, belt_distance
    dimensions = getBoundingCube(*args)
    valid_heights = heights[parcel.mask & np.isfinite(heights)]
    dimensions.remove(float(valid_heights.max()))
    parcel.length_mm, parcel.width_mm = dimensions
    parcel.height_mm = float(np.median(valid_heights))
    parcel.volume_cm3 = float(getVolume(*args))


def measure_parcel_color(parcel, cloud_bgr, sticker_corners):
    from features.avg_color_parcel.parcel_color import getParcelColor

    # A parcel covered entirely by stickers has no material colour.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        color = getParcelColor(parcel.contour, cloud_bgr, sticker_corners)
    parcel.color_lab = color if np.isfinite(color).all() else None


def measure_sticker_size(corners, heights, frame, belt_distance):
    from features.sticker_size.sticker_size import getStickerSize

    # The original routine samples depth at the four pixel indices.
    xy = corners.astype(int)
    cols, rows = xy.T
    if ((rows < 0) | (rows >= heights.shape[0]) | (cols < 0) | (cols >= heights.shape[1])).any():
        return None, None
    if not np.isfinite(heights[rows, cols]).all():
        return None, None
    return sorted(getStickerSize(corners, heights, frame, belt_distance), reverse=True)


def sticker_pose(parcel_box, corners):
    try:
        return {"center_uv": position_on_parcel(parcel_box, corners),
                "angle_deg": relative_angle(parcel_box, corners)}
    except ValueError:
        # A clipped or degenerate detection may not have four rectangular corners.
        return None
