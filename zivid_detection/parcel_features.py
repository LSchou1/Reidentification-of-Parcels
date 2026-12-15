"""Find parcels in the height map and extract simple re-identification features.

Fixed version of the "simple features" draft:
  * Segmentation thresholds the height above the conveyor (in mm, float) and runs ``findContours`` directly
    on the cleaned binary mask (no Canny, so outlines are closed and filled).
  * Area, circumference, length/width and volume are measured in millimetres in a top view of the belt
    (3D points projected onto the conveyor plane), so they do not depend on parcel height or position.
  * Hue is a circular mean over saturated pixels only (red no longer averages to cyan), and is ``None``
    for white/grey/black parcels where hue is meaningless.
  * Anything already present on the empty belt (guards, rails) is masked out. Objects cut off by the top or
    bottom field-of-view edge (parcels entering/leaving along the belt) are not parcels; they can be returned
    as ``PartialParcel``. Touching only the left/right view edge does not make a parcel partial.

All masks/contours here are in point-cloud resolution (see ``PixelMapping`` for the mapping to 2D pixels).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

import _feature_path
from features.highest_point import measure_parcel_highest_point
from features.parcel_area import _visible_area_mm2, get_parcel_area, measure_parcel_area
from features.parcel_circumference import get_parcel_circumference, measure_parcel_circumference
from features.parcel_color import median_lab
from features.parcel_dimensions import measure_parcel_dimensions
from features.parcel_height import measure_parcel_height
from features.parcel_hsv import get_parcel_hue_saturation
from features.parcel_orientation import measure_parcel_orientation
from features.parcel_position import measure_footprint_center, measure_parcel_center
from features.parcel_volume import measure_parcel_volume


@dataclass
class ParcelConfig:
    min_height_mm: float = 6.0  # teammate's binary threshold (mmPerIntensity = 1)
    min_area_mm2: float = 5000.0  # ~7 x 7 cm; replaces the 25000 px limit, which depended on distance
    open_px: int = 5  # removes isolated noise
    close_px: int = 9  # fills small holes/missing points on shiny bags
    top_view_mm: float = 2.0  # grid size of the top view used for mm measurements
    ignore_border_touching: bool = True  # also covers the camera's no-data band around the field of view
    fov_margin_px: int = 15  # contours this close to the field-of-view edge are cut off (partial parcels)
    fov_smooth_px: int = 31  # median window of the field-of-view edge, so dark spots/shadows do not dent it
    partial_sides: tuple = ("top", "bottom")  # view edges along the belt travel: cut off there = partial parcel
    background_margin_px: int = 7  # growth of the empty-belt obstacle mask (rails etc.)
    min_saturation: int = 40  # 0-255; pixels below are "uncoloured" and do not vote for hue
    min_value: int = 40


@dataclass
class Parcel:
    contour: np.ndarray = field(repr=False)  # (N, 1, 2) in point-cloud pixels (x, y)
    mask: np.ndarray = field(repr=False)  # bool, point-cloud resolution
    area_px: float = 0.0
    circumference_px: float = 0.0
    area_mm2: float | None = None
    circumference_mm: float | None = None
    length_mm: float | None = None
    width_mm: float | None = None
    orientation_deg: float | None = None  # long axis in conveyor XY
    max_height_mm: float | None = None  # robust (99th percentile) height above the belt
    mean_height_mm: float | None = None
    volume_cm3: float | None = None  # top-view footprint x height (assumes solid below the visible top)
    highest_point_px: tuple | None = None  # (row, column) in the point cloud
    highest_point_xyz_mm: list | None = None
    center_xyz_mm: list | None = None
    center_plane_mm: list | None = None  # centre of the top-view footprint rectangle in conveyor XY
    hue_deg: float | None = None  # 0-360, None when the parcel is not coloured
    saturation: float | None = None  # mean over the parcel, 0-255 (teammate's definition)
    value: float | None = None  # mean brightness, 0-255
    colored_fraction: float | None = None
    color_lab: list | None = None  # median CIE-LAB of the parcel (OpenCV 8-bit scale, like Label.paper_lab)

    @property
    def center_px(self):
        moments = cv2.moments(self.contour)
        if moments["m00"] == 0:
            return self.contour.reshape(-1, 2).mean(axis=0)
        return np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]])

    def contains_cloud_pixel(self, row, column):
        return 0 <= row < self.mask.shape[0] and 0 <= column < self.mask.shape[1] and bool(self.mask[row, column])

    def to_dict(self):
        def r(value, digits=1):
            return None if value is None else round(float(value), digits)

        return {
            "center_px": [round(float(v), 1) for v in self.center_px],
            "area_px": r(self.area_px, 0),
            "circumference_px": r(self.circumference_px),
            "area_mm2": r(self.area_mm2, 0),
            "circumference_mm": r(self.circumference_mm),
            "length_mm": r(self.length_mm),
            "width_mm": r(self.width_mm),
            "orientation_deg": r(self.orientation_deg),
            "max_height_mm": r(self.max_height_mm),
            "mean_height_mm": r(self.mean_height_mm),
            "volume_cm3": r(self.volume_cm3, 0),
            "highest_point_px": None if self.highest_point_px is None else list(self.highest_point_px),
            "highest_point_xyz_mm": None if self.highest_point_xyz_mm is None else [r(v) for v in self.highest_point_xyz_mm],
            "center_xyz_mm": None if self.center_xyz_mm is None else [r(v) for v in self.center_xyz_mm],
            "center_plane_mm": None if self.center_plane_mm is None else [r(v) for v in self.center_plane_mm],
            "bbox_px": [int(v) for v in cv2.boundingRect(self.contour)],
            "hue_deg": r(self.hue_deg),
            "saturation": r(self.saturation),
            "value": r(self.value),
            "colored_fraction": r(self.colored_fraction, 3),
            "color_lab": None if self.color_lab is None else [r(v) for v in self.color_lab],
        }


# ------------------------------------------------------------------------------- simple features (fixed)
def _edge_profile(valid, smooth_px):
    """Per column, the first and last row of the field of view (rows+1/-1 where a column has no data)."""
    rows = valid.shape[0]
    has = valid.any(axis=0)
    first = np.where(has, valid.argmax(axis=0), rows).astype(np.float32)
    last = np.where(has, rows - 1 - valid[::-1].argmax(axis=0), -1).astype(np.float32)
    if smooth_px > 1 and len(first) >= smooth_px:
        from scipy.ndimage import median_filter

        first = median_filter(first, smooth_px, mode="nearest")
        last = median_filter(last, smooth_px, mode="nearest")
    return first, last


def _field_of_view(height_map, config: ParcelConfig):
    valid = cv2.morphologyEx(np.isfinite(height_map).astype(np.uint8), cv2.MORPH_OPEN,
                             np.ones((5, 5), np.uint8)).astype(bool)
    rows, cols = valid.shape
    top, bottom = _edge_profile(valid, config.fov_smooth_px)
    left, right = _edge_profile(valid.T, config.fov_smooth_px)
    row_index, col_index = np.arange(rows)[:, None], np.arange(cols)[None, :]
    inside = ((row_index >= top[None, :]) & (row_index <= bottom[None, :])
              & (col_index >= left[:, None]) & (col_index <= right[:, None]))
    inside[[0, -1], :] = False
    inside[:, [0, -1]] = False
    size = 2 * config.fov_margin_px + 1
    edge = cv2.dilate((~inside).astype(np.uint8), np.ones((size, size), np.uint8)).astype(bool)
    return edge, (top, bottom, left, right)


def field_of_view_edge(height_map, config: ParcelConfig | None = None):
    """Bool mask of pixels within ``fov_margin_px`` of the camera's field-of-view edge or the image border.

    The camera returns no points in a band around the image (wider on some sides, it varies with the
    scene), so a parcel cut off by that band does not touch the image border. The field of view is taken
    per column (top/bottom) and per row (left/right) from the valid points: holes and shadows *inside* the
    view do not count as its edge, and a median over ``fov_smooth_px`` ignores stray points in the band.
    """
    return _field_of_view(height_map, config or ParcelConfig())[0]


def clipped_sides(contour, edge_mask, margin_px, profiles):
    """Which field-of-view edges ("top", "bottom", "left", "right") cut off a contour.

    ``profiles`` are the view's per-column top/bottom and per-row left/right limits. Each contour point on
    the edge counts for the limit it is closest to, straight up, down, left or right, so a slanted or
    curved edge is still named after the side of the view it belongs to.
    """
    points = contour.reshape(-1, 2)
    on_edge = points[edge_mask[points[:, 1], points[:, 0]]]
    if not len(on_edge):
        return []
    top, bottom, left, right = profiles
    rows, cols = edge_mask.shape
    x, y = on_edge[:, 0], on_edge[:, 1]
    distances = np.stack([np.minimum(y - top[x], y), np.minimum(bottom[x] - y, rows - 1 - y),
                          np.minimum(x - left[y], x), np.minimum(right[y] - x, cols - 1 - x)])
    counts = np.bincount(distances.argmin(axis=0), minlength=4)
    sides = [side for side, count in zip(("top", "bottom", "left", "right"), counts) if count >= 2 * margin_px]
    return sides or [("top", "bottom", "left", "right")[int(counts.argmax())]]


def get_parcel_contours(height_map, config: ParcelConfig | None = None, ignore_mask=None, partial=None,
                        diagnostics=None):
    """Outer contours of everything higher than ``min_height_mm`` above the belt (point-cloud pixels).

    ``height_map`` is a float array in mm (NaN = no data). Contours smaller than ``min_area_mm2`` are
    filtered later, in ``extract_parcels``, where the mm scale is known. With ``ignore_border_touching``,
    contours cut off by one of the ``partial_sides`` of the field of view are left out; pass a list as
    ``partial`` to receive them as ``(contour, sides)`` (all cut-off sides, e.g. top and left).
    """
    config = config or ParcelConfig()
    binary = (np.nan_to_num(height_map, nan=0.0) > config.min_height_mm).astype(np.uint8) * 255
    if diagnostics is not None and diagnostics.wants("parcels"):
        diagnostics.record("parcels", "height_threshold", image=binary,
                           explanation="Raw height threshold before guard removal and morphology.",
                           min_height_mm=config.min_height_mm)
    if ignore_mask is not None:
        binary[ignore_mask] = 0
        if diagnostics is not None and diagnostics.wants("parcels"):
            diagnostics.record("parcels", "guard_removal", image=binary,
                               explanation="Threshold mask after removing the empty-belt guard mask.")
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((config.open_px, config.open_px), np.uint8))
    if diagnostics is not None and diagnostics.wants("parcels"):
        diagnostics.record("parcels", "morphological_opening", image=binary,
                           explanation="Opening removes isolated foreground noise.", kernel_px=config.open_px)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((config.close_px, config.close_px), np.uint8))
    if diagnostics is not None and diagnostics.wants("parcels"):
        diagnostics.record("parcels", "morphological_closing", image=binary,
                           explanation="Closing fills small holes and gaps.", kernel_px=config.close_px)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if diagnostics is not None and diagnostics.wants("parcels"):
        contours_image = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(contours_image, contours, -1, (0, 0, 255), 2)
        diagnostics.record("parcels", "candidate_contours", image=contours_image,
                           status="completed" if contours else "no candidates",
                           explanation="External contours detected after morphology.", candidate_count=len(contours))
    if not config.ignore_border_touching:
        return list(contours)
    edge, profiles = _field_of_view(height_map, config) if contours else (None, None)
    if diagnostics is not None and diagnostics.wants("parcels"):
        diagnostics.record("parcels", "field_of_view_edge", image=edge,
                           status="completed" if contours else "not applicable",
                           explanation=("Field-of-view edge band and smoothed row/column limits."
                                        if contours else "No contours; edge classification was not needed."),
                           margin_px=config.fov_margin_px,
                           profiles=None if profiles is None else profiles)
    result = []
    for index, contour in enumerate(contours):
        sides = clipped_sides(contour, edge, config.fov_margin_px, profiles)
        if diagnostics is not None and diagnostics.wants("parcels"):
            image = cv2.cvtColor(edge.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(image, [contour], -1, (0, 255, 0), 2)
            diagnostics.record("parcels", "field_edge_classification", image=image,
                               status="partial" if set(sides) & set(config.partial_sides) else "whole",
                               explanation="Candidate compared with the measured field-of-view edge.",
                               candidate=index, clipped_sides=sides, partial_sides=config.partial_sides,
                               fov_margin_px=config.fov_margin_px)
        if not set(sides) & set(config.partial_sides):
            result.append(contour)
        elif partial is not None:
            partial.append((contour, sides))
    return result


def get_region_contours(height_map, regions, config: ParcelConfig | None = None, ignore_mask=None, partial=None,
                        diagnostics=None, dilation_radius_px=(0, 0)):
    """Like ``get_parcel_contours``, but one parcel per region (e.g. a YOLO parcel box) instead of per blob.

    ``regions`` are bool masks in point-cloud resolution, most confident first. Each keeps only the cleaned
    points higher than ``min_height_mm`` inside it that no earlier region claimed, and its largest contour.
    Isolated regions may be dilated to recover parcel edges clipped by a tight box; overlapping regions are not.
    """
    config = config or ParcelConfig()
    row_radius, col_radius = dilation_radius_px
    if row_radius < 0 or col_radius < 0:
        raise ValueError("YOLO region dilation radii must be non-negative")
    kernel = (cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * col_radius + 1, 2 * row_radius + 1))
        if row_radius or col_radius else None)
    high = np.nan_to_num(height_map, nan=0.0) > config.min_height_mm
    if ignore_mask is not None:
        high &= ~ignore_mask
    taken = np.zeros(high.shape, bool)
    edge, profiles = _field_of_view(height_map, config) if len(regions) else (None, None)
    edge_margin = (cv2.dilate(edge.astype(np.uint8), kernel) > 0
                   if edge is not None and kernel is not None else edge)
    region_union = np.logical_or.reduce(regions) if regions else np.zeros(high.shape, bool)
    bounds = []
    for region in regions:
        rows, cols = np.nonzero(region)
        bounds.append(None if not len(rows) else (rows.min(), rows.max() + 1, cols.min(), cols.max() + 1))
    overlaps = [False] * len(regions)
    for index, bounds_a in enumerate(bounds):
        if bounds_a is None:
            continue
        for other_index in range(index + 1, len(regions)):
            bounds_b = bounds[other_index]
            if bounds_b is None:
                continue
            row_start, row_end = max(bounds_a[0], bounds_b[0]), min(bounds_a[1], bounds_b[1])
            col_start, col_end = max(bounds_a[2], bounds_b[2]), min(bounds_a[3], bounds_b[3])
            if (row_start < row_end and col_start < col_end
                    and np.any(regions[index][row_start:row_end, col_start:col_end]
                               & regions[other_index][row_start:row_end, col_start:col_end])):
                overlaps[index] = overlaps[other_index] = True
    result = []
    for index, region in enumerate(regions):
        expanded = False
        if (kernel is not None and not overlaps[index]
                and (edge_margin is None or not np.any(region & edge_margin))):
            region = cv2.dilate(region.astype(np.uint8), kernel) > 0
            region &= ~(region_union & ~regions[index])
            expanded = True
        binary = (high & region & ~taken).astype(np.uint8) * 255
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((config.open_px, config.open_px), np.uint8))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((config.close_px, config.close_px), np.uint8))
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if diagnostics is not None and diagnostics.wants("parcels"):
            diagnostics.record("parcels", "yolo_region_segmentation", image=binary,
                               status="completed" if contours else "no candidates",
                               explanation="Height mask restricted to this selected YOLO parcel region.",
                               region=index, candidate_contours=len(contours), overlapping_box=overlaps[index],
                               outline_expanded=expanded, dilation_radius_px=dilation_radius_px)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        filled = np.zeros(high.shape, np.uint8)
        cv2.drawContours(filled, [contour], -1, 1, -1)
        taken |= filled.astype(bool)
        sides = clipped_sides(contour, edge, config.fov_margin_px, profiles) if config.ignore_border_touching else []
        if not set(sides) & set(config.partial_sides):
            result.append(contour)
        elif partial is not None:
            partial.append((contour, sides))
    return result


# ---------------------------------------------------------------------------------------- pipeline
def height_map(xyz, plane):
    """Height above the conveyor in mm (float32, NaN where the camera has no point)."""
    return plane.heights(xyz).astype(np.float32)


def background_mask(empty_xyz, plane, config: ParcelConfig | None = None):
    """Raised obstacles and pixels beyond the empty belt's side boundaries; fixed camera only."""
    config = config or ParcelConfig()
    heights = height_map(empty_xyz, plane)
    high = (heights > config.min_height_mm).astype(np.uint8)
    belt = np.isfinite(heights) & (np.abs(heights) <= config.min_height_mm)
    left, right = _edge_profile(belt.T, 1)
    columns = np.arange(heights.shape[1])[None, :]
    # Missing guard returns must not open gaps outside the calibrated belt.
    high |= (belt.any(axis=1)[:, None]
             & ((columns < left[:, None]) | (columns > right[:, None]))).astype(np.uint8)
    size = 2 * config.background_margin_px + 1
    return cv2.dilate(high, np.ones((size, size), np.uint8)).astype(bool)


def empty_belt_mismatch(heights, empty_shape, below_mm=15.0, max_below_fraction=0.05, diagnostics=None):
    """Why the empty-belt capture does not fit this frame's camera placement, or None if it fits.

    Nothing can be below the belt, so many points far below the empty-belt plane mean the camera moved (or the
    capture is from another setup). Matching captures have < 0.5 % of points 15 mm below; a mismatch > 10 %.
    """
    if tuple(empty_shape) != tuple(heights.shape):
        reason = f"point cloud is {heights.shape[1]}x{heights.shape[0]}, the empty belt " \
            f"{empty_shape[1]}x{empty_shape[0]}"
        if diagnostics is not None and diagnostics.wants("calibration"):
            diagnostics.record("calibration", "placement_check", status="failed", explanation=reason,
                               frame_cloud_shape=heights.shape, empty_cloud_shape=empty_shape)
        return reason
    valid = heights[np.isfinite(heights)]
    below = float(np.mean(valid < -below_mm)) if valid.size else 0.0
    mismatch = below > max_below_fraction
    if diagnostics is not None and diagnostics.wants("calibration"):
        diagnostics.record("calibration", "placement_check", status="failed" if mismatch else "passed",
                           explanation=(f"{below:.1%} of valid points are below -{below_mm:g} mm; "
                                        f"maximum allowed is {max_below_fraction:.1%}."),
                           below_fraction=below, below_threshold_mm=below_mm,
                           maximum_fraction=max_below_fraction, valid_points=int(valid.size))
    if mismatch:
        return f"{below:.0%} of the points are more than {below_mm:g} mm below the empty-belt plane"
    return None


def _top_view(points_plane, cell_mm, close_px=3):
    """Rasterize plane coordinates (N, 3) into a top-view grid; returns (mask, max height per cell, origin)."""
    origin = points_plane[:, :2].min(axis=0) - 2 * cell_mm
    cells = np.floor((points_plane[:, :2] - origin) / cell_mm).astype(np.int64)
    shape = (int(cells[:, 1].max()) + 3, int(cells[:, 0].max()) + 3)
    heights = np.zeros(shape, np.float32)
    np.maximum.at(heights, (cells[:, 1], cells[:, 0]), points_plane[:, 2].astype(np.float32))
    hit = (heights > 0).astype(np.uint8)
    hit = cv2.morphologyEx(hit, cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))
    return hit, heights, origin


def measure_parcel(parcel: Parcel, xyz, heights, plane, color_img=None, config: ParcelConfig | None = None,
                   color_lab=None, color_hsv=None, diagnostics=None, parcel_index=None):
    config = config or ParcelConfig()
    inside = parcel.mask & np.isfinite(heights) & (heights > config.min_height_mm)
    if inside.sum() < 10:
        if diagnostics is not None and diagnostics.wants("parcels"):
            diagnostics.record("parcels", "measurement", status="fallback",
                               explanation="Fewer than 10 valid above-threshold 3D points; measurements unavailable.",
                               candidate=parcel_index, valid_points=int(inside.sum()))
        return
    parcel_heights = heights[inside]
    measure_parcel_height(parcel, parcel_heights)
    measure_parcel_center(parcel, xyz, inside)

    measure_parcel_highest_point(parcel, xyz, heights, inside)

    cell = config.top_view_mm
    hit, cell_heights, origin = _top_view(plane.to_plane_coords(xyz[inside]), cell)
    contours, _ = cv2.findContours(hit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea)
    footprint = np.zeros_like(hit)
    cv2.drawContours(footprint, [outline], -1, 1, -1)
    measure_parcel_area(parcel, footprint, cell)
    measure_parcel_circumference(parcel, outline, cell)
    rect = cv2.minAreaRect(outline)
    measure_parcel_dimensions(parcel, rect, cell)
    measure_parcel_orientation(parcel, rect)
    measure_footprint_center(parcel, origin, rect, cell)
    if diagnostics is not None and diagnostics.wants("parcels"):
        footprint_image = cv2.cvtColor(footprint.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(footprint_image, [outline], -1, (0, 255, 0), 1)
        cv2.polylines(footprint_image, [np.round(cv2.boxPoints(rect)).astype(np.int32)], True, (0, 0, 255), 1)
        diagnostics.record("parcels", "measurement_footprint", image=footprint_image,
                           explanation="Actual parcel footprint grid used for area, dimensions and volume.",
                           candidate=parcel_index, cell_mm=cell, origin_plane_mm=origin,
                           length_mm=parcel.length_mm, width_mm=parcel.width_mm,
                           height_99th_mm=parcel.max_height_mm, mean_height_mm=parcel.mean_height_mm,
                           volume_cm3=parcel.volume_cm3, highest_point_px=parcel.highest_point_px)

    measure_parcel_volume(parcel, footprint, cell_heights, parcel_heights, cell)

    if color_img is not None:
        parcel.hue_deg, parcel.saturation, parcel.value, parcel.colored_fraction = get_parcel_hue_saturation(
            color_img, parcel.mask, config.min_saturation, config.min_value, color_hsv
        )
        lab = median_lab(color_img, parcel.mask, color_lab)
        if lab is not None:
            parcel.color_lab = lab


@dataclass
class PartialParcel:
    """An object cut off by the field-of-view edge (entering/leaving): recorded and drawn, never catalogued."""

    contour: np.ndarray = field(repr=False)
    sides: list
    area_mm2: float | None = None  # of the visible part (convex hull in the belt plane)

    @property
    def center_px(self):
        return self.contour.reshape(-1, 2).mean(axis=0)

    def to_dict(self):
        return {
            "center_px": [round(float(v), 1) for v in self.center_px],
            "bbox_px": [int(v) for v in cv2.boundingRect(self.contour)],
            "clipped": self.sides,
            "visible_area_mm2": None if self.area_mm2 is None else round(float(self.area_mm2)),
        }


def extract_parcels(xyz, plane, color_img=None, config: ParcelConfig | None = None, ignore_mask=None,
                    heights=None, color_lab=None, partial=None, regions=None, diagnostics=None,
                    region_dilation_px=(0, 0)):
    """Find and measure parcels; optional frame-wide ``heights``/``color_lab`` avoid repeated conversions.

    ``color_img`` must be BGR aligned with the point cloud; supplied LAB must be its OpenCV 8-bit conversion.
    Pass a list as ``partial`` to receive the parcels cut off by the field-of-view edge (``PartialParcel``).
    With ``regions`` (point-cloud bool masks, e.g. YOLO parcel boxes) parcels are segmented per region
    (``get_region_contours``) and then measured in 3D as usual.
    """
    config = config or ParcelConfig()
    if heights is None:
        heights = height_map(xyz, plane)
    if color_img is not None and color_lab is None:
        color_lab = cv2.cvtColor(color_img, cv2.COLOR_BGR2LAB)
    color_hsv = None if color_img is None else cv2.cvtColor(color_img, cv2.COLOR_BGR2HSV)
    parcels = []
    clipped = [] if partial is not None else None
    contours = (get_parcel_contours(heights, config, ignore_mask, clipped, diagnostics) if regions is None
                else get_region_contours(heights, regions, config, ignore_mask, clipped, diagnostics,
                                         region_dilation_px))
    for index, contour in enumerate(contours):
        mask = np.zeros(heights.shape, np.uint8)
        cv2.drawContours(mask, [contour], -1, 1, -1)
        parcel = Parcel(contour, mask.astype(bool), get_parcel_area(contour), get_parcel_circumference(contour))
        measure_parcel(parcel, xyz, heights, plane, color_img, config, color_lab, color_hsv, diagnostics, index)
        if parcel.area_mm2 is not None and parcel.area_mm2 >= config.min_area_mm2:
            parcels.append(parcel)
            accepted = True
        else:
            accepted = False
        if diagnostics is not None and diagnostics.wants("parcels"):
            diagnostics.record("parcels", "minimum_area_filter", image=mask,
                               status="accepted" if accepted else "rejected",
                               explanation="Parcel kept only when measured footprint meets the minimum area.",
                               candidate=index, area_mm2=parcel.area_mm2, min_area_mm2=config.min_area_mm2)
    parcels.sort(key=lambda p: (p.center_px[1], p.center_px[0]))
    if partial is not None:
        for contour, sides in clipped:
            area = _visible_area_mm2(contour, xyz, plane)
            accepted = area is not None and area >= config.min_area_mm2
            if accepted:
                partial.append(PartialParcel(contour, sides, area))
            if diagnostics is not None and diagnostics.wants("parcels"):
                image = np.zeros(heights.shape, np.uint8)
                cv2.drawContours(image, [contour], -1, 255, 2)
                diagnostics.record("parcels", "partial_parcel", image=image,
                                   status="partial" if accepted else "rejected",
                                   explanation=("Candidate was cut by a configured travel-direction view edge."
                                                if accepted else
                                                "Partial candidate failed the minimum visible-area filter."),
                                   clipped_sides=sides, visible_area_mm2=area,
                                   min_area_mm2=config.min_area_mm2)
        partial.sort(key=lambda p: (p.center_px[1], p.center_px[0]))
    return parcels
