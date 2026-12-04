r"""Find parcel labels and barcodes in Zivid 2D+3D captures and extract re-identification features.

Pipeline (per frame):
  1. Detect and decode barcodes with the licensed Zivid SDK barcode API (barcode_scanner.py) on the
     frame's Zivid 2D image: linear codes (Code128, Code39, Code93, EAN, UPC, ITF) and QR/Data Matrix.
     Linear candidates the SDK cannot decode are kept as unconfirmed candidates. They can join a label
     that was found, but they never create a label on their own. Image arrays and PNG files cannot be scanned.
  2. The SDK reports axis-aligned boxes and, for decoded codes, the read direction (SDK 2.19 ``orientation()``).
     Inside each SDK box, the rotated barcode outline is measured from the image gradients (bar band and code
     length; the bar direction too, unless the SDK gave it). Nothing is decoded or discovered outside the SDK
     boxes. If the outline cannot be measured, the SDK box is kept and marked as ``geometry: "sdk_box"``
     (approximate: no outline angle or size is reported, but ``read_angle_deg`` still is for decoded codes).
  3. Find the label (paper) edges around each code: the first straight colour/brightness step on each
     side in a print-removed LAB image. Worn or crumpled labels have no clean straight edges; for them the
     region with the paper colour under the code is grown instead. If neither gives a plausible label
     (e.g. a code printed directly on a bag), report only the barcode + quiet zone ("barcode_only").
     Labels without any barcode (e.g. a handwritten/printed address label) are found from blocks of printed
     text: the paper around the text is grown and kept if it is a compact rectangle that differs in colour
     from its surroundings and, with 3D data, lies on top of a parcel with parcel surface all around it.
  4. Measure in millimetres with the 3D point cloud: a homography from image pixels to the label's
     best-fit 3D plane gives width, length and area even where the label edge has no valid points.

Use with ZDF captures from capture_sequence.py (2D+3D frames, or 2D-only frames without 3D features):
    python label_features.py ..\data\zivid\raw\Test-Captures-SpeedTest-Standstill --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --debug-dir ..\data\zivid\results\label-debug
Requires a separately installed Zivid barcode license; see docs/barcode_api.md.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import warnings

import cv2
import numpy as np

from barcode_scanner import BarcodeObservation, BarcodeScanner, require_frame_2d


# --------------------------------------------------------------------------------------------- geometry
def _ordered_quad(points):
    """Return 4 corners ordered so that p0->p1 is a long side and p1->p2 a short side."""
    quad = np.asarray(points, dtype=np.float32).reshape(4, 2)
    if np.linalg.norm(quad[1] - quad[0]) < np.linalg.norm(quad[2] - quad[1]):
        quad = np.roll(quad, -1, axis=0)
    # Make the long side point rightwards so angles are stable in [-90, 90).
    if quad[1, 0] < quad[0, 0]:
        quad = np.roll(quad, 2, axis=0)
    return quad


def _quad_from_rect(rect):
    return _ordered_quad(cv2.boxPoints(rect))


def _scale_rect(rect, scale, pad=0.0):
    (cx, cy), (w, h), angle = rect
    return (cx, cy), (w * scale + 2 * pad, h * scale + 2 * pad), angle


def _quad_angle_deg(quad):
    dx, dy = quad[1] - quad[0]
    angle = float(np.degrees(np.arctan2(dy, dx)))
    return (angle + 90.0) % 180.0 - 90.0


def _quad_sides(quad):
    return float(np.linalg.norm(quad[1] - quad[0])), float(np.linalg.norm(quad[2] - quad[1]))


def _fill_quad(shape, quad):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 1)
    return mask.astype(bool)


def _point_in_quad(point, quad, margin=0.0):
    return cv2.pointPolygonTest(quad.reshape(-1, 1, 2).astype(np.float32), tuple(map(float, point)), True) >= -margin


def _box_quad(box):
    x, y, width, height = box
    return np.array([[x, y], [x + width, y], [x + width, y + height], [x, y + height]], np.float32)


def _pad_quad(quad, fraction):
    """``quad`` enlarged about its centre by ``fraction`` of its size."""
    quad = np.asarray(quad, np.float32)
    center = quad.mean(axis=0)
    return center + (quad - center) * (1.0 + fraction)


def _line_in_box(direction, offset, box):
    """Parameter range ``[t0, t1]`` of the line ``offset + t * direction`` inside the axis-aligned ``box``."""
    x, y, width, height = box
    t_low, t_high = -np.inf, np.inf
    for axis, (start, size) in enumerate(((x, width), (y, height))):
        if abs(direction[axis]) < 1e-9:
            if not start <= offset[axis] <= start + size:
                return np.inf, -np.inf
            continue
        ends = sorted(((start - offset[axis]) / direction[axis], (start + size - offset[axis]) / direction[axis]))
        t_low, t_high = max(t_low, ends[0]), min(t_high, ends[1])
    return t_low, t_high


def _refine_linear(gray, box, config, direction=None):
    """Rotated outline of a linear code inside an SDK box: (quad with p0->p1 across the bars, metrics) or None.

    Bar edges have strong gradients that all point across the bars. The SDK read ``direction`` of a decoded
    code gives the bar angle; without it, the dominant gradient direction does. The rows (along the bars)
    where many such edges line up form the bar band, which excludes the human-readable text under the code.
    Only pixels inside the (slightly enlarged) SDK box are used.
    """
    x, y, width, height = box
    margin = int(round(config.refine_margin * max(width, height)))
    x0, y0 = max(x - margin, 0), max(y - margin, 0)
    x1, y1 = min(x + width + margin, gray.shape[1]), min(y + height + margin, gray.shape[0])
    crop = gray[y0:y1, x0:x1].astype(np.float32)
    if min(crop.shape) < 8:
        return None, {}
    gx = cv2.Scharr(crop, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(crop, cv2.CV_32F, 0, 1)
    magnitude = np.hypot(gx, gy)
    strong = magnitude > 0.25 * float(np.percentile(magnitude, 99))
    jxx, jyy, jxy = float((gx[strong] ** 2).sum()), float((gy[strong] ** 2).sum()), float((gx[strong] * gy[strong]).sum())
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    if direction is None:
        across = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
        u = np.array([np.cos(across), np.sin(across)])
    else:
        u = np.asarray(direction, np.float64) / np.linalg.norm(direction)
    if u[0] < 0 or (u[0] == 0 and u[1] < 0):
        u = -u
    v = np.array([-u[1], u[0]])
    aligned = strong & (np.abs(gx * u[0] + gy * u[1]) > config.refine_alignment * magnitude)
    ys, xs = np.nonzero(aligned)
    metrics = {"coherence": round(float(coherence), 3), "edge_pixels": int(len(xs)),
               "bar_angle": "sdk" if direction is not None else "gradients"}
    # The coherence gate only guards the gradient-estimated angle; an SDK direction needs no such check.
    if (direction is None and coherence < config.refine_min_coherence) or len(xs) < 50:
        return None, metrics
    points = np.column_stack([xs + x0, ys + y0]).astype(np.float64)
    pu, pv = points @ u, points @ v

    # Bar band: the longest run of rows (along the bars) that contain many aligned edges.
    low_v = float(pv.min())
    rows = np.bincount(np.floor(pv - low_v).astype(int))
    rows = np.convolve(rows, np.ones(3) / 3, mode="same")
    good = rows >= config.refine_band_fraction * rows.max()
    best, start = (0, 0, 0), None
    for index, flag in enumerate(list(good) + [False]):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            best = max(best, (index - start, start, index))
            start = None
    band_rows, top, bottom = best
    in_band = (pv >= low_v + top) & (pv < low_v + bottom)
    metrics["band_px"] = int(band_rows)
    if band_rows < config.refine_min_band_px or in_band.sum() < 30:
        return None, metrics

    # Code length: bar edges run through the whole band. Group those edge columns and split at gaps much
    # wider than the bar spacing (quiet zone). The largest group is the code; another group belongs to it
    # too (a crease or glare gap inside the code) when it overlaps the SDK box along the band's centre line
    # and is itself a bar pattern of several edges, not a single label edge or print in the search margin.
    band_u = pu[in_band]
    low_u = float(band_u.min())
    columns = np.bincount(np.floor(band_u - low_u).astype(int))
    occupied = np.flatnonzero(columns >= 0.3 * band_rows)
    if len(occupied) < 4:
        return None, metrics
    gaps = np.diff(occupied)
    spacing = float(np.median(gaps[gaps > 1])) if np.any(gaps > 1) else 1.0
    splits = np.flatnonzero(gaps > max(4.0 * spacing, 8.0))
    groups = np.split(occupied, splits + 1)
    largest = max(range(len(groups)), key=lambda index: len(groups[index]))
    v_low, v_high = low_v + top, low_v + bottom
    t_low, t_high = _line_in_box(u, 0.5 * (v_low + v_high) * v, box)
    code = [group for index, group in enumerate(groups) if index == largest or (
        1 + np.count_nonzero(np.diff(group) > 1) >= 4
        and low_u + group[-1] + 1 > t_low + 2 and low_u + group[0] < t_high - 2)]
    metrics["groups"] = len(code)
    code = np.concatenate(code)
    u_low, u_high = low_u + code.min(), low_u + code.max() + 1
    metrics["length_px"] = round(float(u_high - u_low), 1)
    if u_high - u_low < config.refine_min_band_px or len(code) < 4:
        return None, metrics
    quad = np.array([u_low * u + v_low * v, u_high * u + v_low * v, u_high * u + v_high * v, u_low * u + v_high * v],
                    np.float32)
    return quad, metrics


def _refine_matrix(gray, box, config):
    """Rotated outline of a matrix code inside an SDK box (largest dark-module blob), or None."""
    x, y, width, height = box
    margin = int(round(config.refine_margin * max(width, height)))
    x0, y0 = max(x - margin, 0), max(y - margin, 0)
    x1, y1 = min(x + width + margin, gray.shape[1]), min(y + height + margin, gray.shape[0])
    crop = gray[y0:y1, x0:x1]
    if min(crop.shape) < 8:
        return None
    _, dark = cv2.threshold(crop, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = max(3, int(round(0.08 * min(width, height))) | 1)
    blob = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    contours = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    rect = cv2.minAreaRect(max(contours, key=cv2.contourArea).astype(np.float32) + np.float32([x0, y0]))
    side_ratio = min(rect[1]) / max(max(rect[1]), 1.0)
    area_ratio = rect[1][0] * rect[1][1] / max(width * height, 1)
    inside = x <= rect[0][0] <= x + width and y <= rect[0][1] <= y + height
    if not inside or side_ratio < 0.6 or not 0.3 <= area_ratio <= 1.3:
        return None
    return _quad_from_rect(rect)


# ------------------------------------------------------------------------------------- 2D <-> 3D mapping
@dataclass(frozen=True)
class PixelMapping:
    """Maps point-cloud grid indices to 2D image pixels: image = cloud * stride + offset.

    Needed because Standstill-Defaults.yml captures 3D with ``Pixel: by2x2`` and 2D with ``Pixel: all``.
    For a live camera use ``PixelMapping.from_zivid(zivid.experimental.calibration.pixel_mapping(camera, settings))``.
    """

    row_stride: float = 1.0
    col_stride: float = 1.0
    row_offset: float = 0.0
    col_offset: float = 0.0

    @classmethod
    def from_shapes(cls, image_shape, cloud_shape):
        row_stride = image_shape[0] / cloud_shape[0]
        col_stride = image_shape[1] / cloud_shape[1]
        return cls(row_stride, col_stride, (row_stride - 1) / 2, (col_stride - 1) / 2)

    @classmethod
    def from_zivid(cls, mapping):
        return cls(mapping.row_stride, mapping.col_stride, mapping.row_offset, mapping.col_offset)

    def cloud_pixels_in_image(self, cloud_shape):
        """Image (x, y) coordinates of every point-cloud grid cell, shape (H3, W3, 2)."""
        rows = np.arange(cloud_shape[0]) * self.row_stride + self.row_offset
        cols = np.arange(cloud_shape[1]) * self.col_stride + self.col_offset
        grid_x, grid_y = np.meshgrid(cols, rows)
        return np.dstack([grid_x, grid_y]).astype(np.float32)

    def mask_to_cloud(self, mask, cloud_shape):
        if (mask.shape[:2] == tuple(cloud_shape[:2]) and self.row_stride == self.col_stride == 1
                and self.row_offset == self.col_offset == 0):
            return mask.copy()
        rows = np.clip(np.round(np.arange(cloud_shape[0]) * self.row_stride + self.row_offset).astype(int), 0, mask.shape[0] - 1)
        cols = np.clip(np.round(np.arange(cloud_shape[1]) * self.col_stride + self.col_offset).astype(int), 0, mask.shape[1] - 1)
        return mask[np.ix_(rows, cols)]


# ------------------------------------------------------------------------------------- conveyor plane
@dataclass
class ConveyorPlane:
    """Conveyor plane as rotation + centroid, same convention as the CalibratedFrame draft:
    ``plane_coords = (points - centroid) @ rotation.T``; the Z coordinate is the height above the belt
    (oriented so that points towards the camera are positive)."""

    rotation: np.ndarray
    centroid: np.ndarray

    @classmethod
    def from_normal(cls, normal, centroid):
        """Plane frame: Z = normal towards the camera (at the origin), X = camera X projected onto the belt."""
        centroid = np.asarray(centroid, dtype=np.float64)
        z_axis = np.asarray(normal, dtype=np.float64)
        z_axis = z_axis / np.linalg.norm(z_axis)
        if z_axis @ -centroid < 0:
            z_axis = -z_axis
        reference = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_axis = reference - (reference @ z_axis) * z_axis
        x_axis /= np.linalg.norm(x_axis)
        return cls(np.vstack([x_axis, np.cross(z_axis, x_axis), z_axis]), centroid)

    @classmethod
    def from_calibrated_frame(cls, calibrated_frame_class):
        """Reuse the static calibration from the teammate's ``CalibratedFrame.calibrateDepth``
        (its rotation maps the belt normal to +Z, so the normal is the last row)."""
        rotation = np.asarray(calibrated_frame_class.rotationMatrix, dtype=np.float64)
        return cls.from_normal(rotation[2], calibrated_frame_class.centroid)

    @classmethod
    def fit_empty_belt(cls, xyz, finite=None, inlier_mm=4.0, max_iterations=30, max_points=60000,
                       min_inlier_fraction=0.5):
        """Least-squares belt plane of an empty-belt capture, trimmed of everything off the belt (guards, rails).

        Fits a plane through all valid points (an even grid subsample), then repeatedly refits through only the
        points close to the previous plane until the inliers stop changing. "Close" starts at the median distance
        (raised guards pull the first fit off the belt, but the belt is still the closer half) and tightens to
        ``inlier_mm``. Deterministic; the belt must be most of the view.
        """
        points = np.asarray(xyz).reshape(-1, 3)
        valid = np.flatnonzero(np.all(np.isfinite(points), axis=1) if finite is None else np.asarray(finite).ravel())
        if len(valid) < 3:
            raise ValueError("Not enough valid 3D points to fit the conveyor plane.")
        valid = valid[::max(1, int(np.ceil(len(valid) / max_points)))]
        points = np.asarray(points[valid], dtype=np.float64)
        inliers = np.ones(len(points), bool)
        for _ in range(max_iterations):
            centroid = points[inliers].mean(axis=0)
            normal = np.linalg.svd(points[inliers] - centroid, full_matrices=False)[2][-1]
            distance = np.abs((points - centroid) @ normal)
            threshold = max(inlier_mm, float(np.median(distance)))
            updated = distance < threshold
            if updated.sum() < 3:
                break
            if threshold == inlier_mm and np.array_equal(updated, inliers):
                break
            inliers = updated
        centroid = points[inliers].mean(axis=0)
        normal = np.linalg.svd(points[inliers] - centroid, full_matrices=False)[2][-1]
        fraction = float(np.mean(np.abs((points - centroid) @ normal) < inlier_mm))
        if fraction < min_inlier_fraction:
            raise ValueError(f"Only {fraction:.0%} of the points lie on one plane; is this an empty-belt capture?")
        return cls.from_normal(normal, centroid)

    @property
    def normal(self):
        return self.rotation[2]

    def to_plane_coords(self, points):
        return (np.asarray(points, dtype=np.float64) - self.centroid) @ self.rotation.T

    def heights(self, points):
        return self.to_plane_coords(points)[..., 2]


# ------------------------------------------------------------------------------------------ results
@dataclass
class Barcode:
    corners_px: np.ndarray  # (4, 2) in 2D image pixels; p0->p1 runs along the code (across the bars) for 1D codes
    kind: str  # "1d" or "2d"
    text: str | None = None
    format: str | None = None
    length_mm: float | None = None
    height_mm: float | None = None
    center_xyz_mm: list | None = None
    candidate_id: int | None = field(default=None, repr=False)  # index into LabelDetector.candidates
    # "refined": rotated outline measured inside the SDK box; "sdk_box": only the SDK's axis-aligned box is known;
    # "yolo": the rotated box of the YOLO model.
    geometry: str = "refined"
    sdk_box_px: tuple | None = None  # (x, y, width, height) reported by the Zivid barcode API
    # SDK read direction in image pixels, [0, 360) clockwise as displayed (0 = upright, 180 = upside down).
    read_angle_deg: float | None = None
    source: str = "zivid"  # "zivid", "yolo" (YOLO box, not decoded) or "zivid+yolo" (SDK code inside a YOLO box)
    yolo_confidence: float | None = None
    # --barcode-detector yolo-guided only: "decoded", "sdk_candidate_not_decoded" or "missed_by_sdk".
    guided_status: str | None = None

    @property
    def decoded(self):
        return self.text is not None

    @property
    def center_px(self):
        return self.corners_px.mean(axis=0)

    def to_dict(self):
        refined = self.geometry in ("refined", "yolo")
        record = {
            "text": self.text,
            "format": self.format,
            "kind": self.kind,
            "decoded": self.decoded,
            "source": self.source,
            "geometry": self.geometry,
            "sdk_box_px": None if self.sdk_box_px is None else [int(v) for v in self.sdk_box_px],
            "corners_px": np.round(self.corners_px, 1).tolist(),
            "center_px": np.round(self.center_px, 1).tolist(),
            "angle_deg": round(_quad_angle_deg(self.corners_px), 1) if refined else None,
            "read_angle_deg": _round(self.read_angle_deg),
            "length_mm": _round(self.length_mm),
            "height_mm": _round(self.height_mm),
            "center_xyz_mm": None if self.center_xyz_mm is None else [round(v, 1) for v in self.center_xyz_mm],
        }
        if self.yolo_confidence is not None:
            record["yolo_confidence"] = round(self.yolo_confidence, 3)
        if self.guided_status is not None:
            record["guided_status"] = self.guided_status
        return record


@dataclass
class Label:
    corners_px: np.ndarray  # (4, 2) in 2D image pixels, long side first
    # "paper_region" (label edge found), "barcode_only" (code + quiet zone) or "yolo" (YOLO label box)
    boundary: str
    mask: np.ndarray = field(repr=False)  # bool mask in 2D image resolution
    barcodes: list = field(default_factory=list)
    paper_lab: list | None = None  # median CIE-LAB colour of the label paper (OpenCV 8-bit scale)
    ink_ratio: float | None = None  # fraction of printed pixels on the label
    dhash: int | None = None  # 64-bit perceptual hash of the rectified label (long side horizontal)
    dhash_180: int | None = field(default=None, repr=False)  # same label rotated by 180 deg
    length_mm: float | None = None
    width_mm: float | None = None
    area_mm2: float | None = None
    center_xyz_mm: list | None = None
    normal_xyz: list | None = None
    height_above_conveyor_mm: float | None = None
    tilt_deg: float | None = None  # label normal vs. conveyor normal
    orientation_deg: float | None = None  # long axis in conveyor XY (or image if no plane)
    yolo_confidence: float | None = None

    @property
    def center_px(self):
        return self.corners_px.mean(axis=0)

    @property
    def area_px(self):
        return int(self.mask.sum())

    @property
    def texts(self):
        return sorted({barcode.text for barcode in self.barcodes if barcode.decoded})

    def to_dict(self):
        record = {
            "boundary": self.boundary,
            "texts": self.texts,
            "barcodes": [barcode.to_dict() for barcode in self.barcodes],
            "corners_px": np.round(self.corners_px, 1).tolist(),
            "center_px": np.round(self.center_px, 1).tolist(),
            "angle_px_deg": round(_quad_angle_deg(self.corners_px), 1),
            "area_px": self.area_px,
            "length_mm": _round(self.length_mm),
            "width_mm": _round(self.width_mm),
            "area_mm2": _round(self.area_mm2, 0),
            "center_xyz_mm": None if self.center_xyz_mm is None else [round(v, 1) for v in self.center_xyz_mm],
            "normal_xyz": None if self.normal_xyz is None else [round(v, 4) for v in self.normal_xyz],
            "height_above_conveyor_mm": _round(self.height_above_conveyor_mm),
            "tilt_deg": _round(self.tilt_deg),
            "orientation_deg": _round(self.orientation_deg),
            "paper_lab": None if self.paper_lab is None else [round(v, 1) for v in self.paper_lab],
            "ink_ratio": _round(self.ink_ratio, 3),
            "dhash": None if self.dhash is None else f"{self.dhash:016x}",
            "dhash_180": None if self.dhash_180 is None else f"{self.dhash_180:016x}",
        }
        if self.yolo_confidence is not None:
            record["yolo_confidence"] = round(self.yolo_confidence, 3)
        return record


def _round(value, digits=1):
    return None if value is None else round(float(value), digits)


# ----------------------------------------------------------------------------------------- detector
@dataclass
class DetectorConfig:
    """Thresholds for barcode geometry refinement, label boundary finding, and text-only label detection.

    Barcodes are detected and decoded only by the Zivid SDK (barcode_scanner.py); the ``refine_*`` settings
    only measure the rotated outline of a code inside an SDK box. Most pixel-sized settings assume the
    native-resolution Zivid 2D image; changing image resolution or camera distance can require retuning them.
    """

    refine_margin: float = 0.1  # SDK box enlargement (fraction of its long side) searched for bar edges.
    refine_alignment: float = 0.9  # |gradient . bar normal| / |gradient| for a pixel to count as a bar edge.
    refine_min_coherence: float = 0.4  # Minimum edge-orientation coherence (0..1) in the box to trust the bar angle.
    refine_band_fraction: float = 0.5  # A row belongs to the bar band if it has this share of the busiest row's edges.
    refine_min_band_px: int = 6  # Minimum bar-band height and code length in pixels for a refined outline.
    deink_kernel: int = 15  # Odd-pixel morphology kernel used to suppress print before estimating paper color; larger removes broader print but blurs edges.
    label_search_factor: float = 3.0  # Max label-edge search distance as a multiple of barcode size; larger can find bigger labels but reach unrelated edges.
    min_label_search_px: int = 150  # Minimum outward search distance in pixels, even for small barcode boxes.
    edge_step_px: int = 3  # Pixel step used when sampling outward label edges; smaller is more precise but slower.
    min_edge_contrast: float = 8.0  # Minimum weighted LAB color difference (8-bit units) for an edge sample to count as a label boundary.
    chroma_weight: float = 2.5  # Weight on LAB chroma difference relative to lightness; increase when label/package color matters more than brightness.
    min_edge_support: float = 0.75  # Required fraction of samples along an edge that show sufficient contrast; higher favors continuous, straight borders.
    quiet_zone_scale: float = 1.15  # Expansion factor for a barcode crop to include its quiet zone; larger includes more surroundings.
    grow_color_tolerance: float = 14.0  # Maximum weighted LAB distance from the seed paper color when growing a label around a barcode.
    text_grow_tolerances: tuple = (14.0, 28.0, 42.0)  # Color-distance limits tried for text-only labels; higher values can recover discolored paper but may leak into parcels.
    max_grown_label_px: int = 600  # Maximum allowed grown-label side in pixels; caps regions likely to have expanded from the label onto a parcel.
    min_grown_fill: float = 0.7  # Minimum grown-region area / bounding-rectangle area (0..1); higher favors compact label shapes.
    find_text_labels: bool = True  # Detect light labels with printed text even when no barcode was found.
    text_block_px: int = 21  # Closing-kernel size in pixels used to join nearby ink into text blocks; larger joins more separated print.
    min_text_block_px: int = 1500  # Minimum joined ink-block area in pixels required to seed a text-only label candidate.
    min_text_label_side_px: int = 60  # Minimum short side in pixels for text-only labels; raise to ignore small printed marks.
    text_label_ink: tuple = (0.015, 0.5)  # Allowed strong-ink fraction inside a text-only label; a low minimum retains faint print on colored stickers.
    min_paper_lightness: float = 110.0  # Minimum median LAB L (0..255) for candidate paper; higher excludes darker parcel graphics/materials.
    min_label_contrast: float = 18.0  # Minimum weighted LAB difference between candidate paper and its surroundings.
    min_surface_height_mm: float = 6.0  # Minimum height above the fitted conveyor plane for 3D points considered parcel surface.
    min_surface_around: float = 0.6  # Minimum fraction of the ring around a text-only label that must be parcel surface (0..1).


BARCODE_DETECTORS = ("api", "yolo", "yolo-guided")
LABEL_DETECTORS = ("heuristic", "yolo")


class LabelDetector:
    """Labels and barcodes of one frame. Barcodes come from the Zivid barcode API via ``scanner``.

    ``barcode_detector``: "api" (Zivid SDK, default), "yolo" (YOLO boxes only, nothing decoded) or
    "yolo-guided" (only SDK linear candidates inside padded YOLO barcode boxes are decoded, and only matrix
    codes inside them are kept). ``label_detector``: "heuristic" (label edges/paper growth/text blocks,
    default) or "yolo" (YOLO label boxes). The YOLO boxes are passed to ``detect_frame``/``detect``.

    The scanner keeps one SDK detector alive between frames; call ``release()`` (or use ``with``) before the
    ``zivid.Application`` is released.
    """

    def __init__(self, config: DetectorConfig | None = None, scanner: BarcodeScanner | None = None,
                 barcode_detector="api", label_detector="heuristic", guided_padding=0.15):
        if barcode_detector not in BARCODE_DETECTORS:
            raise ValueError(f"barcode_detector must be one of {BARCODE_DETECTORS}, got {barcode_detector!r}")
        if label_detector not in LABEL_DETECTORS:
            raise ValueError(f"label_detector must be one of {LABEL_DETECTORS}, got {label_detector!r}")
        self.config = config or DetectorConfig()
        self.scanner = scanner or BarcodeScanner()
        self.barcode_detector = barcode_detector
        self.label_detector = label_detector
        self.guided_padding = guided_padding  # YOLO barcode box enlargement (fraction) for yolo-guided
        self.candidates = []  # explanation of every barcode result of the last detect() call
        self.summary = {}  # barcode counts of the last detect() call (YOLO modes)
        self.diagnostics = None

    def release(self):
        self.scanner.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()

    # ---- public API
    def detect_frame(self, frame, plane: ConveyorPlane | None = None, mapping: PixelMapping | None = None,
                     xyz=None, bgr=None, heights=None, finite=None, timings=None, yolo_barcodes=(), yolo_labels=()):
        """Detect labels in a ``zivid.Frame`` (2D+3D) or ``zivid.Frame2D`` (no metric features).

        ``xyz``/``bgr`` may be passed when the caller already copied the point cloud / 2D image of this frame.
        ``heights``/``finite`` may reuse this frame's conveyor heights and finite-XYZ mask.
        ``yolo_barcodes``/``yolo_labels`` are this frame's ``yolo_detector.YoloDetection`` boxes for the YOLO modes.
        Frames without a 2D image are rejected; the point-cloud colors are not a substitute for barcode scanning.
        """
        import zivid

        frame_2d = require_frame_2d(frame)
        if bgr is None:
            bgr = frame_2d_bgr(frame_2d)
        if xyz is None and not isinstance(frame, zivid.Frame2D):
            xyz = frame.point_cloud().copy_data("xyz")
        observations = []
        if self.barcode_detector != "yolo":
            regions = None
            if self.barcode_detector == "yolo-guided":
                regions = [_pad_quad(code.corners_px, self.guided_padding) for code in yolo_barcodes]
            with timings.measure("barcode_scan") if timings is not None else nullcontext():
                observations = (self.scanner.scan(frame_2d) if regions is None
                                else self.scanner.scan(frame_2d, regions=regions))
        return self.detect(bgr, observations, xyz=xyz, plane=plane, mapping=mapping, heights=heights, finite=finite,
                           timings=timings, yolo_barcodes=yolo_barcodes, yolo_labels=yolo_labels)

    def detect(self, bgr, observations, xyz=None, plane: ConveyorPlane | None = None,
               mapping: PixelMapping | None = None, heights=None, finite=None, timings=None, yolo_barcodes=(),
               yolo_labels=()):
        """Build labels around the SDK barcode ``observations`` of the BGR image they were detected in.

        ``observations`` are ``barcode_scanner.BarcodeObservation`` results for this image (from
        ``BarcodeScanner.scan``; tests may supply them directly). No barcode is detected or decoded here.
        ``xyz`` (H3, W3, 3) in mm enables metric features and needs the conveyor ``plane`` (from the empty belt).
        """
        if xyz is not None and plane is None:
            raise ValueError("The xyz point cloud needs the conveyor plane (ConveyorPlane.fit_empty_belt).")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("Expected a BGR image with shape (H, W, 3).")
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self.candidates = []
        self.summary = {}
        barcodes, unconfirmed = self._barcodes(gray, observations)
        if self.barcode_detector != "api":
            barcodes, unconfirmed = self._yolo_barcodes(barcodes, unconfirmed, yolo_barcodes)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.config.deink_kernel,) * 2)
        paper_lab = cv2.cvtColor(cv2.medianBlur(cv2.morphologyEx(bgr, cv2.MORPH_CLOSE, kernel), 7), cv2.COLOR_BGR2LAB)
        ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel) > 35
        paper_lab = paper_lab.astype(np.float32)
        diagnostics = getattr(self, "diagnostics", None)
        if diagnostics is not None and diagnostics.wants("labels"):
            diagnostics.record("labels", "print_suppression",
                               image=cv2.cvtColor(np.clip(paper_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR),
                               explanation="Print-suppressed colour estimate used for label-paper comparisons.")
            diagnostics.record("labels", "ink_mask", image=ink,
                               explanation="Black-hat print mask used to exclude ink from paper estimates.")
        if self.label_detector == "yolo":
            labels = self._yolo_labels(gray, paper_lab, ink, barcodes, unconfirmed, yolo_labels)
        else:
            labels = self._build_labels(gray, paper_lab, ink, barcodes, unconfirmed)
        if self.config.find_text_labels and self.label_detector == "heuristic":
            surface = None
            if xyz is not None:
                if heights is None:
                    heights = plane.heights(xyz)
                with np.errstate(invalid="ignore"):
                    on_parcel = (heights > self.config.min_surface_height_mm).astype(np.uint8)
                surface = cv2.resize(on_parcel, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            with timings.measure("text_labels") if timings is not None else nullcontext():
                labels += self._find_text_labels(gray, paper_lab, ink, labels, surface)
        self._link_candidates(labels)

        if xyz is not None:
            mapping = mapping or PixelMapping.from_shapes(bgr.shape, xyz.shape)
            if finite is None:
                finite = np.all(np.isfinite(xyz), axis=2)
            with timings.measure("label_geometry") if timings is not None else nullcontext():
                for label in labels:
                    self._measure(label, xyz, mapping, plane, finite)
        elif plane is not None:
            raise ValueError("A conveyor plane needs the xyz point cloud.")
        for label in labels:
            if label.orientation_deg is None:
                label.orientation_deg = _quad_angle_deg(label.corners_px)
        return labels

    # ---- steps 1-2: SDK results and their rotated outlines
    def _barcodes(self, gray, observations):
        """Decoded codes (may create labels) and unconfirmed linear candidates (may only join labels)."""
        decoded, unconfirmed = [], []
        height, width = gray.shape
        for observation in observations:
            if not isinstance(observation, BarcodeObservation):
                raise TypeError(f"Expected BarcodeObservation results from the Zivid scanner, got "
                                f"{type(observation).__name__}.")
            x, y, box_w, box_h = (int(v) for v in observation.box_px)
            x0, y0 = max(x, 0), max(y, 0)
            x1, y1 = min(x + box_w, width), min(y + box_h, height)
            if box_w <= 0 or box_h <= 0 or x1 - x0 < 2 or y1 - y0 < 2:
                raise ValueError(f"Invalid Zivid barcode box {observation.box_px} for a {width}x{height} image.")
            box = (x0, y0, x1 - x0, y1 - y0)
            metrics = {}
            if observation.kind == "1d":
                quad, metrics = _refine_linear(gray, box, self.config, observation.direction)
            else:
                quad = _refine_matrix(gray, box, self.config)
            geometry = "refined" if quad is not None else "sdk_box"
            if quad is None:
                quad = _box_quad(box)
            barcode = Barcode(quad, observation.kind, observation.text, observation.format, geometry=geometry,
                              sdk_box_px=tuple(observation.box_px), read_angle_deg=observation.read_angle_deg)
            status = (f"barcode (decoded {barcode.format}: {barcode.text})" if barcode.decoded
                      else "unconfirmed 1d candidate (not decoded)")
            record = self._record(barcode, metrics, status)
            barcode.candidate_id = record["id"]
            (decoded if barcode.decoded else unconfirmed).append(barcode)
        return decoded, unconfirmed

    def _record(self, barcode, metrics, status):
        record = {
            "id": len(self.candidates),
            "source": barcode.source,
            "kind": barcode.kind,
            "sdk_box_px": None if barcode.sdk_box_px is None else [int(v) for v in barcode.sdk_box_px],
            "geometry": barcode.geometry,
            "center_px": [round(float(v), 1) for v in barcode.center_px],
            "corners_px": np.round(barcode.corners_px, 1).tolist(),
            "metrics": metrics,
            "passed": [f"Zivid decoded {barcode.format}" if barcode.decoded
                       else "YOLO barcode box" if barcode.source == "yolo" else "Zivid linear barcode candidate"],
            "rejected_by": [],
            "status": status,
        }
        if barcode.decoded:
            record["text"] = barcode.text
        self.candidates.append(record)
        return record

    def _yolo_barcodes(self, barcodes, unconfirmed, detections):
        """Combine the SDK results with the YOLO barcode boxes (``yolo``/``yolo-guided`` modes).

        A YOLO box that contains a decoded SDK code adds its confidence to that code. Otherwise the YOLO box
        becomes an undecoded barcode (``geometry: yolo``) that may create a label, replacing an undecoded SDK
        candidate inside it. Guided status: decoded / sdk_candidate_not_decoded / missed_by_sdk.
        """
        guided = self.barcode_detector == "yolo-guided"
        counts = dict.fromkeys(("decoded", "sdk_candidate_not_decoded", "missed_by_sdk"), 0)
        found = []
        for detection in detections:
            region = _pad_quad(detection.corners_px, self.guided_padding)
            match = next((b for b in barcodes if b.yolo_confidence is None and _point_in_quad(b.center_px, region)),
                         None)
            if match is not None:
                match.source, match.yolo_confidence, match.guided_status = "zivid+yolo", detection.confidence, "decoded"
                counts["decoded"] += 1
                continue
            candidate = next((b for b in unconfirmed if _point_in_quad(b.center_px, region)), None)
            status = "missed_by_sdk"
            if candidate is not None:
                unconfirmed = [code for code in unconfirmed if code is not candidate]
                self.candidates[candidate.candidate_id]["status"] = "undecoded candidate, replaced by its YOLO box"
                status = "sdk_candidate_not_decoded"
            quad = _ordered_quad(detection.corners_px)
            long_side, short_side = _quad_sides(quad)
            code = Barcode(quad, "2d" if short_side >= 0.75 * long_side else "1d", geometry="yolo", source="yolo",
                           yolo_confidence=detection.confidence, guided_status=status if guided else None)
            code.candidate_id = self._record(code, {"confidence": round(detection.confidence, 3)},
                                             f"YOLO barcode box ({status})" if guided else "YOLO barcode box")["id"]
            if guided:
                counts[status] += 1
            found.append(code)
        self.summary = {"barcode_detector": self.barcode_detector, "yolo_barcodes": len(detections)}
        if guided:
            self.summary.update(counts, sdk_only=getattr(self.scanner, "skipped_outside_regions", 0))
        return barcodes + found, unconfirmed

    def _yolo_labels(self, gray, paper_lab, ink, barcodes, unconfirmed, detections):
        """Labels from the YOLO label boxes; each code joins the box containing its centre.

        Decoded or YOLO codes outside every box keep a barcode + quiet-zone label (as in the heuristic mode);
        undecoded SDK candidates outside every box are dropped. No text-only labels are added.
        """
        labels = []
        for detection in detections:
            quad = _ordered_quad(detection.corners_px)
            labels.append(Label(quad, "yolo", _fill_quad(gray.shape, quad), yolo_confidence=detection.confidence))
        confirmed = {id(barcode) for barcode in barcodes}
        for barcode in barcodes + unconfirmed:
            owner = next((label for label in labels if _point_in_quad(barcode.center_px, label.corners_px)), None)
            if owner is not None:
                owner.barcodes.append(barcode)
            elif id(barcode) in confirmed:
                labels.append(self._barcode_only_label(gray.shape, barcode))
        for label in labels:
            self._describe(gray, paper_lab, ink, label)
        return labels

    def _barcode_only_label(self, shape, barcode):
        rect = cv2.minAreaRect(barcode.corners_px)
        quiet_quad = _ordered_quad(cv2.boxPoints(_scale_rect(rect, self.config.quiet_zone_scale)))
        return Label(quiet_quad, "barcode_only", _fill_quad(shape, quiet_quad), [barcode])

    def _link_candidates(self, labels):
        """Note in every candidate record which label the barcode ended up in."""
        for index, label in enumerate(labels):
            for barcode in label.barcodes:
                record = self.candidates[barcode.candidate_id]
                record["label"] = index
                record["label_boundary"] = label.boundary
        for record in self.candidates:
            if "label" not in record and not record.get("text") and record["status"].startswith("unconfirmed"):
                record["status"] = "unconfirmed 1d candidate (not decoded, not inside a found label)"

    def explain_candidates(self, include_rejected=True):
        """Human-readable summary of every Zivid barcode result of the last ``detect`` call."""
        lines = []
        for record in self.candidates:
            if record["rejected_by"] and not include_rejected:
                continue
            where = f" -> L{record['label']} [{record['label_boundary']}]" if "label" in record else ""
            metrics = ", ".join(f"{key}={value}" for key, value in record["metrics"].items())
            lines.append(f"#{record['id']} {record['source']} {record['kind']} at ({record['center_px'][0]:.0f}, "
                         f"{record['center_px'][1]:.0f}) box {record['sdk_box_px']}: {record['status']}{where}"
                         f" [geometry: {record['geometry']}]")
            if metrics:
                lines.append(f"    metrics: {metrics}")
        return "\n".join(lines)

    # ---- step 3: label regions
    def _build_labels(self, gray, paper_lab, ink, barcodes, unconfirmed):
        labels = []
        order = sorted(barcodes, key=lambda b: -np.prod(_quad_sides(b.corners_px)))
        for barcode in order:
            owner = next((label for label in labels if _point_in_quad(barcode.center_px, label.corners_px)), None)
            if owner is not None:
                owner.barcodes.append(barcode)
                continue
            labels.append(self._find_label(gray.shape, paper_lab, barcode))
        labels = self._grow_labels(gray.shape, paper_lab, labels)
        # Undecoded SDK candidates may be false detections, so they may join a found label but never create one.
        for barcode in unconfirmed:
            owner = next((label for label in labels if _point_in_quad(barcode.center_px, label.corners_px)), None)
            if owner is not None and owner.boundary == "paper_region":
                owner.barcodes.append(barcode)
        for label in labels:
            self._describe(gray, paper_lab, ink, label)
        return labels

    def _find_label(self, shape, paper_lab, barcode):
        """Find the label edges: the first straight colour/brightness step outward from each side of the code.

        Works on the print-removed LAB image in a frame aligned with the code (labels are printed with the
        code parallel to their edges), using the median along each side so that curved wrinkles and
        specular spots do not count. The resulting rectangle is accepted only if each edge is supported
        along most of its full length; otherwise the code is assumed to be printed directly on the parcel.
        """
        cfg = self.config
        quad = barcode.corners_px
        fallback = self._barcode_only_label(shape, barcode)

        u, v = quad[1] - quad[0], quad[3] - quad[0]
        length, height = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        if length < 2 or height < 2:
            self._trace_label_search(paper_lab, barcode, fallback, "fallback",
                                     "Barcode geometry is too small to search for label edges.")
            return fallback
        u, v = u / length, v / height
        reach = int(max(cfg.label_search_factor * max(length, height), cfg.min_label_search_px))
        origin = quad[0] - reach * (u + v)
        size = (int(length) + 2 * reach, int(height) + 2 * reach)
        transform = np.array([[u[0], v[0], origin[0]], [u[1], v[1], origin[1]]], np.float32)
        aligned = cv2.warpAffine(paper_lab, transform, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(float("nan"),) * 3)
        weights = np.array([1.0, cfg.chroma_weight, cfg.chroma_weight], np.float32)
        code_cols = slice(reach, reach + int(length))
        code_rows = slice(reach, reach + int(height))
        gap_u = int(max(0.05 * length, cfg.edge_step_px))  # 1D quiet zone
        strips = {
            "after_v": (aligned[reach + int(height):, code_cols], cfg.edge_step_px),
            "before_v": (aligned[:reach + 1, code_cols][::-1], cfg.edge_step_px),
            "after_u": (aligned[code_rows, reach + int(length):].transpose(1, 0, 2), gap_u),
            "before_u": (aligned[code_rows, :reach + 1][:, ::-1].transpose(1, 0, 2), gap_u),
        }
        distances = {}
        for side, (strip, gap) in strips.items():
            distance = _first_step(strip, gap, cfg.edge_step_px, cfg.min_edge_contrast, weights)
            if distance is None:
                self._trace_label_search(
                    paper_lab, barcode, fallback, "fallback",
                    f"No qualifying paper edge was found on the {side} side.",
                    edge_distances=distances, failed_side=side, contrast_threshold=cfg.min_edge_contrast)
                return fallback
            distances[side] = distance

        left, right = int(round(reach - distances["before_u"])), int(round(reach + length + distances["after_u"]))
        top, bottom = int(round(reach - distances["before_v"])), int(round(reach + height + distances["after_v"]))
        edges = (
            (aligned[:, left:right], top, 1),
            (aligned[:, left:right], bottom, -1),
            (aligned[top:bottom].transpose(1, 0, 2), left, 1),
            (aligned[top:bottom].transpose(1, 0, 2), right, -1),
        )
        supports = []
        for plane, edge, inward in edges:
            support = _edge_support(plane, edge, inward, cfg.edge_step_px, cfg.min_edge_contrast, weights)
            supports.append(support)
            if support < cfg.min_edge_support:
                self._trace_label_search(
                    paper_lab, barcode, fallback, "fallback",
                    "A measured edge did not have enough continuous colour contrast.",
                    edge_distances=distances, edge_support=supports,
                    min_edge_support=cfg.min_edge_support)
                return fallback

        corners = [origin + x * u + y * v for x, y in ((left, top), (right, top), (right, bottom), (left, bottom))]
        label_quad = _ordered_quad(corners)
        label = Label(label_quad, "paper_region", _fill_quad(shape, label_quad), [barcode])
        self._trace_label_search(paper_lab, barcode, label, "completed",
                                 "All four sides passed the edge-support check.",
                                 edge_distances=distances, edge_support=supports,
                                 min_edge_support=cfg.min_edge_support)
        return label

    def _trace_label_search(self, paper_lab, barcode, label, status, explanation, **details):
        diagnostics = getattr(self, "diagnostics", None)
        if diagnostics is None or not diagnostics.wants("labels"):
            return
        image = cv2.cvtColor(np.clip(paper_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        cv2.polylines(image, [np.round(barcode.corners_px).astype(np.int32)], True, (255, 0, 0), 2)
        cv2.polylines(image, [np.round(label.corners_px).astype(np.int32)], True,
                      (0, 200, 0) if status == "completed" else (0, 128, 255), 2)
        diagnostics.record("labels", "barcode_seeded_edge_search", image=image, status=status,
                           explanation=explanation, barcode_id=barcode.candidate_id,
                           boundary=label.boundary, **details)

    def _grow_labels(self, shape, paper_lab, labels):
        """Give codes without straight label edges a grown paper region, then merge codes on the same label."""
        for label in sorted(labels, key=lambda item: -item.barcodes[0].decoded):
            if label.boundary != "barcode_only":
                continue
            quad = self._grow_label(paper_lab, label.barcodes[0].corners_px)
            if quad is None:
                self._trace_label_search(paper_lab, label.barcodes[0], label, "fallback",
                                         "Paper growth did not produce an accepted compact label region.",
                                         method="barcode_seeded_paper_growth")
                continue
            mask = _fill_quad(shape, quad)
            if any(other.boundary == "paper_region" and (other.mask & mask).sum() > 0.3 * min(other.mask.sum(), mask.sum())
                   for other in labels):
                self._trace_label_search(paper_lab, label.barcodes[0], label, "fallback",
                                         "Grown region overlapped a previously accepted paper label.",
                                         method="barcode_seeded_paper_growth")
                continue
            label.corners_px, label.mask, label.boundary = quad, mask, "paper_region"
            self._trace_label_search(paper_lab, label.barcodes[0], label, "completed",
                                     "Paper growth passed region size, fill and overlap checks.",
                                     method="barcode_seeded_paper_growth")
        merged = []
        for label in sorted(labels, key=lambda item: item.boundary != "paper_region"):
            owner = next((other for other in merged if other.boundary == "paper_region" and all(
                _point_in_quad(b.center_px, other.corners_px) for b in label.barcodes)), None)
            if owner is None:
                merged.append(label)
            else:
                owner.barcodes += label.barcodes
        return merged

    def _grow_label(self, paper_lab, quad):
        """Rectangle around the connected region with the paper colour found under the (de-inked) code."""
        x, y, w, h = cv2.boundingRect(np.round(quad).astype(np.int32))
        seed = _fill_quad((h + 1, w + 1), quad - [x, y])
        (_, _), (cw, ch), _ = cv2.minAreaRect(quad)
        return self._grow_paper(paper_lab, seed, (x, y), min_area_px=1.5 * cw * ch)

    def _paper_growth_data(self, paper_lab, seed, offset, ink=None):
        """Prepare the colour-distance window once for all tolerances of one seed."""
        cfg = self.config
        sx, sy = offset
        cx, cy = sx + seed.shape[1] // 2, sy + seed.shape[0] // 2
        reach = cfg.max_grown_label_px
        x0, y0 = max(cx - reach, 0), max(cy - reach, 0)
        x1, y1 = min(cx + reach, paper_lab.shape[1]), min(cy + reach, paper_lab.shape[0])
        window = paper_lab[y0:y1, x0:x1]
        code = np.zeros(window.shape[:2], bool)
        top, left = sy - y0, sx - x0
        part = seed[max(-top, 0):, max(-left, 0):][: window.shape[0] - max(top, 0), : window.shape[1] - max(left, 0)]
        code[max(top, 0):max(top, 0) + part.shape[0], max(left, 0):max(left, 0) + part.shape[1]] = part
        reference = code
        if ink is not None:
            reference = code & ~ink[y0:y1, x0:x1]
        if not reference.any():
            return None
        weights = np.array([1.0, cfg.chroma_weight, cfg.chroma_weight], np.float32)
        distance = np.sqrt((((window - np.median(window[reference], axis=0)) * weights) ** 2).sum(axis=2))
        return distance, reference, x0, y0

    def _grow_paper(self, paper_lab, seed, offset, min_area_px, ink=None, tolerance=None, prepared=None):
        """Grow paper around a seed at ``offset``; optionally reuse its tolerance-independent window."""
        cfg = self.config
        prepared = self._paper_growth_data(paper_lab, seed, offset, ink) if prepared is None else prepared
        if prepared is None:
            self._trace_growth(None, "fallback", "Could not estimate a paper-colour seed.",
                               tolerance=tolerance, offset=offset)
            return None
        distance, reference, x0, y0 = prepared
        y1, x1 = y0 + distance.shape[0], x0 + distance.shape[1]
        tolerance = cfg.grow_color_tolerance if tolerance is None else tolerance
        similar = cv2.morphologyEx((distance < tolerance).astype(np.uint8), cv2.MORPH_OPEN,
                                   np.ones((9, 9), np.uint8))
        count, components = cv2.connectedComponents(similar)
        votes = np.bincount(components[reference & (similar > 0)], minlength=count)
        votes[0] = 0
        if votes.max() < 0.3 * reference.sum():
            self._trace_growth(distance, "rejected", "No connected colour region retained enough seed pixels.",
                               tolerance=tolerance, seed_votes=int(votes.max()),
                               required_votes=float(0.3 * reference.sum()), offset=offset)
            return None
        region = cv2.morphologyEx((components == votes.argmax()).astype(np.uint8), cv2.MORPH_CLOSE,
                                  np.ones((25, 25), np.uint8))
        ys, xs = np.nonzero(region)
        if xs.min() == 0 and x0 > 0 or ys.min() == 0 and y0 > 0 or xs.max() == region.shape[1] - 1 and \
                x1 < paper_lab.shape[1] or ys.max() == region.shape[0] - 1 and y1 < paper_lab.shape[0]:
            self._trace_growth(region, "rejected", "Grown paper region reached the search-window edge and may have leaked.",
                               tolerance=tolerance, offset=offset)
            return None  # leaked into the parcel surface
        contour = max(cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        rect = cv2.minAreaRect(contour.astype(np.float32))
        fill = cv2.contourArea(contour) / max(rect[1][0] * rect[1][1], 1.0)
        if fill < cfg.min_grown_fill or max(rect[1]) > cfg.max_grown_label_px or rect[1][0] * rect[1][1] < min_area_px:
            self._trace_growth(region, "rejected", "Grown region failed shape or size limits.",
                               tolerance=tolerance, fill=fill, minimum_fill=cfg.min_grown_fill,
                               max_side_px=max(rect[1]), maximum_side_px=cfg.max_grown_label_px,
                               area_px=rect[1][0] * rect[1][1], minimum_area_px=min_area_px, offset=offset)
            return None
        quad = _ordered_quad(cv2.boxPoints(rect) + [x0, y0])
        self._trace_growth(region, "completed", "Grown paper region passed shape and size limits.",
                           tolerance=tolerance, fill=fill, side_px=max(rect[1]),
                           area_px=rect[1][0] * rect[1][1], offset=offset, corners_px=quad)
        return quad

    def _trace_growth(self, image, status, explanation, **details):
        diagnostics = getattr(self, "diagnostics", None)
        if diagnostics is not None and diagnostics.wants("labels"):
            diagnostics.record("labels", "paper_growth", image=image, status=status,
                               explanation=explanation, **details)

    def _find_text_labels(self, gray, paper_lab, ink, labels, surface=None):
        """Labels without barcodes: paper grown around blocks of printed text."""
        cfg = self.config
        blocks = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((cfg.text_block_px,) * 2, np.uint8))
        count, components, stats, _ = cv2.connectedComponentsWithStats(blocks)
        diagnostics = getattr(self, "diagnostics", None)
        if diagnostics is not None and diagnostics.wants("labels"):
            diagnostics.record("labels", "text_blocks", image=blocks,
                               explanation="Ink mask after joining nearby print into text-block candidates.",
                               closing_kernel_px=cfg.text_block_px,
                               minimum_block_area_px=cfg.min_text_block_px,
                               candidate_blocks=int(np.count_nonzero(stats[1:, cv2.CC_STAT_AREA]
                                                                    >= cfg.min_text_block_px)))
        weights = np.array([1.0, cfg.chroma_weight, cfg.chroma_weight], np.float32)
        ring_outer = np.ones((41, 41), np.uint8)
        ring_inner = np.ones((15, 15), np.uint8)
        found = []
        for index in np.argsort(-stats[:, cv2.CC_STAT_AREA]):
            if index == 0 or stats[index, cv2.CC_STAT_AREA] < cfg.min_text_block_px:
                continue
            x, y, w, h = stats[index, :4]
            if any(label.mask[y + h // 2, x + w // 2] for label in labels + found):
                self._trace_text_candidate(gray, (x, y, w, h), "rejected",
                                           "Text-block centre is already inside an accepted label.",
                                           candidate=index)
                continue
            seed = components[y:y + h, x:x + w] == index
            prepared = self._paper_growth_data(paper_lab, seed, (x, y), ink)
            if prepared is None:
                self._trace_text_candidate(gray, (x, y, w, h), "rejected",
                                           "No non-ink paper-colour pixels were available for the seed.",
                                           candidate=index)
                continue
            for tolerance in cfg.text_grow_tolerances:
                quad = self._grow_paper(paper_lab, seed, (x, y), min_area_px=0, ink=ink, tolerance=tolerance,
                                        prepared=prepared)
                if quad is None:
                    self._trace_text_candidate(gray, (x, y, w, h), "rejected",
                                               "Paper growth failed at this colour tolerance.",
                                               candidate=index, tolerance=tolerance)
                    continue
                sides = _quad_sides(quad)
                if min(sides) < cfg.min_text_label_side_px:
                    self._trace_text_candidate(gray, (x, y, w, h), "rejected",
                                               "Grown region is below the minimum label short side.",
                                               candidate=index, tolerance=tolerance,
                                               short_side_px=min(sides), minimum_side_px=cfg.min_text_label_side_px,
                                               corners_px=quad)
                    continue
                mask = _fill_quad(gray.shape, quad)
                ink_ratio = float(ink[mask].mean())
                if not cfg.text_label_ink[0] <= ink_ratio <= cfg.text_label_ink[1]:
                    self._trace_text_candidate(gray, (x, y, w, h), "rejected",
                                               "Ink fraction is outside the configured label range.",
                                               candidate=index, tolerance=tolerance, ink_ratio=ink_ratio,
                                               allowed_ink_ratio=cfg.text_label_ink, corners_px=quad)
                    continue
                overlapping = [other for other in labels + found
                               if (other.mask & mask).sum() > 0.3 * min(other.mask.sum(), mask.sum())]
                if any(not all(_point_in_quad(code.center_px, quad) for code in other.barcodes)
                       or (other.boundary == "paper_region" and other.area_px > mask.sum())
                       for other in overlapping):
                    self._trace_text_candidate(gray, (x, y, w, h), "rejected",
                                               "Candidate conflicts with an already accepted label.",
                                               candidate=index, tolerance=tolerance,
                                               overlapping_labels=len(overlapping), corners_px=quad)
                    break
                mask_u8 = mask.astype(np.uint8)
                ring = (cv2.dilate(mask_u8, ring_outer) > 0) & ~(cv2.dilate(mask_u8, ring_inner) > 0)
                paper = np.median(paper_lab[mask & ~ink], axis=0)
                if paper[0] < cfg.min_paper_lightness:
                    self._trace_text_candidate(gray, (x, y, w, h), "rejected",
                                               "Median paper lightness is below the configured minimum.",
                                               candidate=index, tolerance=tolerance,
                                               paper_lightness=float(paper[0]),
                                               minimum_lightness=cfg.min_paper_lightness, corners_px=quad)
                    break
                contrast = np.median(np.sqrt((((paper_lab[ring] - paper) * weights) ** 2).sum(axis=1)))
                if contrast < max(cfg.min_label_contrast, tolerance):
                    self._trace_text_candidate(gray, (x, y, w, h), "rejected",
                                               "Paper-to-surroundings contrast is too low.",
                                               candidate=index, tolerance=tolerance, contrast=float(contrast),
                                               required_contrast=max(cfg.min_label_contrast, tolerance),
                                               corners_px=quad)
                    continue
                if surface is not None and (surface[mask].mean() < 0.9 or surface[ring].mean() < cfg.min_surface_around):
                    self._trace_text_candidate(gray, (x, y, w, h), "rejected",
                                               "3D surface support does not meet the label-on-parcel limits.",
                                               candidate=index, tolerance=tolerance,
                                               label_surface_fraction=float(surface[mask].mean()),
                                               surrounding_surface_fraction=float(surface[ring].mean()),
                                               minimum_surrounding_fraction=cfg.min_surface_around,
                                               corners_px=quad)
                    continue  # a whole parcel (belt around it) rather than a label on a parcel
                self._trace_text_candidate(gray, (x, y, w, h), "completed",
                                           "Candidate passed label appearance and surface checks.",
                                           candidate=index, tolerance=tolerance, ink_ratio=ink_ratio,
                                           paper_lightness=float(paper[0]), contrast=float(contrast),
                                           corners_px=quad)
                if overlapping:
                    # A paper region can enclose an already found code or a partial label boundary.
                    # Promote/merge those labels instead of discarding the full paper outline as a duplicate.
                    owner = overlapping[0]
                    owner.corners_px, owner.mask, owner.boundary = quad, mask, "paper_region"
                    for other in overlapping[1:]:
                        owner.barcodes += other.barcodes
                        labels[:] = [label for label in labels if label is not other]
                        found[:] = [label for label in found if label is not other]
                    self._describe(gray, paper_lab, ink, owner)
                else:
                    found.append(Label(quad, "paper_region", mask, []))
                break
        for label in found:
            self._describe(gray, paper_lab, ink, label)
        return found

    def _trace_text_candidate(self, gray, rect, status, explanation, **details):
        diagnostics = getattr(self, "diagnostics", None)
        if diagnostics is None or not diagnostics.wants("labels"):
            return
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        x, y, width, height = rect
        cv2.rectangle(image, (x, y), (x + width, y + height), (255, 0, 0), 2)
        corners = details.get("corners_px")
        if corners is not None:
            cv2.polylines(image, [np.round(corners).astype(np.int32)], True,
                          (0, 200, 0) if status == "completed" else (0, 128, 255), 2)
        diagnostics.record("labels", "text_label_candidate", image=image, status=status,
                           explanation=explanation, seed_bbox_px=[x, y, width, height], **details)

    def _describe(self, gray, paper_lab, ink, label):
        paper = label.mask & ~ink
        if paper.any():
            label.paper_lab = np.median(paper_lab[paper], axis=0).tolist()
        label.ink_ratio = float(ink[label.mask].mean()) if label.mask.any() else None
        rectified = _rectify(gray, label.corners_px)
        label.dhash = _dhash(rectified)
        label.dhash_180 = _dhash(cv2.rotate(rectified, cv2.ROTATE_180))

    # ---- step 4: metric features
    def _measure(self, label, xyz, mapping, plane, finite=None):
        cloud_mask = mapping.mask_to_cloud(label.mask, xyz.shape)
        valid = cloud_mask & (np.all(np.isfinite(xyz), axis=2) if finite is None else finite)
        points = xyz[valid].astype(np.float64)
        if len(points) < 12:
            diagnostics = getattr(self, "diagnostics", None)
            if diagnostics is not None and diagnostics.wants("labels"):
                diagnostics.record("labels", "label_3d_measurement", image=label.mask, status="fallback",
                                    explanation="Fewer than 12 valid mapped 3D points; metric features unavailable.",
                                    valid_points=len(points))
            return
        rows, cols = np.nonzero(valid)
        pixels = np.column_stack([cols * mapping.col_stride + mapping.col_offset,
                                  rows * mapping.row_stride + mapping.row_offset]).astype(np.float32)
        centroid = np.median(points, axis=0)
        _, _, vh = np.linalg.svd(points - centroid, full_matrices=False)
        axes, normal = vh[:2], vh[2]
        if normal @ (-centroid) < 0:
            normal = -normal
        plane_uv = (points - centroid) @ axes.T
        homography, inliers = cv2.findHomography(pixels, plane_uv, cv2.RANSAC, 3.0)
        if homography is None:
            diagnostics = getattr(self, "diagnostics", None)
            if diagnostics is not None and diagnostics.wants("labels"):
                diagnostics.record("labels", "label_3d_measurement", image=label.mask, status="fallback",
                                    explanation="RANSAC could not fit the image-to-label-plane homography.",
                                    mapped_points=len(points), ransac_threshold_px=3.0)
            return

        def to_label_plane(quad):
            return cv2.perspectiveTransform(quad.reshape(-1, 1, 2).astype(np.float64), homography).reshape(-1, 2)

        def to_xyz(uv):
            return centroid + uv @ axes

        corners_uv = to_label_plane(label.corners_px)
        label.length_mm, label.width_mm = _quad_sides(corners_uv)
        label.area_mm2 = float(cv2.contourArea(corners_uv.astype(np.float32)))
        center_xyz = to_xyz(corners_uv.mean(axis=0))
        label.center_xyz_mm = center_xyz.tolist()
        label.normal_xyz = normal.tolist()
        for barcode in label.barcodes:
            code_uv = to_label_plane(barcode.corners_px)
            if barcode.geometry in ("refined", "yolo"):
                barcode.length_mm, barcode.height_mm = _quad_sides(code_uv)
            barcode.center_xyz_mm = to_xyz(code_uv.mean(axis=0)).tolist()
        if plane is not None:
            label.height_above_conveyor_mm = float(plane.heights(center_xyz))
            label.tilt_deg = float(np.degrees(np.arccos(np.clip(abs(normal @ plane.normal), -1.0, 1.0))))
            long_axis = to_xyz(corners_uv[1]) - to_xyz(corners_uv[0])
            direction = long_axis @ plane.rotation.T
            label.orientation_deg = (float(np.degrees(np.arctan2(direction[1], direction[0]))) + 90.0) % 180.0 - 90.0
        diagnostics = getattr(self, "diagnostics", None)
        if diagnostics is not None and diagnostics.wants("labels"):
            diagnostics.record("labels", "label_3d_measurement", image=label.mask,
                               explanation="Mapped label points, fitted plane and RANSAC image-to-plane homography.",
                               mapped_points=len(points),
                               homography_inliers=0 if inliers is None else int(inliers.sum()),
                               label_length_mm=label.length_mm, label_width_mm=label.width_mm,
                               center_xyz_mm=label.center_xyz_mm,
                               height_above_conveyor_mm=label.height_above_conveyor_mm,
                               tilt_deg=label.tilt_deg, orientation_deg=label.orientation_deg)


# --------------------------------------------------------------------------------------- helpers
def frame_2d_bgr(frame_2d):
    """Full-resolution sRGB BGR image of a ``zivid.Frame2D`` (same pixels as the PNG from capture_sequence.py)."""
    return cv2.cvtColor(frame_2d.image_bgra_srgb().copy_data(), cv2.COLOR_BGRA2BGR)


def frame_bgr(frame):
    """Full-resolution sRGB image of a 2D+3D frame or 2D frame; frames without a 2D image are rejected."""
    return frame_2d_bgr(require_frame_2d(frame))


def _rectify(gray, quad, height=64, length=None):
    """Warp a quad to an axis-aligned image with p0->p1 along X."""
    side_a, side_b = _quad_sides(quad)
    if length is None:
        length = int(round(height * side_a / max(side_b, 1.0)))
    size = (max(int(length), 1), max(int(height), 1))
    target = np.array([[0, 0], [size[0] - 1, 0], [size[0] - 1, size[1] - 1], [0, size[1] - 1]], np.float32)
    return cv2.warpPerspective(gray, cv2.getPerspectiveTransform(quad.astype(np.float32), target), size)


def _weighted_norm(difference, weights):
    return np.sqrt(np.sum((difference * weights) ** 2, axis=-1))


def _first_step(strip, gap, step, threshold, weights):
    """Distance (px) from the start of ``strip`` (rows = outward, last axis = LAB) to the first strong
    step that is consistent along the side (per-channel median over the side)."""
    rows = strip.shape[0]
    if rows <= gap + 2 * step:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows outside the image
        difference = np.nanmedian(strip[:-2 * step] - strip[2 * step:], axis=1)
    contrast = np.nan_to_num(_weighted_norm(difference, weights))
    start = max(gap - step, 0)
    hits = np.nonzero(contrast[start:] >= threshold)[0]
    if len(hits) == 0:
        return None
    index = start + hits[0]
    while index + 1 < len(contrast) and contrast[index + 1] >= contrast[index]:
        index += 1
    return float(index + step)


def _edge_support(plane, edge, inward, step, threshold, weights, tolerance=2):
    """Fraction of positions along an edge (row ``edge`` of ``plane``) with a step of at least ``threshold``."""
    best = None
    for offset in range(-tolerance, tolerance + 1):
        inside, outside = edge + offset + inward * step, edge + offset - inward * step
        if min(inside, outside) < 0 or max(inside, outside) >= plane.shape[0]:
            continue
        contrast = _weighted_norm(plane[inside] - plane[outside], weights)
        best = contrast if best is None else np.fmax(best, contrast)
    if best is None or not np.isfinite(best).any():
        return 0.0
    return float(np.mean(best[np.isfinite(best)] >= threshold))


def _dhash(image):
    small = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << i for i, bit in enumerate(bits) if bit))


def hash_distance(a: Label, b: Label):
    """Hamming distance (0-64) between label hashes; a label seen upside down still matches."""
    return min(bin(a.dhash ^ b.dhash).count("1"), bin(a.dhash_180 ^ b.dhash).count("1"))


def label_similarity(a: Label, b: Label, size_tolerance_mm=10.0):
    """Heuristic similarity in [0, 1] for re-identification (weights are not yet calibrated).

    Decoded barcode values dominate: a shared value gives 1.0, only different values give 0.0.
    Without values, compare label size (mm), print layout (dHash) and paper colour.
    """
    if a.texts and b.texts:
        return 1.0 if set(a.texts) & set(b.texts) else 0.0
    scores, weights = [], []
    if a.length_mm is not None and b.length_mm is not None:
        size_error = abs(a.length_mm - b.length_mm) + abs(a.width_mm - b.width_mm)
        scores.append(float(np.exp(-size_error / size_tolerance_mm)))
        weights.append(0.4)
    if a.dhash is not None and b.dhash is not None:
        scores.append(max(0.0, 1.0 - hash_distance(a, b) / 32.0))
        weights.append(0.4)
    if a.paper_lab is not None and b.paper_lab is not None:
        scores.append(float(np.exp(-np.linalg.norm(np.subtract(a.paper_lab, b.paper_lab)) / 15.0)))
        weights.append(0.2)
    return float(np.average(scores, weights=weights)) if scores else 0.0


def draw_labels(bgr, labels):
    canvas = bgr.copy()
    for index, label in enumerate(labels):
        color = {"paper_region": (0, 200, 0), "yolo": (255, 255, 0)}.get(label.boundary, (0, 165, 255))
        cv2.polylines(canvas, [np.round(label.corners_px).astype(np.int32)], True, color, 3)
        for barcode in label.barcodes:
            code_color = (0, 0, 255) if barcode.decoded else (255, 0, 0)
            cv2.polylines(canvas, [np.round(barcode.corners_px).astype(np.int32)], True, code_color, 2)
            if barcode.decoded:
                x, y = np.round(barcode.corners_px.min(axis=0)).astype(int)
                cv2.putText(canvas, barcode.text[:24], (x, max(y - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, code_color, 2)
        size = f" {label.length_mm:.0f}x{label.width_mm:.0f}mm" if label.length_mm is not None else ""
        x, y = np.round(label.corners_px.max(axis=0)).astype(int)
        cv2.putText(canvas, f"L{index}{size}", (x - 160, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return canvas


def draw_candidates(bgr, candidates):
    """Numbered Zivid barcode results: red = decoded, blue = unconfirmed candidate in a label, grey = unconfirmed
    candidate outside any label. Thin outlines: only the SDK's axis-aligned box is known (``geometry: sdk_box``).

    The numbers match ``LabelDetector.explain_candidates()`` / the ``*_candidates.json`` debug file.
    """
    canvas = bgr.copy()
    for record in sorted(candidates, key=lambda r: (bool(r.get("text")), "label" in r)):
        if record.get("text"):
            color, note = (0, 0, 255), record["text"][:16]
        elif "label" in record:
            color, note = (255, 0, 0), "unconfirmed"
        else:
            color, note = (160, 160, 160), "unconfirmed"
        thickness = 3 if record["geometry"] == "refined" else 1
        quad = np.round(np.asarray(record["corners_px"])).astype(np.int32)
        cv2.polylines(canvas, [quad], True, color, thickness)
        x, y = quad.min(axis=0)
        cv2.putText(canvas, f"#{record['id']} {note}", (int(x), max(int(y) - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, color, 2)
    return canvas


# ------------------------------------------------------------------------------------------- CLI
def _inputs(paths):
    for path in paths:
        if path.is_dir():
            yield from sorted(path.glob("*.zdf"))
        else:
            yield path


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path, help=".zdf files (2D+3D or 2D-only) or folders of them; "
                        "PNG images cannot be scanned with the Zivid barcode API")
    parser.add_argument("--empty-conveyor", type=Path, help=".zdf of the empty belt (or a folder: newest .zdf) "
                        "for the conveyor plane; required for 2D+3D frames")
    parser.add_argument("--debug-dir", type=Path, help="Write annotated images here")
    parser.add_argument("--debug", action="store_true", help="Print every Zivid barcode result (decoded or "
                        "unconfirmed, label, geometry); with --debug-dir also write *_candidates.jpg and *_candidates.json")
    parser.add_argument("--json", type=Path, help="Write one JSON line per input here")
    return parser.parse_args(argv)


def _load(zivid, path):
    """``(frame, frame_2d_only)`` of a ZDF; the caller closes the frame."""
    if zivid.read_frame_file_type(str(path)) == zivid.FrameFileType.frame_2d:
        return zivid.Frame2D(path), True
    return zivid.Frame(path), False


def main(argv=None):
    args = parse_arguments(argv)
    paths = list(_inputs(args.inputs))
    unsupported = [path for path in paths if path.suffix.lower() != ".zdf"]
    if unsupported:
        print(f"Only .zdf captures can be scanned with the Zivid barcode API (the PNG/image has no Zivid 2D frame): "
              f"{', '.join(map(str, unsupported))}", file=sys.stderr)
        return 2
    if not paths:
        print("No .zdf files found.", file=sys.stderr)
        return 1
    import zivid

    app = zivid.Application()
    detector = LabelDetector()
    fixed_plane = None
    if args.empty_conveyor is not None:
        if args.empty_conveyor.is_dir():
            newest = sorted(args.empty_conveyor.glob("*.zdf"), key=lambda path: path.stat().st_mtime)
            args.empty_conveyor = newest[-1] if newest else args.empty_conveyor
        with zivid.Frame(args.empty_conveyor) as empty:
            fixed_plane = ConveyorPlane.fit_empty_belt(empty.point_cloud().copy_data("xyz"))
    if args.debug_dir:
        args.debug_dir.mkdir(parents=True, exist_ok=True)
    json_file = args.json.open("w", encoding="utf-8") if args.json else None
    try:
        for path in paths:
            frame, frame_2d_only = _load(zivid, path)
            with frame:
                bgr = frame_bgr(frame)
                if frame_2d_only:
                    labels = detector.detect_frame(frame, bgr=bgr)
                else:
                    xyz = frame.point_cloud().copy_data("xyz")
                    if fixed_plane is None:
                        print(f"{path.name}: 2D+3D frame needs --empty-conveyor for the conveyor plane",
                              file=sys.stderr)
                        return 2
                    labels = detector.detect_frame(frame, plane=fixed_plane, xyz=xyz, bgr=bgr)
            print(f"{path.name}: {len(labels)} label(s)" + (" (2D-only frame: no 3D features)" if frame_2d_only else ""))
            for index, label in enumerate(labels):
                size = (f"{label.length_mm:.0f} x {label.width_mm:.0f} mm, {label.area_mm2 / 100:.0f} cm2"
                        if label.area_mm2 is not None else f"{label.area_px} px")
                codes = ", ".join(f"{b.format}:{b.text}" if b.decoded else f"<unconfirmed {b.kind}>"
                                  for b in label.barcodes) or "no barcode"
                print(f"  L{index} [{label.boundary}] {size} | {codes}")
            if args.debug:
                print("  barcode candidates:")
                print("\n".join("    " + line for line in detector.explain_candidates().splitlines()))
            if json_file:
                json_file.write(json.dumps({"file": str(path), "labels": [label.to_dict() for label in labels]}) + "\n")
            if args.debug_dir:
                cv2.imwrite(str(args.debug_dir / f"{path.stem}_labels.jpg"), draw_labels(bgr, labels))
                if args.debug:
                    cv2.imwrite(str(args.debug_dir / f"{path.stem}_candidates.jpg"),
                                draw_candidates(bgr, detector.candidates))
                    (args.debug_dir / f"{path.stem}_candidates.json").write_text(
                        json.dumps(detector.candidates, indent=1), encoding="utf-8")
    finally:
        if json_file:
            json_file.close()
        detector.release()
        app.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
