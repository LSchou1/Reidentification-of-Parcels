"""Per-step figures of the parcel pipeline for the report (``parcel_pipeline.py --report-figures DIR``).

For the 1st frame and then every Nth, ``StepRecorder`` writes into ``DIR/<frame>/``:
  * ``NN_<step>.png``: one full-resolution OpenCV image per pipeline step (steps that did not run are skipped),
  * ``panel.png`` and ``panel.pdf``: all steps in one captioned grid (matplotlib, imported only here).
Everything is drawn from intermediates the analyzer already computed; with the option off nothing is recorded.
"""

from __future__ import annotations

from pathlib import Path
import textwrap

import cv2
import numpy as np

from label_features import draw_candidates, draw_labels
from parcel_features import field_of_view_edge

STEPS = {
    "01_input": ("Input", "Full-resolution 2D colour image of the Zivid 2D+3D capture."),
    "02_belt_plane": ("Conveyor plane", "Empty-belt capture: height above the fitted belt plane. Red outline: "
                      "raised parts (rails, guards) that are masked out in every frame."),
    "03_height_map": ("Height map", "Height of every 3D point above the conveyor plane (point-cloud resolution)."),
    "04_color_correction": ("Colour correction", "Moving belt: point colours before (left) and after (right) "
                            "resampling where each point was at the time of the 2D image."),
    "05_parcel_segmentation": ("Parcel segmentation", "Blue: higher than the threshold; yellow: field-of-view "
                               "edge; magenta: parcels; grey: partial parcels cut off by the view edge; cyan: "
                               "YOLO parcel boxes (YOLO mode)."),
    "06_barcodes": ("Barcode detection", "Zivid API results (red: decoded, blue: undecoded candidate on a label, "
                    "grey: undecoded elsewhere) and YOLO barcode boxes (yellow, with confidence)."),
    "07_barcode_refinement": ("Barcode outlines", "Close-ups: SDK axis-aligned box (blue) and the rotated outline "
                              "measured from the bar edges (red) or the YOLO box (yellow)."),
    "08_labels": ("Labels", "Green: label edges found; orange: barcode + quiet zone only; cyan: YOLO label boxes."),
    "09_label_assignment": ("Label to parcel", "Each parcel and the labels assigned to it share a colour; grey "
                            "labels lie on no detected parcel."),
    "10_measurements": ("3D measurements", "Top view in conveyor-plane coordinates (1 mm grid, colour = height): "
                        "minimum-area rectangle, length x width x height, highest point (white) and label "
                        "centres (black)."),
    "11_final": ("Result", "Final annotation as saved by the pipeline (*_features.jpg)."),
}
_PALETTE = [(255, 0, 255), (0, 200, 255), (0, 255, 0), (255, 128, 0), (128, 0, 255), (0, 128, 255),
            (255, 255, 0), (0, 0, 255)]


class StepRecorder:
    """Records the pipeline steps of selected frames; ``root=None`` disables it."""

    def __init__(self, root: Path | None = None, every: int = 1, panel: bool = True):
        self.root = None if root is None else Path(root)
        self.every = every
        self.panel = panel
        self._frame = None

    @property
    def active(self):
        return self._frame is not None

    def begin(self, frame_name, index):
        """Select frame ``index`` (0-based) for recording if it is the 1st or an Nth frame."""
        self._frame = frame_name if self.root is not None and index % self.every == 0 else None
        return self.active

    def record(self, analyzer, analysis, trace):
        if not self.active:
            return None
        folder = self.root / self._frame
        self._frame = None
        steps = render_steps(analyzer, analysis, trace)
        write_steps(folder, steps, self.panel)
        return folder


def write_steps(folder, steps, panel=True):
    """``steps`` is a list of (name, BGR image); writes ``name.png`` and optionally the panel."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, image in steps:
        if not cv2.imwrite(str(folder / f"{name}.png"), image):
            raise RuntimeError(f"Could not write {folder / name}.png")
    if panel and steps:
        write_panel(folder, steps)


def write_panel(folder, steps, columns=3, width_px=900):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = int(np.ceil(len(steps) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 4.9 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, (name, image) in zip(axes.ravel(), steps):
        scale = min(1.0, width_px / image.shape[1])
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        axis.imshow(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        title, caption = STEPS.get(name, (name, ""))
        axis.set_title(f"{name[:2]}  {title}", fontsize=11, loc="left")
        axis.text(0.0, -0.03, textwrap.fill(caption, 70), transform=axis.transAxes, va="top", fontsize=7.5)
    figure.tight_layout(h_pad=3.0)
    for suffix in ("png", "pdf"):
        figure.savefig(Path(folder) / f"panel.{suffix}", dpi=150)
    plt.close(figure)


# ------------------------------------------------------------------------------------------ rendering
def _height_image(heights, vmax=None, vmin=0.0):
    finite = np.isfinite(heights)
    if vmax is None:
        vmax = max(float(np.percentile(heights[finite], 99)) if finite.any() else 1.0, vmin + 1.0)
    norm = np.clip((np.nan_to_num(heights, nan=vmin) - vmin) / (vmax - vmin), 0, 1)
    image = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image[~finite] = 0
    return _with_colorbar(image, vmin, vmax)


def _with_colorbar(image, vmin, vmax, unit="mm"):
    height = image.shape[0]
    bar = np.full((height, 110, 3), 255, np.uint8)
    top, bottom = 20, height - 20
    ramp = np.linspace(255, 0, bottom - top).astype(np.uint8)[:, None]
    bar[top:bottom, 10:35] = cv2.applyColorMap(np.repeat(ramp, 25, axis=1), cv2.COLORMAP_TURBO)
    for fraction in np.linspace(0, 1, 5):
        y = int(bottom - fraction * (bottom - top))
        cv2.putText(bar, f"{vmin + fraction * (vmax - vmin):.0f} {unit}", (40, y + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1)
    return np.hstack([image, bar])


def _to_cloud(points_px, mapping):
    return (np.asarray(points_px, np.float32) - [mapping.col_offset, mapping.row_offset]) / \
        [mapping.col_stride, mapping.row_stride]


def _put(canvas, text, origin, color, scale=0.9, thickness=2):
    x, y = int(origin[0]), max(int(origin[1]), 20)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def _tint(canvas, mask, color, alpha=0.45):
    canvas[mask] = (canvas[mask] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def _draw_yolo(canvas, detections, cls, color, transform=None):
    for detection in detections:
        if detection.cls != cls:
            continue
        quad = detection.corners_px if transform is None else transform(detection.corners_px)
        cv2.polylines(canvas, [np.round(quad).astype(np.int32)], True, color, 2)
        _put(canvas, f"{cls} {detection.confidence:.2f}", quad.min(axis=0) - [0, 6], color, 0.6, 1)


def _segmentation(analyzer, analysis, trace):
    heights = trace["heights"]
    config = analyzer.parcel_config
    canvas = (trace["cloud_bgr"] * 0.6).astype(np.uint8)
    high = np.nan_to_num(heights, nan=0.0) > config.min_height_mm
    if analyzer.ignore_mask is not None:
        high &= ~analyzer.ignore_mask
    _tint(canvas, high, (255, 80, 0), 0.35)
    _tint(canvas, field_of_view_edge(heights, config), (0, 220, 255), 0.35)
    for region in trace.get("regions") or []:
        _tint(canvas, region, (255, 255, 0), 0.2)
    _draw_yolo(canvas, analysis.yolo_detections if trace.get("regions") is not None else [], "parcel",
               (255, 255, 0), lambda quad: _to_cloud(quad, analysis.mapping))
    for partial in analysis.partial_parcels:
        cv2.polylines(canvas, [partial.contour], True, (170, 170, 170), 2)
    for index, observation in enumerate(analysis.parcels):
        cv2.polylines(canvas, [observation.parcel.contour], True, (255, 0, 255), 2)
        _put(canvas, f"P{index}", observation.parcel.contour.reshape(-1, 2).min(axis=0), (255, 0, 255), 0.7)
    return canvas


def _refinement_tiles(bgr, candidates, tile_h=180, per_row=6):
    tiles = []
    for record in candidates:
        quad = np.asarray(record["corners_px"], np.float32)
        points = quad if record["sdk_box_px"] is None else np.vstack([quad, _box_corners(record["sdk_box_px"])])
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)
        pad = 0.3 * max(x1 - x0, y1 - y0, 20)
        x0, y0 = int(max(x0 - pad, 0)), int(max(y0 - pad, 0))
        x1, y1 = int(min(x1 + pad, bgr.shape[1])), int(min(y1 + pad, bgr.shape[0]))
        scale = tile_h / max(y1 - y0, 1)
        crop = cv2.resize(bgr[y0:y1, x0:x1], (max(int((x1 - x0) * scale), 1), tile_h))

        def local(quad_px):
            return np.round((np.asarray(quad_px, np.float32) - [x0, y0]) * scale).astype(np.int32)

        if record["sdk_box_px"] is not None:
            cv2.polylines(crop, [local(_box_corners(record["sdk_box_px"]))], True, (255, 0, 0), 1)
        color = (0, 220, 255) if record["geometry"] == "yolo" else (0, 0, 255)
        if record["geometry"] != "sdk_box":
            cv2.polylines(crop, [local(quad)], True, color, 2)
        _put(crop, f"#{record['id']} {record.get('text', '')[:14]}", (4, 18), (255, 255, 255), 0.5, 1)
        tiles.append(cv2.copyMakeBorder(crop, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    if not tiles:
        return None
    rows = [tiles[i:i + per_row] for i in range(0, len(tiles), per_row)]
    width = max(sum(tile.shape[1] for tile in row) for row in rows)
    return np.vstack([cv2.copyMakeBorder(np.hstack(row), 0, 0, 0, width - sum(t.shape[1] for t in row),
                                         cv2.BORDER_CONSTANT, value=(255, 255, 255)) for row in rows])


def _box_corners(box):
    x, y, width, height = box
    return np.array([[x, y], [x + width, y], [x + width, y + height], [x, y + height]], np.float32)


def _assignment(analysis):
    canvas = analysis.bgr.copy()
    shape = canvas.shape[:2]
    for index, observation in enumerate(analysis.parcels):
        color = _PALETTE[index % len(_PALETTE)]
        mask = cv2.resize(observation.parcel.mask.astype(np.uint8), (shape[1], shape[0]),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        _tint(canvas, mask, color, 0.35)
        for label in observation.labels:
            cv2.polylines(canvas, [np.round(label.corners_px).astype(np.int32)], True, color, 5)
        _put(canvas, f"P{index}: {len(observation.labels)} label(s)",
             _to_image(observation.parcel.contour.reshape(-1, 2).min(axis=0), analysis.mapping), color, 1.1, 3)
    for label in analysis.unassigned_labels:
        cv2.polylines(canvas, [np.round(label.corners_px).astype(np.int32)], True, (160, 160, 160), 5)
    return canvas


def _to_image(point, mapping):
    return np.asarray(point) * [mapping.col_stride, mapping.row_stride] + [mapping.col_offset, mapping.row_offset]


def _top_view(analyzer, analysis, trace, cell_mm=1.0):
    xyz, heights, plane = trace["xyz"], trace["heights"], analyzer.plane
    clouds, pixels = [], []
    for observation in analysis.parcels:
        parcel = observation.parcel
        inside = parcel.mask & np.isfinite(heights) & (heights > analyzer.parcel_config.min_height_mm)
        clouds.append(plane.to_plane_coords(xyz[inside]) if inside.sum() >= 10 else np.empty((0, 3)))
        pixels.append(np.argwhere(inside)[:, ::-1] if inside.sum() >= 10 else np.empty((0, 2)))
    if not any(len(points) for points in clouds):
        return None
    # Plane axes are arbitrary; reorder/flip them so the top view has the same orientation as the camera image.
    plane_xy = np.vstack([points[:, :2] for points in clouds if len(points)])
    image_xy = np.vstack([cells for cells in pixels if len(cells)]).astype(float)
    corr = np.array([[np.corrcoef(image_xy[:, i], plane_xy[:, j])[0, 1] for j in range(2)] for i in range(2)])
    order = [0, 1] if abs(corr[0, 0]) + abs(corr[1, 1]) >= abs(corr[0, 1]) + abs(corr[1, 0]) else [1, 0]
    signs = np.sign([corr[0, order[0]], corr[1, order[1]]])
    signs[signs == 0] = 1

    def orient(points):
        points = np.asarray(points, dtype=float)
        oriented = points.copy()
        oriented[..., :2] = points[..., order] * signs
        return oriented

    clouds = [orient(points) for points in clouds]
    every = np.vstack([points for points in clouds if len(points)])
    origin = every[:, :2].min(axis=0) - 40
    size = np.ceil((every[:, :2].max(axis=0) + 40 - origin) / cell_mm).astype(int) + 1
    grid = np.full((size[1], size[0]), np.nan, np.float32)
    for points in clouds:
        cells = np.floor((points[:, :2] - origin) / cell_mm).astype(int)
        np.fmax.at(grid, (cells[:, 1], cells[:, 0]), points[:, 2].astype(np.float32))
    vmax = max(float(np.nanpercentile(grid, 99)), 1.0)
    canvas = _height_image(grid, vmax)[:, :grid.shape[1]].copy()
    canvas[np.isnan(grid)] = 255

    def cell(point):
        return tuple(np.round((orient(point)[:2] - origin) / cell_mm).astype(int))

    for index, (observation, points) in enumerate(zip(analysis.parcels, clouds)):
        parcel = observation.parcel
        if not len(points):
            continue
        rect = cv2.minAreaRect(((points[:, :2] - origin) / cell_mm).astype(np.float32))
        cv2.polylines(canvas, [np.round(cv2.boxPoints(rect)).astype(np.int32)], True, (0, 0, 0), 2)
        if parcel.highest_point_xyz_mm is not None:
            cv2.circle(canvas, cell(plane.to_plane_coords(parcel.highest_point_xyz_mm)), 7, (255, 255, 255), -1)
        for label in observation.labels:
            if label.center_xyz_mm is not None:
                cv2.circle(canvas, cell(plane.to_plane_coords(label.center_xyz_mm)), 6, (0, 0, 0), -1)
        if parcel.length_mm is not None:
            text = f"P{index} {parcel.length_mm:.0f}x{parcel.width_mm:.0f}x{parcel.max_height_mm:.0f} mm"
            anchor = np.array(rect[0]) - [rect[1][0] / 2, 0]
            _put(canvas, text, np.maximum(anchor, 5), (255, 255, 255), 0.7)
    return _with_colorbar(canvas, 0, vmax)


def render_steps(analyzer, analysis, trace):
    """List of (step name, BGR image) for one analysed frame; ``trace`` holds the analyzer intermediates."""
    from parcel_pipeline import draw_analysis

    bgr = analysis.bgr
    steps = [("01_input", bgr)]
    if trace.get("empty_heights") is not None:
        belt = _height_image(trace["empty_heights"], 30.0, -10.0)
        if analyzer.ignore_mask is not None:
            contours, _ = cv2.findContours(analyzer.ignore_mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(belt, contours, -1, (0, 0, 255), 2)
        steps.append(("02_belt_plane", belt))
    steps.append(("03_height_map", _height_image(trace["heights"])))
    if trace.get("raw_cloud_bgr") is not None:
        steps.append(("04_color_correction", np.hstack([trace["raw_cloud_bgr"], trace["cloud_bgr"]])))
    steps.append(("05_parcel_segmentation", _segmentation(analyzer, analysis, trace)))
    barcodes = draw_candidates(bgr, analysis.barcode_candidates)
    _draw_yolo(barcodes, analysis.yolo_detections, "barcode", (0, 220, 255))
    steps.append(("06_barcodes", barcodes))
    tiles = _refinement_tiles(bgr, analysis.barcode_candidates)
    if tiles is not None:
        steps.append(("07_barcode_refinement", tiles))
    labels = [label for observation in analysis.parcels for label in observation.labels] + analysis.unassigned_labels
    label_image = draw_labels(bgr, labels)
    if analyzer.detectors.label == "yolo":
        _draw_yolo(label_image, analysis.yolo_detections, "label", (255, 255, 0))
    steps.append(("08_labels", label_image))
    steps.append(("09_label_assignment", _assignment(analysis)))
    top = _top_view(analyzer, analysis, trace)
    if top is not None:
        steps.append(("10_measurements", top))
    steps.append(("11_final", draw_analysis(analysis)))
    return steps
