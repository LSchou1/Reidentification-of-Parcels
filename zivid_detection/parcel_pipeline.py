r"""Capture parcels and extract shape, height, volume, colour, labels and barcode features.

Run ``python parcel_pipeline.py --help`` to see these options in the terminal.

Examples (run from this folder, or replace the script name with its full path):
    1. Capture an empty belt once:  python capture_sequence.py --count 1 --settings configs\Fast-Optimized-Defaults.yml --output-dir ..\data\zivid\raw\Empty-Conveyor
    2. Capture and analyse live:    python parcel_pipeline.py --count 1 --settings configs\Fast-Optimized-Defaults.yml --empty-conveyor ..\data\zivid\raw\Empty-Conveyor
    3. Analyse saved captures:      python parcel_pipeline.py --input ..\data\zivid\raw\Test-Captures-SpeedTest-Standstill --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB
    4. Explain barcode detection:   add --debug to print every Zivid barcode result and save candidate images/JSON
    5. Moving belt (200 mm/s):      add --speed 200 --conveyor-transform configs\ConveyorTransformV2.yml
    6. Faster saved-frame batches:  add --workers 2 (one process remains the default)
    7. Find remaining bottlenecks:  add --timings ..\data\zivid\results\stage_times.json

Barcodes are read with the Zivid SDK barcode API, which needs a Zivid barcode license (see
docs/barcode_api.md) and 2D+3D frames with a 2D color image.

Arguments:
    --input PATH [PATH ...]   Analyse one or more saved .zdf files or folders instead of capturing.
                              A folder contributes its top-level .zdf files; no camera is needed.
    --empty-conveyor PATH     Required. Empty-belt .zdf, or a folder containing one (the newest .zdf is used),
                              recorded with the same camera placement. Gives the conveyor plane and masks
                              rails/guards; frames that do not fit it (camera moved) stop with an error.
    --results PATH            JSON Lines output file; defaults to features.jsonl in --output-dir.
    --output-dir PATH         Capture output folder and location for annotated/debug images.
                              Defaults to data/zivid/raw/Test-Captures1 in the repository.
    --no-images               Do not save annotated *_features.jpg images.
    --image-every N           Save the annotated image of the 1st frame and then every Nth frame
                              (default 1 = every frame). Features, catalog and debug output cover all frames.
    --debug                   Print every Zivid barcode result (decoded/unconfirmed) and save *_candidates.jpg/.json files.
    --catalog PATH            Load or create a parcel catalog, match detected parcels, and save sightings.
                              Exported catalog reports are written in the catalog's parent folder.
    --reset-catalog           Start the --catalog empty rather than extending an existing catalog.
    --speed MM_PER_S          Conveyor speed for moving-belt color correction (default 0 = off). Parcel colors
                              are resampled where each point was when the 2D image was taken (conveyor_color.py).
                              Label/barcode mm geometry is not corrected for the motion.
    --conveyor-transform PATH Camera-to-conveyor transform .yml (Zivid Studio); required with a non-zero --speed.
    --workers N               Saved-frame worker processes (default 1). Try 2 with sufficient memory;
                              workers own separate SDK objects. Features/catalog updates remain in file order.
    --timings PATH            Optional stage timing JSON (count, total, median and p95 seconds).
    --ip ADDRESS              Camera IPv4 address (default: 172.28.60.5); used for live capture.
    --count N                 Number of captures to analyse (default: 1); 0 captures until Ctrl+C.
    --interval SECONDS        Target delay between capture starts (default: 0, back-to-back).
    --settings PATH           2D+3D capture settings YAML (default: configs/Standstill-Defaults.yml in
                              this module). Supply --settings if unavailable, or use --auto-settings.
    --auto-settings           Let Capture Assistant choose capture settings instead of --settings.

When --input is supplied, the camera capture options (--ip, --count, --interval, --settings and
--auto-settings) are not used. --count and --interval apply to live capture; --count 0 runs continuously.

The serial path shares frame-wide colour/height maps and uses bounded colour-resampling chunks without
reducing resolution or changing detection thresholds. Workers receive only file paths and return feature
records plus encoded images, not full clouds/masks; submitted work is bounded by the worker count.
Both modes retain all normal/debug outputs. Worker failures propagate; they are not skipped.
Timing stages overlap/nest; their totals must not be added together. With workers, ``saved_frames_wall``
measures elapsed processing time, while ``frame`` and stage samples describe individual worker tasks.
Worker startup and parent-side writes are not included in worker ``frame`` samples.

Measured on 15 representative FastSpeed frames, keeping all outputs: median serial frame time fell from
7.18 to 4.76 s, end-to-end serial time from 107.7 to 73.7 s, and peak benchmark working set from 1.54 to
0.95 GB. The two-worker CLI took 44.7 s. These are machine-specific measurements, not guaranteed rates;
workers need additional memory. Detection results, images and catalog reports matched the baseline.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
import json
import multiprocessing
from multiprocessing.util import Finalize
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from capture_sequence import build_parser, run, validate_arguments
from label_features import (ConveyorPlane, Label, LabelDetector, PixelMapping, _fill_quad, draw_candidates,
                            draw_labels, frame_bgr)
from parcel_features import (Parcel, ParcelConfig, background_mask, empty_belt_mismatch, extract_parcels,
                             median_lab)
from yolo_detector import DetectorOptions, YoloDetector, add_detector_arguments, detector_options, select


_PAPER_MIN_L = 204
_PAPER_MAX_AB = 12


def _image_bbox(contour, mapping):
    scale = np.array([mapping.col_stride, mapping.row_stride, mapping.col_stride, mapping.row_stride])
    offset = np.array([mapping.col_offset, mapping.row_offset, 0, 0])
    return np.round(np.array(cv2.boundingRect(contour)) * scale + offset).astype(int).tolist()


def _paper_mask(color_lab, min_l, max_ab):
    return ((color_lab[..., 0] >= min_l)
            & (np.abs(color_lab[..., 1].astype(np.int16) - 128) <= max_ab)
            & (np.abs(color_lab[..., 2].astype(np.int16) - 128) <= max_ab))


class StageTimings:
    """Optional frame-scoped stage measurements; nested stage totals must not be added together."""

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.samples: dict[str, list[float]] = {}

    @contextmanager
    def measure(self, name):
        if not self.enabled:
            yield
            return
        started = perf_counter()
        try:
            yield
        finally:
            self.samples.setdefault(name, []).append(perf_counter() - started)

    def summary(self):
        return {name: {"count": len(values), "total_s": sum(values),
                       "median_s": float(np.median(values)),
                       "p95_s": float(np.percentile(values, 95))}
                for name, values in self.samples.items()}

    def write(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.summary(), indent=2), encoding="utf-8")


@dataclass
class ParcelObservation:
    """One parcel in one frame, with the labels found on it (input for the ParcelCatalog)."""

    parcel: Parcel
    labels: list = field(default_factory=list)
    timestamp: datetime | None = None
    label_poses: list = field(default_factory=list)  # per label: position/angle in the parcel's own frame
    image_bbox_px: list | None = None  # [x, y, w, h] of the parcel in the 2D image

    @property
    def barcodes(self):
        return sorted({text for label in self.labels for text in label.texts})

    def to_dict(self):
        poses = self.label_poses or [None] * len(self.labels)
        return {
            "timestamp": None if self.timestamp is None else self.timestamp.isoformat(),
            "barcodes": self.barcodes,
            **self.parcel.to_dict(),
            "image_bbox_px": self.image_bbox_px,
            "labels": [{**label.to_dict(), "on_parcel": pose} for label, pose in zip(self.labels, poses)],
        }


@dataclass
class FrameAnalysis:
    parcels: list
    unassigned_labels: list  # labels not lying on any detected parcel
    timestamp: datetime | None
    bgr: np.ndarray = field(repr=False)
    mapping: PixelMapping = field(repr=False)
    barcode_candidates: list = field(default_factory=list, repr=False)  # LabelDetector.candidates (debug)
    color_correction: dict | None = None  # conveyor_color.corrected_cloud_bgr info, when --speed is used
    partial_parcels: list = field(default_factory=list)  # PartialParcel: cut off by the view edge, not catalogued
    detectors: dict | None = None  # methods/YOLO provenance when a YOLO detector option is used
    yolo_detections: list = field(default_factory=list, repr=False)  # all YoloDetection boxes of the frame

    def to_dict(self):
        record = {
            "timestamp": None if self.timestamp is None else self.timestamp.isoformat(),
            "parcels": [parcel.to_dict() for parcel in self.parcels],
            "partial_parcels": [self._partial_dict(partial) for partial in self.partial_parcels],
            "unassigned_labels": [label.to_dict() for label in self.unassigned_labels],
        }
        if self.color_correction is not None:
            record["color_correction"] = self.color_correction
        if self.detectors is not None:
            record["detectors"] = self.detectors
        return record

    def _partial_dict(self, partial):
        return {**partial.to_dict(),
                "image_bbox_px": _image_bbox(partial.contour, self.mapping)}


def assign_labels(parcels: list[Parcel], labels: list[Label], mapping: PixelMapping, cloud_shape,
                  diagnostics=None):
    """Give each label to the parcel it overlaps most (label masks are in 2D resolution, parcels in 3D)."""
    assigned = [[] for _ in parcels]
    unassigned = []
    for label_index, label in enumerate(labels):
        cloud_mask = mapping.mask_to_cloud(label.mask, cloud_shape)
        overlaps = [int(np.count_nonzero(cloud_mask & parcel.mask)) for parcel in parcels]
        if overlaps and max(overlaps) > 0:
            parcel_index = int(np.argmax(overlaps))
            assigned[parcel_index].append(label)
            assignment_status = "assigned"
        else:
            unassigned.append(label)
            parcel_index = None
            assignment_status = "unassigned"
        if diagnostics is not None and diagnostics.wants("assembly"):
            diagnostics.record("assembly", "label_overlap", image=cloud_mask,
                               status=assignment_status,
                               explanation=("Assigned to the parcel with maximum cloud-mask overlap."
                                            if parcel_index is not None else
                                            "No detected parcel overlaps this label mask."),
                               label=label_index, overlap_pixels=overlaps, parcel=parcel_index)
    return assigned, unassigned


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
    angle = None
    if label.orientation_deg is not None:
        angle = round((label.orientation_deg - parcel.orientation_deg + 90.0) % 180.0 - 90.0, 1)
    return {"offset_along_mm": round(float(offset @ along), 1), "offset_across_mm": round(float(offset @ across), 1),
            "angle_deg": angle}


def material_color(parcel: Parcel, labels: list[Label], cloud_bgr, mapping: PixelMapping, min_fraction=0.25,
                   paper_min_l=_PAPER_MIN_L, paper_max_ab=_PAPER_MAX_AB, color_lab=None, paper_mask=None,
                   diagnostics=None, parcel_index=None):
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
    candidates = (parcel.mask & ~covered & ~paper_mask, parcel.mask & ~covered)
    for candidate_index, material in enumerate(candidates):
        if np.count_nonzero(material) >= minimum:
            parcel.color_lab = median_lab(cloud_bgr, material, color_lab)
            if diagnostics is not None and diagnostics.wants("assembly"):
                panels = np.hstack([parcel.mask.astype(np.uint8) * 255, covered.astype(np.uint8) * 255,
                                    paper_mask.astype(np.uint8) * 255, material.astype(np.uint8) * 255])
                diagnostics.record(
                    "assembly", "material_color", image=panels,
                    status="completed" if candidate_index == 0 else "fallback",
                    explanation=("Parcel material colour excludes labels and white paper." if candidate_index == 0
                                 else "Too little material remained after paper removal; retained all non-label pixels."),
                    parcel=parcel_index, strategy="labels_and_paper" if candidate_index == 0 else "labels_only",
                    selected_fraction=float(np.count_nonzero(material) / max(np.count_nonzero(parcel.mask), 1)),
                    minimum_fraction=min_fraction, color_lab=parcel.color_lab)
            return
    if diagnostics is not None and diagnostics.wants("assembly"):
        diagnostics.record("assembly", "material_color", status="fallback",
                           explanation="Too little material remained after exclusions; retained the existing parcel colour.",
                           parcel=parcel_index, minimum_fraction=min_fraction)


class FrameAnalyzer:
    """Analyses frames; ``color_correction=(speed_mm_s, camera_to_conveyor)`` recolors moving-belt clouds.

    ``detectors`` (``yolo_detector.DetectorOptions``) selects 3D/YOLO parcels, heuristic/YOLO labels and
    API/YOLO/YOLO-guided barcodes; the default is the 3D + heuristic + Zivid API pipeline.
    """

    def __init__(self, plane: ConveyorPlane, ignore_mask=None,
                 label_detector: LabelDetector | None = None, parcel_config: ParcelConfig | None = None,
                 color_correction: tuple | None = None, timings: StageTimings | None = None,
                 detectors: DetectorOptions | None = None, diagnostics=None):
        self.plane = plane
        self.ignore_mask = ignore_mask
        self.detectors = detectors or DetectorOptions()
        self.label_detector = label_detector or LabelDetector(barcode_detector=self.detectors.barcode,
                                                              label_detector=self.detectors.label)
        self.label_detector.diagnostics = diagnostics
        self.parcel_config = parcel_config or ParcelConfig()
        self.color_correction = color_correction
        self._color_warned = False
        self.timings = timings or StageTimings()
        self.diagnostics = diagnostics
        self.yolo = YoloDetector(self.detectors.yolo) if self.detectors.uses_yolo else None
        self._provenance = None
        self.recorder = None  # report_figures.StepRecorder; the caller selects frames with recorder.begin()
        self.empty_heights = None  # empty-belt heights (report figures only)

    def _cloud_bgr(self, frame, point_cloud, xyz):
        cloud_bgr = cv2.cvtColor(point_cloud.copy_data("bgra_srgb"), cv2.COLOR_BGRA2BGR)
        if self.color_correction is None:
            if self.diagnostics is not None and self.diagnostics.wants("color"):
                self.diagnostics.record("color", "motion_correction", image=cloud_bgr, status="not applicable",
                                        explanation="No moving-belt correction was configured.")
            return cloud_bgr, None
        from conveyor_color import corrected_cloud_bgr

        speed, camera_to_conveyor = self.color_correction
        try:
            corrected, info = corrected_cloud_bgr(frame, speed, camera_to_conveyor, cloud_bgr, xyz)
            if self.diagnostics is not None and self.diagnostics.wants("color"):
                self.diagnostics.record("color", "motion_correction",
                                        image=np.hstack([cloud_bgr, corrected]),
                                        explanation="Raw cloud colours (left); corrected colours (right).",
                                        **info)
            return corrected, info
        except Exception as error:  # keep analysing with the raw colors rather than dropping the frame
            if not self._color_warned:
                print(f"WARNING: color correction failed, using uncorrected colors: {error}", file=sys.stderr,
                      flush=True)
                self._color_warned = True
            if self.diagnostics is not None and self.diagnostics.wants("color"):
                self.diagnostics.record("color", "motion_correction", image=cloud_bgr, status="fallback",
                                        explanation=f"Correction failed; raw colours were retained: {error}",
                                        speed_mm_s=float(speed), error=str(error))
            return cloud_bgr, {"applied": False, "speed_mm_s": float(speed), "error": str(error)}

    def release(self):
        """Release the Zivid barcode detector; call before the zivid.Application is released."""
        self.label_detector.release()

    @classmethod
    def from_empty_conveyor(cls, empty_frame, **kwargs):
        xyz = empty_frame.point_cloud().copy_data("xyz")
        plane = ConveyorPlane.fit_empty_belt(xyz)
        config = kwargs.get("parcel_config") or ParcelConfig()
        analyzer = cls(plane=plane, ignore_mask=background_mask(xyz, plane, config), **kwargs)
        analyzer.empty_heights = plane.heights(xyz).astype(np.float32)
        diagnostics = analyzer.diagnostics
        if diagnostics is not None and diagnostics.wants("calibration"):
            valid_heights = analyzer.empty_heights[np.isfinite(analyzer.empty_heights)]
            residuals = np.abs(valid_heights)
            diagnostics.record("calibration", "empty_belt_plane", image=analyzer.empty_heights,
                               explanation="Empty-belt heights from the fitted conveyor plane.",
                               centroid_xyz_mm=plane.centroid, normal_xyz=plane.normal,
                               valid_points=int(valid_heights.size),
                               within_4mm_fraction=float(np.mean(residuals <= 4.0)) if residuals.size else 0.0,
                               median_absolute_residual_mm=float(np.median(residuals)) if residuals.size else None,
                               p95_absolute_residual_mm=float(np.percentile(residuals, 95)) if residuals.size else None)
            diagnostics.record("calibration", "guard_mask", image=analyzer.ignore_mask,
                               explanation="Raised empty-belt regions, dilated and excluded from parcel masks.",
                               background_margin_px=config.background_margin_px)
        return analyzer

    def analyze(self, frame) -> FrameAnalysis:
        recording = self.recorder is not None and self.recorder.active
        point_cloud = frame.point_cloud()
        with self.timings.measure("copy_xyz"):
            xyz = point_cloud.copy_data("xyz")
        with self.timings.measure("color_correction"):
            cloud_bgr, color_info = self._cloud_bgr(frame, point_cloud, xyz)
        with self.timings.measure("finite_mask"):
            finite = np.all(np.isfinite(xyz), axis=2)
        plane = self.plane
        with self.timings.measure("shared_maps"):
            heights = plane.heights(xyz)
            color_lab = cv2.cvtColor(cloud_bgr, cv2.COLOR_BGR2LAB)
        ignore_mask = self.ignore_mask
        if ignore_mask is not None:
            mismatch = empty_belt_mismatch(heights, ignore_mask.shape, diagnostics=self.diagnostics)
            if mismatch:
                raise RuntimeError(f"The empty-belt capture does not match this camera placement ({mismatch}); "
                                   "record a new one with: python capture_sequence.py --count 1 --output-dir <folder>")
        bgr = frame_bgr(frame)  # rejects frames without a Zivid 2D image
        mapping = PixelMapping.from_shapes(bgr.shape, xyz.shape)
        if self.diagnostics is not None and self.diagnostics.wants("calibration"):
            self.diagnostics.record("calibration", "input_and_mapping", image=bgr,
                                    explanation="Full-resolution input; point-cloud/image mapping recorded.",
                                    image_shape=bgr.shape[:2], cloud_shape=xyz.shape[:2],
                                    row_stride=mapping.row_stride, col_stride=mapping.col_stride,
                                    row_offset=mapping.row_offset, col_offset=mapping.col_offset,
                                    finite_point_fraction=float(finite.mean()))
        if self.diagnostics is not None and self.diagnostics.wants("parcels"):
            self.diagnostics.record("parcels", "height_map", image=heights,
                                    explanation="Height above the calibrated conveyor plane in millimetres.",
                                    min_height_mm=self.parcel_config.min_height_mm,
                                    invalid_points=int(np.count_nonzero(~finite)))
        options, yolo_cfg = self.detectors, self.detectors.yolo
        detections = []
        if self.yolo is not None:
            floor = min(yolo_cfg.confidence, yolo_cfg.guided_confidence) if options.barcode == "yolo-guided" \
                else yolo_cfg.confidence
            with self.timings.measure("yolo_inference"):
                detections = self.yolo.detect(bgr, floor)
        regions = None
        if options.parcel == "yolo":
            regions = [mapping.mask_to_cloud(_fill_quad(bgr.shape, d.corners_px), xyz.shape)
                       for d in select(detections, "parcel", yolo_cfg.confidence)]
        with self.timings.measure("parcel_extraction"):
            partial = []
            parcels = extract_parcels(xyz, plane, cloud_bgr, self.parcel_config, ignore_mask,
                                     heights=heights.astype(np.float32), color_lab=color_lab, partial=partial,
                                     regions=regions, diagnostics=self.diagnostics)

        yolo_barcodes = () if options.barcode == "api" else select(
            detections, "barcode", yolo_cfg.guided_confidence if options.barcode == "yolo-guided"
            else yolo_cfg.confidence)
        yolo_labels = select(detections, "label", yolo_cfg.confidence) if options.label == "yolo" else ()
        with self.timings.measure("labels_total"):
            labels = self.label_detector.detect_frame(frame, plane=plane, mapping=mapping, xyz=xyz, bgr=bgr,
                                                     heights=heights, finite=finite, timings=self.timings,
                                                     yolo_barcodes=yolo_barcodes, yolo_labels=yolo_labels)
        with self.timings.measure("label_assignment"):
            assigned, unassigned = assign_labels(parcels, labels, mapping, xyz.shape,
                                                 diagnostics=self.diagnostics)
        with self.timings.measure("material_color"):
            paper = _paper_mask(color_lab, _PAPER_MIN_L, _PAPER_MAX_AB)
            for index, (parcel, parcel_labels) in enumerate(zip(parcels, assigned)):
                material_color(parcel, parcel_labels, cloud_bgr, mapping, color_lab=color_lab, paper_mask=paper,
                               diagnostics=self.diagnostics, parcel_index=index)
        if not parcels and self.diagnostics is not None and self.diagnostics.wants("assembly"):
            self.diagnostics.record("assembly", "material_color", status="not applicable",
                                    explanation="No whole parcels were available for material-colour estimation.")

        timestamp = frame.info.time_stamp
        observations = [
            ParcelObservation(parcel, parcel_labels, timestamp,
                              [label_pose_on_parcel(label, parcel, plane) for label in parcel_labels],
                              _image_bbox(parcel.contour, mapping))
            for parcel, parcel_labels in zip(parcels, assigned)
        ]
        if self.diagnostics is not None and self.diagnostics.wants("assembly"):
            self.diagnostics.record(
                "assembly", "label_pose_on_parcel",
                status="completed" if any(observation.labels for observation in observations) else "no candidates",
                explanation="Label centre offsets and angle in each assigned parcel's own frame.",
                poses={f"P{index}": observation.label_poses
                       for index, observation in enumerate(observations) if observation.labels})
        analysis = FrameAnalysis(observations, unassigned, timestamp, bgr, mapping,
                                 list(self.label_detector.candidates), color_info, partial, self._detector_record(),
                                 detections)
        if self.diagnostics is not None:
            from report_figures import _assignment, _segmentation

            if self.diagnostics.wants("parcels"):
                self.diagnostics.record(
                    "parcels", "segmentation_and_filtering", image=_segmentation(
                        self, analysis, {"heights": heights, "cloud_bgr": cloud_bgr, "regions": regions}),
                    status="completed" if parcels or partial else "no candidates",
                    explanation="Final whole/partial contours after height filtering, morphology, edge checks and "
                                "minimum-area filtering.",
                    whole_parcels=len(parcels), partial_parcels=len(partial),
                    min_area_mm2=self.parcel_config.min_area_mm2,
                    detector=options.parcel)
            if self.diagnostics.wants("barcodes"):
                from label_features import draw_candidates

                self.diagnostics.record(
                    "barcodes", "barcode_candidates", image=draw_candidates(bgr, analysis.barcode_candidates),
                    status="completed" if analysis.barcode_candidates else "no candidates",
                    explanation="Barcode results and candidate geometry returned by the selected detector.",
                    candidates=analysis.barcode_candidates,
                    detector=options.barcode)
            if self.diagnostics.wants("labels"):
                labels_found = [label for observation in observations for label in observation.labels] + unassigned
                self.diagnostics.record(
                    "labels", "label_regions", image=draw_labels(bgr, labels_found),
                    status="completed" if labels_found else "no candidates",
                    explanation="Final label regions after barcode-seeded/text-seeded detection and merging.",
                    labels=[{"boundary": label.boundary, "area_px": label.area_px,
                             "barcodes": [barcode.text for barcode in label.barcodes]} for label in labels_found],
                    unassigned_labels=len(unassigned))
            if self.diagnostics.wants("assembly"):
                self.diagnostics.record(
                    "assembly", "label_assignment", image=_assignment(analysis),
                    status="completed" if labels else "no candidates",
                    explanation="Labels are assigned by maximum overlap in point-cloud coordinates.",
                    parcels=len(observations), labels=len(labels), unassigned_labels=len(unassigned))
        if recording:
            raw = None
            if color_info is not None and self.color_correction is not None:
                raw = cv2.cvtColor(point_cloud.copy_data("bgra_srgb"), cv2.COLOR_BGRA2BGR)
            with self.timings.measure("report_figures"):
                self.recorder.record(self, analysis, {
                    "xyz": xyz, "heights": heights, "cloud_bgr": cloud_bgr, "raw_cloud_bgr": raw,
                    "regions": regions, "empty_heights": self.empty_heights})
        return analysis

    def _detector_record(self):
        """Methods, YOLO weights/thresholds, inference time and barcode counts; None for the default pipeline."""
        if self.yolo is None:
            return None
        if self._provenance is None:
            self._provenance = self.yolo.provenance()
        options = self.detectors
        return {"parcel": options.parcel, "label": options.label, "barcode": options.barcode,
                "yolo": self._provenance, "yolo_inference_s": round(self.yolo.last_inference_s, 4),
                **{k: v for k, v in self.label_detector.summary.items() if k != "barcode_detector"}}


def draw_analysis(analysis: FrameAnalysis):
    labels = [label for observation in analysis.parcels for label in observation.labels] + analysis.unassigned_labels
    canvas = draw_labels(analysis.bgr, labels)
    m = analysis.mapping
    scale = np.array([m.col_stride, m.row_stride])
    offset = np.array([m.col_offset, m.row_offset])
    for partial in analysis.partial_parcels:
        contour = np.round(partial.contour.reshape(-1, 2) * scale + offset).astype(np.int32)
        cv2.polylines(canvas, [contour], True, (160, 160, 160), 3)
        x, y = contour.min(axis=0)
        y1 = contour.max(axis=0)[1]
        text = f"partial ({'/'.join(partial.sides)})"
        place = (int(x), max(int(y) - 12, 30)) if y > 60 else (int(x), min(int(y1) + 40, canvas.shape[0] - 10))
        cv2.putText(canvas, text, place, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (160, 160, 160), 2)
    for index, observation in enumerate(analysis.parcels):
        parcel = observation.parcel
        contour = np.round(parcel.contour.reshape(-1, 2) * scale + offset).astype(np.int32)
        cv2.polylines(canvas, [contour], True, (255, 0, 255), 3)
        if parcel.highest_point_px is not None:
            row, column = parcel.highest_point_px
            center = tuple(np.round(np.array([column, row]) * scale + offset).astype(int))
            cv2.circle(canvas, center, 12, (255, 255, 255), -1)
            cv2.circle(canvas, center, 8, (0, 0, 255), -1)
        x, y = contour.min(axis=0)
        text = f"P{index}"
        if parcel.length_mm is not None:
            text += f" {parcel.length_mm:.0f}x{parcel.width_mm:.0f}x{parcel.max_height_mm:.0f}mm {parcel.volume_cm3:.0f}cm3"
        cv2.putText(canvas, text, (int(x), max(int(y) - 12, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 0, 255), 3)
    return canvas


def describe(analysis: FrameAnalysis):
    lines = [f"{len(analysis.parcels)} parcel(s), "
             + (f"{len(analysis.partial_parcels)} partial (cut off at the view edge), " if analysis.partial_parcels else "")
             + f"{len(analysis.unassigned_labels)} label(s) not on a parcel"]
    for index, observation in enumerate(analysis.parcels):
        p = observation.parcel
        hue = "none" if p.hue_deg is None else f"{p.hue_deg:.0f} deg"
        lines.append(
            f"  P{index}: {p.length_mm:.0f} x {p.width_mm:.0f} mm, height {p.max_height_mm:.0f} mm, "
            f"area {p.area_mm2 / 100:.0f} cm2, volume {p.volume_cm3:.0f} cm3, hue {hue}, "
            f"saturation {p.saturation:.0f} | barcodes {observation.barcodes or '-'} | {len(observation.labels)} label(s)"
        )
        for label in observation.labels:
            size = f"{label.length_mm:.0f} x {label.width_mm:.0f} mm" if label.length_mm is not None else f"{label.area_px} px"
            codes = ", ".join(b.text if b.decoded else f"<undecoded {b.kind}>" for b in label.barcodes) or "no barcode"
            lines.append(f"      [{label.boundary}] {size} | {codes}")
    return "\n".join(lines)


class ResultWriter:
    """Prints, appends one JSON line per frame and (optionally) saves an annotated image.

    With ``debug_dir`` it also prints every Zivid barcode result (decoded or unconfirmed) and writes
    ``*_candidates.jpg`` (numbered boxes) and ``*_candidates.json`` there.
    """

    def __init__(self, analyzer_factory, results_path: Path, image_dir: Path | None, debug_dir: Path | None = None,
                 catalog_path: Path | None = None, reset_catalog: bool = False, timings: StageTimings | None = None,
                 image_every: int = 1, recorder=None):
        self.analyzer_factory = analyzer_factory  # called on the first frame, when a zivid.Application exists
        self.analyzer = None
        self.recorder = recorder  # report_figures.StepRecorder or None
        self.results_path = results_path
        self.image_dir = image_dir
        self.image_every = image_every
        self.frame_count = 0
        self.debug_dir = debug_dir
        self.catalog_path = catalog_path
        self.catalog = None
        self.timings = timings or StageTimings()
        if catalog_path is not None:
            from parcel_catalog import ParcelCatalog

            self.catalog = (ParcelCatalog.load(catalog_path) if catalog_path.exists() and not reset_catalog
                            else ParcelCatalog())

    def __call__(self, frame, frame_path: Path):
        if self.analyzer is None:
            self.analyzer = self.analyzer_factory()
            self.analyzer.timings = self.timings
            self.analyzer.recorder = self.recorder
        if self.recorder is not None:
            self.recorder.begin(frame_path.stem, self.frame_count)
        with self.timings.measure("analysis"):
            analysis = self.analyzer.analyze(frame)
        record = {"file": str(frame_path), **analysis.to_dict()}
        self.write_record(frame_path, record, describe(analysis))
        image_dir = self.image_dir
        if image_dir is not None and self.save_image(self.frame_count - 1):
            image_dir.mkdir(parents=True, exist_ok=True)
            with self.timings.measure("write_annotation"):
                if not cv2.imwrite(str(image_dir / f"{frame_path.stem}_features.jpg"), draw_analysis(analysis)):
                    raise RuntimeError(f"Could not write annotation for {frame_path}")
        if self.debug_dir is not None:
            print("  barcode candidates:")
            print("\n".join("    " + line for line in self.analyzer.label_detector.explain_candidates().splitlines()),
                  flush=True)
            self.debug_dir.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(self.debug_dir / f"{frame_path.stem}_candidates.jpg"),
                               draw_candidates(analysis.bgr, analysis.barcode_candidates)):
                raise RuntimeError(f"Could not write barcode candidates for {frame_path}")
            (self.debug_dir / f"{frame_path.stem}_candidates.json").write_text(
                json.dumps(analysis.barcode_candidates, indent=1), encoding="utf-8")
        return analysis

    def save_image(self, index):
        """Annotated images are saved for frame 0 and then every ``image_every``-th frame (0-based index)."""
        return self.image_dir is not None and index % self.image_every == 0

    def write_record(self, frame_path, record, description):
        """One ordered writer owns feature records and catalog updates, also in worker mode."""
        self.frame_count += 1
        print(f"{frame_path.name}: {description}", flush=True)
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        with self.timings.measure("write_features"):
            with self.results_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
        if self.catalog is not None:
            with self.timings.measure("catalog_matching"):
                matches = self.catalog.add_frame(frame_path, record["parcels"])
            for index, (package, confidence, reason) in enumerate(matches):
                print(f"  P{index} -> {package}: {reason}" + ("" if confidence is None else f" [{confidence:.2f}]"),
                      flush=True)
            with self.timings.measure("save_catalog"):
                self.catalog.save(self.catalog_path)

    def write_saved(self, result):
        for name, values in result.timings.items():
            self.timings.samples.setdefault(name, []).extend(values)
        self.write_record(result.path, result.record, result.description)
        for suffix, data in result.images:
            folder = self.image_dir if suffix == "_features.jpg" else self.debug_dir
            if folder is None:
                raise RuntimeError(f"No output folder configured for {suffix}")
            folder.mkdir(parents=True, exist_ok=True)
            with self.timings.measure("write_encoded_image"):
                (folder / f"{result.path.stem}{suffix}").write_bytes(data)
        if self.debug_dir is not None:
            print("  barcode candidates:")
            print("\n".join("    " + line for line in result.explanation.splitlines()), flush=True)
            (self.debug_dir / f"{result.path.stem}_candidates.json").write_text(
                json.dumps(result.candidates, indent=1), encoding="utf-8")

    def close(self):
        """Release the analyzer's Zivid barcode detector (before the zivid.Application, where possible)."""
        if self.analyzer is not None:
            self.analyzer.release()


@dataclass
class SavedFrameResult:
    path: Path
    record: dict
    description: str
    images: list[tuple[str, bytes]]
    candidates: list
    explanation: str
    timings: dict[str, list[float]]


_saved_analyzer: FrameAnalyzer | None = None
_saved_images = False
_saved_debug = False


def _init_saved_worker(empty_conveyor, color_correction, images, debug, measured, detectors=None,
                       report_dir=None, report_every=1):
    """Keep SDK objects process-local and release the scanner before its Application at worker exit."""
    import zivid

    global _saved_analyzer, _saved_images, _saved_debug
    resources = ExitStack()
    try:
        resources.enter_context(zivid.Application())
        analyzer = make_analyzer(empty_conveyor, color_correction, detectors)
        resources.callback(analyzer.release)
        analyzer.timings = StageTimings(measured)
        if report_dir is not None:
            from report_figures import StepRecorder

            analyzer.recorder = StepRecorder(report_dir, report_every)
        _saved_analyzer, _saved_images, _saved_debug = analyzer, images, debug
        Finalize(None, resources.close, exitpriority=10)
    except BaseException:
        resources.close()
        raise


def _analyze_saved(path, save_image=True, index=0):
    import zivid

    if _saved_analyzer is None:
        raise RuntimeError("Saved-frame worker has not been initialised")
    analyzer = _saved_analyzer
    if analyzer.recorder is not None:
        analyzer.recorder.begin(Path(path).stem, index)
    timings = analyzer.timings
    timings.samples.clear()
    images = []
    with timings.measure("frame"):
        with timings.measure("load_zdf"):
            frame = zivid.Frame(path)
        with frame:
            with timings.measure("analysis"):
                analysis = analyzer.analyze(frame)
            for enabled, suffix, draw in [
                (_saved_images and save_image, "_features.jpg", lambda: draw_analysis(analysis)),
                (_saved_debug, "_candidates.jpg", lambda: draw_candidates(analysis.bgr, analysis.barcode_candidates)),
            ]:
                if enabled:
                    with timings.measure("encode_image"):
                        ok, encoded = cv2.imencode(".jpg", draw())
                        if not ok:
                            raise RuntimeError(f"Could not encode {suffix} for {path}")
                        images.append((suffix, encoded.tobytes()))
            record, description = {"file": str(path), **analysis.to_dict()}, describe(analysis)
            candidates = analysis.barcode_candidates if _saved_debug else []
            explanation = analyzer.label_detector.explain_candidates() if _saved_debug else ""
    return SavedFrameResult(path, record, description, images, candidates, explanation, timings.samples.copy())


def saved_frame_results(paths, workers, empty_conveyor, color_correction, images, debug, measured, image_every=1,
                        detectors=None, report_dir=None, report_every=1):
    """Bound submitted work to the worker count and yield results in the original file order."""
    paths = ((path, index % image_every == 0, index) for index, path in enumerate(paths))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_saved_worker,
        initargs=(empty_conveyor, color_correction, images, debug, measured, detectors, report_dir, report_every),
    ) as executor:
        pending = deque()
        try:
            for path, save_image, index in paths:
                pending.append(executor.submit(_analyze_saved, path, save_image, index))
                if len(pending) == workers:
                    break
            while pending:
                result = pending.popleft().result()
                item = next(paths, None)
                if item is not None:
                    pending.append(executor.submit(_analyze_saved, *item))
                yield result
        finally:
            for future in pending:
                future.cancel()


def parse_arguments(argv=None):
    parser = build_parser(__doc__, default_count=1)
    parser.add_argument("--input", nargs="+", type=Path,
                        help="Analyse saved .zdf files/folders instead of capturing (no camera needed)")
    parser.add_argument("--empty-conveyor", type=Path, required=True,
                        help=".zdf of the empty belt, or a folder (newest .zdf is used); required: it gives the "
                        "conveyor plane and masks the guards/rails")
    parser.add_argument("--results", type=Path,
                        help="JSON-lines output (default: features.jsonl in --output-dir)")
    parser.add_argument("--no-images", action="store_true", help="Do not save annotated *_features.jpg images")
    parser.add_argument("--image-every", type=int, default=1, metavar="N",
                        help="Save the annotated image of the 1st frame and then every Nth frame (default: 1, all)")
    parser.add_argument("--debug", action="store_true",
                        help="Explain every barcode candidate (printed, plus *_candidates.jpg/.json in --output-dir)")
    parser.add_argument("--catalog", type=Path,
                        help="Parcel catalog JSON: match every parcel against it and store new packages/sightings")
    parser.add_argument("--reset-catalog", action="store_true", help="Start --catalog empty instead of extending it")
    parser.add_argument("--speed", type=float, default=0.0,
                        help="Conveyor speed in mm/s for moving-belt color correction (default: 0, no correction)")
    parser.add_argument("--conveyor-transform", type=Path,
                        help="Camera-to-conveyor transform .yml from Zivid Studio; required when --speed is not 0")
    parser.add_argument("--timings", type=Path, help="Write optional stage timing statistics as JSON to this path")
    parser.add_argument("--workers", type=int, default=1,
                        help="Saved-frame worker processes (default: 1); try 2 if memory permits")
    parser.add_argument("--report-figures", type=Path, metavar="DIR",
                        help="Save every pipeline step as NN_<step>.png plus panel.png/.pdf in DIR/<frame>/ "
                        "(needs matplotlib)")
    parser.add_argument("--report-every", type=int, default=1, metavar="N",
                        help="With --report-figures: the 1st frame and then every Nth frame (default: 1, all)")
    add_detector_arguments(parser)
    args = validate_arguments(parser, parser.parse_args(argv))
    args.detectors = detector_options(parser, args)
    if args.report_every < 1:
        parser.error("--report-every must be at least 1")
    if args.report_figures is not None:
        import importlib.util

        if importlib.util.find_spec("matplotlib") is None:
            parser.error("--report-figures needs matplotlib: pip install -r requirements-yolo.txt")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.image_every < 1:
        parser.error("--image-every must be at least 1 (use --no-images to save none)")
    if args.workers != 1 and args.input is None:
        parser.error("--workers is only supported with --input")
    if args.speed and args.conveyor_transform is None:
        parser.error("--speed needs --conveyor-transform")
    if args.results is None:
        args.results = args.output_dir / "features.jsonl"
    return args


def zdf_paths(inputs):
    for path in inputs:
        if path.is_dir():
            yield from sorted(path.glob("*.zdf"))
        else:
            yield path


def make_analyzer(empty_conveyor: Path, color_correction: tuple | None = None,
                  detectors: DetectorOptions | None = None, diagnostics=None):
    """``color_correction`` is (speed mm/s, transform .yml path); needs a zivid.Application to load the .yml."""
    if color_correction is not None:
        from conveyor_color import load_transform

        speed, transform = color_correction
        color_correction = (speed, load_transform(transform))
        print(f"Moving-belt color correction at {speed:g} mm/s with {transform}", flush=True)
    import zivid

    with zivid.Frame(empty_conveyor) as empty_frame:
        analyzer = FrameAnalyzer.from_empty_conveyor(empty_frame, color_correction=color_correction,
                                                     detectors=detectors, diagnostics=diagnostics)
    print(f"Conveyor plane and background from {empty_conveyor}", flush=True)
    if detectors is not None and detectors.uses_yolo:
        print(f"Detectors: {detectors.describe()} (YOLO {Path(detectors.yolo.weights).name})", flush=True)
    return analyzer


def main(argv=None):
    args = parse_arguments(argv)
    timings = StageTimings(args.timings is not None)
    if args.empty_conveyor.is_dir():
        candidates = sorted(args.empty_conveyor.glob("*.zdf"), key=lambda path: path.stat().st_mtime)
        if candidates:
            args.empty_conveyor = candidates[-1]
    if not args.empty_conveyor.is_file():
        print(f"Empty-conveyor capture not found: {args.empty_conveyor}\n"
              "Capture it first with: python capture_sequence.py --count 1 --output-dir Empty-Conveyor",
              file=sys.stderr)
        return 1
    color_correction = None
    if args.speed:
        if not args.conveyor_transform.is_file():
            print(f"Conveyor transform not found: {args.conveyor_transform}", file=sys.stderr)
            return 1
        color_correction = (args.speed, args.conveyor_transform)
    recorder = None
    if args.report_figures is not None:
        from report_figures import StepRecorder

        recorder = StepRecorder(args.report_figures, args.report_every)
    writer = ResultWriter(lambda: make_analyzer(args.empty_conveyor, color_correction, args.detectors), args.results,
                          None if args.no_images else args.output_dir, args.output_dir if args.debug else None,
                          args.catalog, args.reset_catalog, timings=timings, image_every=args.image_every,
                          recorder=recorder)

    if args.input is None:
        try:
            code = run(args, on_frame=writer)  # capture_sequence owns the camera and the zivid.Application
        finally:
            writer.close()
    else:
        paths = list(zdf_paths(args.input))
        if not paths:
            print("No .zdf files found.", file=sys.stderr)
            return 1
        import zivid

        if args.workers > 1:
            try:
                with timings.measure("saved_frames_wall"):
                    for result in saved_frame_results(
                        paths, min(args.workers, len(paths)), args.empty_conveyor, color_correction,
                        not args.no_images, args.debug, args.timings is not None, args.image_every,
                        args.detectors, args.report_figures, args.report_every,
                    ):
                        writer.write_saved(result)
            finally:
                writer.close()
        else:
            with zivid.Application():
                try:
                    with timings.measure("saved_frames_wall"):
                        for path in paths:
                            with timings.measure("frame"):
                                with timings.measure("load_zdf"):
                                    frame = zivid.Frame(path)
                                with frame:
                                    writer(frame, path)
                finally:
                    writer.close()
        code = 0
    print(f"Features: {args.results.resolve()}", flush=True)
    if args.catalog is not None:
        catalog = writer.catalog
        if catalog is None:
            raise RuntimeError("Catalog path was supplied but no catalog was initialized")
        with timings.measure("catalog_exports"):
            catalog.write_outputs(args.catalog.parent, timings=timings)
        print(catalog.describe())
        print(f"Catalog: {args.catalog.resolve()}", flush=True)
    if args.timings is not None:
        timings.write(args.timings)
        print(f"Timings: {args.timings.resolve()}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
