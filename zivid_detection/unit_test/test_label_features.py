"""Camera-independent checks for label/barcode detection and feature extraction."""

from dataclasses import replace
import json
from pathlib import Path
import unittest

import cv2
import numpy as np
import zxingcpp

from barcode_scanner import BarcodeObservation, BarcodeScannerError
from label_features import (
    ConveyorPlane,
    DetectorConfig,
    LabelDetector,
    hash_distance,
    label_similarity,
)
from pipeline_diagnostics import DiagnosticTrace
from yolo_detector import YoloDetection

PIXEL_PITCH_MM = 0.5
BELT_Z_MM = 1000.0
PARCEL_HEIGHT_MM = 50.0
STANDSTILL_DIR = Path(__file__).resolve().parents[2] / "data" / "zivid" / "raw" / "Test-Captures-SpeedTest-Standstill"
EMPTY_DIR = Path(__file__).resolve().parents[2] / "data" / "zivid" / "raw" / "Test-Captures-EmptyConveyor-RGB"
BELT_PLANE = ConveyorPlane.from_normal([0, 0, -1], [0, 0, BELT_Z_MM])  # the synthetic belt, camera looking down +Z
SCENE_CENTER = (675, 520)
STICKER_SHAPE = (200, 300)


def barcode_bars(text, scale=2, height=60):
    bars = np.array(zxingcpp.create_barcode(text, zxingcpp.BarcodeFormat.Code128).to_image(scale=scale, add_quiet_zones=False))
    return cv2.resize(bars, (bars.shape[1], height), interpolation=cv2.INTER_NEAREST)


def _rotation(content_shape, angle):
    rotation = cv2.getRotationMatrix2D((content_shape[1] / 2, content_shape[0] / 2), angle, 1.0)
    rotation[:, 2] += np.array(SCENE_CENTER) - np.array([content_shape[1] / 2, content_shape[0] / 2])
    return rotation


def _bars_origin(bars, label):
    """Top-left corner of the bars in the (unrotated) content pasted into the scene."""
    return (STICKER_SHAPE[0] - 25 - bars.shape[0], (STICKER_SHAPE[1] - bars.shape[1]) // 2) if label else (0, 0)


def code_observation(text="PKG-12345", label=True, angle=6.0, margin=10, decoded=True):
    """What the Zivid SDK reports for the code of ``synthetic_scene``: an axis-aligned box around the bars."""
    bars = barcode_bars(text)
    y, x = _bars_origin(bars, label)
    content_shape = STICKER_SHAPE if label else bars.shape
    corners = np.array([[x, y], [x + bars.shape[1], y], [x + bars.shape[1], y + bars.shape[0]], [x, y + bars.shape[0]]],
                       np.float64)
    rotation = _rotation(content_shape, angle)
    points = corners @ rotation[:, :2].T + rotation[:, 2]
    x0, y0 = np.floor(points.min(axis=0)) - margin
    x1, y1 = np.ceil(points.max(axis=0)) + margin
    box = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
    # SDK read direction: the code reads left to right before the counter-clockwise (as displayed) rotation.
    direction = (float(np.cos(np.radians(angle))), float(-np.sin(np.radians(angle))))
    return (BarcodeObservation("1d", box, text, "Code128", box, direction) if decoded
            else BarcodeObservation("1d", box))


def rotated_180(observation, image_shape):
    x, y, width, height = observation.box_px
    box = (image_shape[1] - x - width, image_shape[0] - y - height, width, height)
    direction = None if observation.direction is None else tuple(-v for v in observation.direction)
    return BarcodeObservation(observation.kind, box, observation.text, observation.format, box, direction)


def synthetic_scene(text="PKG-12345", label=True, angle=6.0):
    """Dark belt, grey parcel and (optionally) a white paper label with a Code128 code and text lines.

    Returns the 2D image and a by2x2-subsampled point cloud of a flat belt with the parcel top 50 mm higher.
    """
    rng = np.random.default_rng(1)
    height, width = 1000, 1300
    image = np.full((height, width, 3), 55, np.uint8)
    parcel = (slice(250, 800), slice(350, 1000))
    image[parcel] = (150, 160, 165)

    bars = barcode_bars(text)
    if label:
        sticker = np.full((*STICKER_SHAPE, 3), 238, np.uint8)
        y, x = _bars_origin(bars, label)
        sticker[y:y + bars.shape[0], x:x + bars.shape[1]][bars < 128] = 0
        for row in range(30, 80, 16):
            cv2.putText(sticker, "Ship to: 59269 Beckum", (20, row), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1)
        content, mask = sticker, np.full(sticker.shape[:2], 255, np.uint8)
    else:
        content = np.zeros((*bars.shape, 3), np.uint8)
        mask = np.where(bars < 128, 255, 0).astype(np.uint8)
    rotation = _rotation(content.shape, angle)
    warped = cv2.warpAffine(content, rotation, (width, height), flags=cv2.INTER_LINEAR)
    warped_mask = cv2.warpAffine(mask, rotation, (width, height), flags=cv2.INTER_LINEAR) > 127
    image[warped_mask] = warped[warped_mask]
    image = np.clip(image.astype(np.int16) + rng.integers(-4, 5, image.shape), 0, 255).astype(np.uint8)

    rows, cols = np.mgrid[0:height // 2, 0:width // 2]
    x_px, y_px = cols * 2 + 0.5, rows * 2 + 0.5
    z = np.full(x_px.shape, BELT_Z_MM, np.float32)
    on_parcel = (y_px >= 250) & (y_px < 800) & (x_px >= 350) & (x_px < 1000)
    z[on_parcel] -= PARCEL_HEIGHT_MM
    xyz = np.dstack([(x_px - width / 2) * PIXEL_PITCH_MM, (y_px - height / 2) * PIXEL_PITCH_MM, z]).astype(np.float32)
    xyz[::37, ::41] = np.nan  # missing points must not break the measurement
    return image, xyz


class SyntheticLabelTests(unittest.TestCase):
    def test_label_surface_height_threshold_is_two_mm(self):
        self.assertEqual(DetectorConfig().min_surface_height_mm, 2.0)

    def detect(self, image, xyz, observations=(), detector=None):
        return (detector or LabelDetector()).detect(image, list(observations), xyz=xyz, plane=BELT_PLANE)

    def test_paper_label_is_found_decoded_and_measured_in_mm(self):
        labels = self.detect(*synthetic_scene(), [code_observation()])
        self.assertEqual(len(labels), 1)
        label = labels[0]
        self.assertEqual(label.boundary, "paper_region")
        self.assertEqual(label.texts, ["PKG-12345"])
        self.assertAlmostEqual(label.length_mm, 300 * PIXEL_PITCH_MM, delta=6)
        self.assertAlmostEqual(label.width_mm, 200 * PIXEL_PITCH_MM, delta=6)
        self.assertAlmostEqual(label.area_mm2, 150 * 100, delta=1500)
        self.assertAlmostEqual(BELT_PLANE.heights(label.center_xyz_mm), PARCEL_HEIGHT_MM, delta=2)
        self.assertAlmostEqual(abs(label.orientation_deg), 6.0, delta=2)
        barcode = label.barcodes[0]
        self.assertEqual(barcode.format, "Code128")
        self.assertEqual(barcode.geometry, "refined")
        self.assertEqual(barcode.sdk_box_px, code_observation().box_px)
        bars_length_px = barcode_bars("PKG-12345").shape[1]
        self.assertAlmostEqual(barcode.length_mm, bars_length_px * PIXEL_PITCH_MM, delta=0.15 * bars_length_px * PIXEL_PITCH_MM)
        self.assertEqual(barcode.to_dict()["source"], "zivid")

    def test_precomputed_heights_and_finite_mask_preserve_label_geometry(self):
        image, xyz = synthetic_scene()
        plane = BELT_PLANE
        plain = LabelDetector().detect(image, [code_observation()], xyz=xyz, plane=plane)
        shared = LabelDetector().detect(image, [code_observation()], xyz=xyz, plane=plane,
                                        heights=plane.heights(xyz), finite=np.all(np.isfinite(xyz), axis=2))
        self.assertEqual([label.to_dict() for label in plain], [label.to_dict() for label in shared])
        for a, b in zip(plain, shared):
            np.testing.assert_array_equal(a.mask, b.mask)
            np.testing.assert_array_equal(a.corners_px, b.corners_px)

    def test_label_trace_preserves_results_and_explains_edge_search(self):
        image, xyz = synthetic_scene()
        expected = self.detect(image, xyz, [code_observation()])
        trace = DiagnosticTrace(["labels"])
        detector = LabelDetector()
        detector.diagnostics = trace

        actual = self.detect(image, xyz, [code_observation()], detector)

        self.assertEqual([label.to_dict() for label in actual], [label.to_dict() for label in expected])
        stages = {event["stage"] for event in trace.events}
        self.assertTrue({"print_suppression", "ink_mask", "barcode_seeded_edge_search",
                         "label_3d_measurement"}.issubset(stages))
        edge = next(event for event in trace.events if event["stage"] == "barcode_seeded_edge_search")
        self.assertEqual(edge["status"], "completed")
        self.assertEqual(set(edge["details"]["edge_distances"]), {"after_v", "before_v", "after_u", "before_u"})

    def test_prepared_paper_growth_preserves_each_tolerance_result(self):
        image, _ = synthetic_scene()
        paper = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        seed = np.ones((8, 8), bool)
        detector = LabelDetector()
        prepared = detector._paper_growth_data(paper, seed, (600, 450))
        self.assertIsNotNone(prepared)
        for tolerance in detector.config.text_grow_tolerances:
            plain = detector._grow_paper(paper, seed, (600, 450), 0, tolerance=tolerance)
            shared = detector._grow_paper(paper, seed, (600, 450), 0, tolerance=tolerance, prepared=prepared)
            np.testing.assert_array_equal(plain, shared)

    def test_rotated_code_keeps_its_angle_and_length_from_the_axis_aligned_sdk_box(self):
        labels = self.detect(*synthetic_scene(angle=30.0), [code_observation(angle=30.0)])
        self.assertEqual(len(labels), 1)
        barcode = labels[0].barcodes[0]
        self.assertEqual(barcode.geometry, "refined")
        self.assertAlmostEqual(abs(barcode.to_dict()["angle_deg"]) % 180, 30.0, delta=2)
        self.assertAlmostEqual(barcode.to_dict()["read_angle_deg"], 330.0, delta=0.1)  # SDK direction, kept in full
        self.assertAlmostEqual(abs(labels[0].orientation_deg), 30.0, delta=2)
        bars_length_px = barcode_bars("PKG-12345").shape[1]
        self.assertAlmostEqual(barcode.length_mm, bars_length_px * PIXEL_PITCH_MM, delta=0.15 * bars_length_px * PIXEL_PITCH_MM)

    def test_sdk_read_direction_sets_the_bar_angle_without_the_gradient_coherence_check(self):
        image, xyz = synthetic_scene(angle=30.0)
        with_direction = code_observation(angle=30.0)
        without_direction = replace(with_direction, direction=None)
        strict = DetectorConfig(refine_min_coherence=1.01)  # no gradient-estimated angle can pass
        for observation, geometry in ((with_direction, "refined"), (without_direction, "sdk_box")):
            labels = self.detect(image, xyz, [observation], LabelDetector(strict))
            self.assertEqual(labels[0].barcodes[0].geometry, geometry)
        refined = self.detect(image, xyz, [with_direction], LabelDetector(strict))[0].barcodes[0]
        self.assertAlmostEqual(abs(refined.to_dict()["angle_deg"]) % 180, 30.0, delta=1)

    def test_code_printed_directly_on_parcel_is_not_reported_as_paper_label(self):
        labels = self.detect(*synthetic_scene(label=False), [code_observation(label=False)])
        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0].boundary, "barcode_only")
        self.assertEqual(labels[0].texts, ["PKG-12345"])

    def test_parcel_edges_and_text_without_codes_give_no_labels(self):
        image, xyz = synthetic_scene(label=False)
        image[:, :] = 55
        image[250:800, 350:1000] = (150, 160, 165)
        for row in range(300, 700, 30):
            cv2.putText(image, "FRAGILE  THIS SIDE UP  0123456789", (380, row), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
        self.assertEqual(self.detect(image, xyz), [])
        # An undecoded SDK candidate on the printed text may be a false detection: it must not create a label.
        detector = LabelDetector()
        self.assertEqual(self.detect(image, xyz, [BarcodeObservation("1d", (380, 330, 400, 60))], detector), [])
        self.assertIn("not inside a found label", detector.candidates[0]["status"])

    def test_crumpled_label_without_straight_edges_is_grown_from_the_code(self):
        image, xyz = synthetic_scene()
        h, w = image.shape[:2]
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        near_label = cv2.GaussianBlur(((xs > 480) & (xs < 870) & (ys > 380) & (ys < 660)).astype(np.float32), (0, 0), 15)
        image = cv2.remap(image, xs + near_label * 8 * np.sin(ys / 23), ys + near_label * 8 * np.sin(xs / 29),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        labels = self.detect(image, xyz, [code_observation(margin=20)])
        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0].boundary, "paper_region")
        self.assertEqual(labels[0].texts, ["PKG-12345"])
        self.assertAlmostEqual(labels[0].length_mm, 150, delta=12)
        self.assertAlmostEqual(labels[0].width_mm, 100, delta=12)

    def test_label_without_barcode_on_dark_parcel_is_found_and_measured(self):
        image, xyz = synthetic_scene(label=False)
        image[250:800, 350:1000] = (40, 40, 45)  # black bag
        image[440:600, 560:800] = 225  # 120 x 80 mm white label with handwritten/printed text only
        for row in range(475, 590, 28):
            cv2.putText(image, "Ship to: Beckum", (575, row), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
        labels = self.detect(image, xyz)
        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0].barcodes, [])
        self.assertAlmostEqual(labels[0].length_mm, 120, delta=8)
        self.assertAlmostEqual(labels[0].width_mm, 80, delta=8)
        self.assertGreater(labels[0].paper_lab[0], 200)

    def test_small_printed_parcel_on_the_belt_is_not_a_label(self):
        image, xyz = synthetic_scene(label=False)
        image[250:800, 350:1000] = 55  # no parcel there, only belt ...
        xyz[..., 2] = BELT_Z_MM
        image[440:600, 560:800] = 225  # ... and a small white parcel with text, 30 mm high
        xyz[220:300, 280:400, 2] -= 30
        for row in range(475, 590, 28):
            cv2.putText(image, "Ship to: Beckum", (575, row), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
        self.assertEqual(self.detect(image, xyz), [])

    def test_two_dimensional_code_on_label_is_decoded(self):
        image, xyz = synthetic_scene()
        qr = np.array(zxingcpp.create_barcode("PARCEL-QR-7", zxingcpp.BarcodeFormat.QRCode).to_image(scale=2, add_quiet_zones=False))
        image[425:425 + qr.shape[0], 720:720 + qr.shape[1]] = np.where(qr[..., None] < 128, 0, 238)
        qr_observation = BarcodeObservation("2d", (716, 421, qr.shape[1] + 8, qr.shape[0] + 8), "PARCEL-QR-7", "QRCode")
        labels = self.detect(image, xyz, [code_observation(), qr_observation])
        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0].texts, ["PARCEL-QR-7", "PKG-12345"])
        qr_code = next(barcode for barcode in labels[0].barcodes if barcode.kind == "2d")
        self.assertEqual((qr_code.format, qr_code.geometry), ("QRCode", "refined"))
        np.testing.assert_allclose(qr_code.center_px, [720 + qr.shape[1] / 2, 425 + qr.shape[0] / 2], atol=3)

    def test_undecoded_candidate_joins_the_label_it_lies_on(self):
        image, xyz = synthetic_scene()
        detector = LabelDetector()
        labels = self.detect(image, xyz, [code_observation(), code_observation(decoded=False, margin=12)], detector)
        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0].texts, ["PKG-12345"])
        self.assertEqual([barcode.decoded for barcode in labels[0].barcodes], [True, False])
        self.assertEqual([record.get("label") for record in detector.candidates], [0, 0])

    def test_code_split_by_a_crease_is_measured_and_explained(self):
        image, xyz = synthetic_scene(label=False)
        angle = np.radians(6.0)
        center, along_bars = np.array(SCENE_CENTER), np.array([np.sin(angle), np.cos(angle)])
        cv2.line(image, tuple((center - 50 * along_bars).astype(int)), tuple((center + 50 * along_bars).astype(int)),
                 (150, 160, 165), 14)
        detector = LabelDetector()
        labels = self.detect(image, xyz, [code_observation(label=False)], detector)
        self.assertEqual([len(label.barcodes) for label in labels], [1])
        self.assertAlmostEqual(labels[0].barcodes[0].length_mm, barcode_bars("PKG-12345").shape[1] * PIXEL_PITCH_MM,
                               delta=15)
        kept = detector.candidates[labels[0].barcodes[0].candidate_id]
        self.assertEqual((kept["label"], kept["source"], kept["geometry"]), (0, "zivid", "refined"))
        self.assertIn("length_px", kept["metrics"])
        self.assertIn(f"#{kept['id']} zivid 1d", detector.explain_candidates())


def yolo_box(cls, x0, y0, x1, y1, confidence=0.9):
    return YoloDetection(cls, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32), confidence)


class YoloModeTests(unittest.TestCase):
    def test_hybrid_retains_sdk_only_decodes_and_deduplicates_spatial_boxes(self):
        from unittest.mock import Mock

        image, _ = synthetic_scene()
        observation = code_observation()
        outside = BarcodeObservation("1d", (880, 700, 80, 40), observation.text, "Code128")
        detector = LabelDetector(barcode_detector="hybrid", label_detector="yolo")
        x, y, width, height = observation.box_px
        box = yolo_box("barcode", x, y, x + width, y + height)
        detector.scanner = Mock()
        detector.scanner.skipped_outside_regions = 0
        labels = detector.detect(image, [observation, outside],
                                 yolo_barcodes=[box, box, yolo_box("barcode", 400, 300, 480, 340)])
        codes = [code for label in labels for code in label.barcodes]
        self.assertEqual(len(codes), 3)
        self.assertEqual(sum(code.decoded for code in codes), 2)
        self.assertEqual(detector.summary["sdk_only"], 1)
        self.assertEqual(detector.summary["decoded"], 1)
        self.assertEqual(detector.summary["missed_by_sdk"], 1)
        self.assertEqual(next(code for code in codes if code.source == "yolo").text, None)
        self.assertEqual(sum(row.get("source") == "zivid+yolo" for row in detector.candidates), 1)

    def test_hybrid_does_not_restrict_full_frame_sdk_scan(self):
        from unittest.mock import Mock, patch

        detector = LabelDetector(barcode_detector="hybrid")
        detector.scanner = Mock()
        detector.scanner.scan.return_value = []
        image = np.zeros((10, 10, 3), np.uint8)
        with patch("label_features.require_frame_2d", return_value="frame2d"), \
                patch.object(detector, "detect", return_value=[]):
            detector.detect_frame(Mock(), xyz=np.zeros((5, 5, 3)), bgr=image)
        detector.scanner.scan.assert_called_once_with("frame2d")

    def test_guided_mode_reports_decoded_undecoded_and_missed_yolo_boxes(self):
        image, xyz = synthetic_scene()
        undecoded = BarcodeObservation("1d", (400, 300, 80, 30))
        x, y, width, height = code_observation().box_px
        boxes = [yolo_box("barcode", x, y, x + width, y + height),
                 yolo_box("barcode", 395, 295, 485, 335, 0.6), yolo_box("barcode", 850, 650, 920, 690, 0.4)]
        detector = LabelDetector(barcode_detector="yolo-guided")
        labels = detector.detect(image, [code_observation(), undecoded], xyz=xyz, plane=BELT_PLANE,
                                 yolo_barcodes=boxes)
        codes = [barcode for label in labels for barcode in label.barcodes]
        self.assertEqual(sorted((b.source, b.guided_status) for b in codes),
                         [("yolo", "missed_by_sdk"), ("yolo", "sdk_candidate_not_decoded"), ("zivid+yolo", "decoded")])
        self.assertEqual(next(b for b in codes if b.decoded).to_dict()["yolo_confidence"], 0.9)
        self.assertEqual({k: detector.summary[k] for k in ("yolo_barcodes", "decoded", "sdk_candidate_not_decoded",
                                                           "missed_by_sdk")},
                         {"yolo_barcodes": 3, "decoded": 1, "sdk_candidate_not_decoded": 1, "missed_by_sdk": 1})

    def test_yolo_labels_collect_the_codes_inside_and_codes_outside_get_a_barcode_only_label(self):
        image, xyz = synthetic_scene()
        outside = BarcodeObservation("1d", (880, 700, 80, 40), "OUTSIDE", "Code128")
        detector = LabelDetector(label_detector="yolo")
        labels = detector.detect(image, [code_observation(), outside], xyz=xyz, plane=BELT_PLANE,
                                 yolo_labels=[yolo_box("label", 515, 400, 835, 640, 0.95),
                                              yolo_box("label", 400, 270, 500, 330, 0.5)])
        self.assertEqual([(label.boundary, label.texts) for label in labels],
                         [("yolo", ["PKG-12345"]), ("yolo", []), ("barcode_only", ["OUTSIDE"])])
        self.assertEqual(labels[0].to_dict()["yolo_confidence"], 0.95)
        self.assertAlmostEqual(BELT_PLANE.heights(labels[0].center_xyz_mm), PARCEL_HEIGHT_MM, delta=2)

    def test_default_mode_records_carry_no_yolo_fields(self):
        image, xyz = synthetic_scene()
        labels = LabelDetector().detect(image, [code_observation()], xyz=xyz, plane=BELT_PLANE,
                                        yolo_barcodes=[yolo_box("barcode", 0, 0, 50, 50)])
        record = labels[0].to_dict()
        self.assertNotIn("yolo_confidence", record)
        self.assertEqual(labels[0].barcodes[0].to_dict()["source"], "zivid")
        self.assertNotIn("guided_status", labels[0].barcodes[0].to_dict())


class SimilarityTests(unittest.TestCase):
    def test_label_hash_matches_the_same_label_seen_upside_down(self):
        image, _ = synthetic_scene()
        upright = LabelDetector().detect(image, [code_observation()])[0]
        upside_down = LabelDetector().detect(cv2.rotate(image, cv2.ROTATE_180),
                                             [rotated_180(code_observation(), image.shape)])[0]
        other = LabelDetector().detect(synthetic_scene(text="ZX-1")[0], [code_observation(text="ZX-1")])[0]
        self.assertLessEqual(hash_distance(upright, upside_down), 6)
        self.assertLessEqual(hash_distance(upside_down, upright), 6)
        self.assertGreater(hash_distance(upright, other), hash_distance(upright, upside_down))

    def test_decoded_values_decide_similarity_and_size_is_used_otherwise(self):
        image, xyz = synthetic_scene()
        label = LabelDetector().detect(image, [code_observation()], xyz=xyz, plane=BELT_PLANE)[0]
        other_image, other_xyz = synthetic_scene(text="PKG-99999")
        other = LabelDetector().detect(other_image, [code_observation(text="PKG-99999")], xyz=other_xyz, plane=BELT_PLANE)[0]
        self.assertEqual(label_similarity(label, label), 1.0)
        self.assertEqual(label_similarity(label, other), 0.0)
        other.barcodes = []
        self.assertGreater(label_similarity(label, other), 0.5)
        other.length_mm += 60
        self.assertLess(label_similarity(label, other), label_similarity(label, label) - 0.3)


class ConveyorPlaneTests(unittest.TestCase):
    def test_teammate_calibration_with_flipped_normal_gives_positive_heights(self):
        class CalibratedFrame:
            rotationMatrix = np.diag([1.0, 1.0, 1.0])  # belt normal +Z, i.e. pointing away from the camera
            centroid = np.array([0.0, 0.0, 1000.0])

        plane = ConveyorPlane.from_calibrated_frame(CalibratedFrame)
        self.assertAlmostEqual(float(plane.heights(np.array([10.0, 5.0, 950.0]))), 50.0)
        np.testing.assert_allclose(plane.rotation @ plane.rotation.T, np.eye(3), atol=1e-9)


EXPECTED_CODES = Path(__file__).resolve().parents[2] / "data" / "zivid" / "fixtures" / "expected-barcodes.json"


@unittest.skipUnless(STANDSTILL_DIR.is_dir() and any(EMPTY_DIR.glob("*.zdf")) and EXPECTED_CODES.is_file(),
                     "standstill recordings or local barcode expectations not available")
class LicensedCaptureTests(unittest.TestCase):
    """Real recordings through the Zivid barcode API; skipped without the recordings or the barcode license."""

    def test_standstill_codes_are_decoded_by_the_zivid_sdk(self):
        import zivid

        app = zivid.Application()
        detector = LabelDetector()
        with zivid.Frame(next(EMPTY_DIR.glob("*.zdf"))) as empty:
            plane = ConveyorPlane.fit_empty_belt(empty.point_cloud().copy_data("xyz"))
        try:
            for prefix, expected in json.loads(EXPECTED_CODES.read_text(encoding="utf-8")).items():
                capture = next(STANDSTILL_DIR.glob(f"{prefix}*.zdf"), None)
                if capture is None:
                    continue
                with self.subTest(capture=capture.name), zivid.Frame(capture) as frame:
                    xyz = frame.point_cloud().copy_data("xyz")
                    try:
                        labels = detector.detect_frame(frame, plane=plane, xyz=xyz)
                    except BarcodeScannerError as error:
                        if "license" in str(error).lower():
                            self.skipTest(f"Zivid barcode license not available: {error}")
                        raise
                    codes = [barcode for label in labels for barcode in label.barcodes if barcode.decoded]
                    self.assertEqual(sorted({code.text for code in codes}), expected)
                    self.assertTrue(all(record["source"] == "zivid" for record in detector.candidates))
                    self.assertTrue(all(label.length_mm is not None for label in labels if label.barcodes))
        finally:
            detector.release()
            app.release()


if __name__ == "__main__":
    unittest.main()
