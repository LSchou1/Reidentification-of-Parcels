"""Checks for parcel segmentation/features and the capture + analysis pipeline: python -m pytest -q."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

import _feature_path
from capture_sequence import capture_loop, parse_arguments as capture_arguments
from conveyor_color import corrected_cloud_bgr, project, resample_colors, sample_bilinear
from label_features import ConveyorPlane, PixelMapping
from pipeline_diagnostics import DiagnosticTrace
from yolo_detector import DetectorOptions
from parcel_features import Parcel, ParcelConfig, background_mask, empty_belt_mismatch, extract_parcels
from parcel_pipeline import (FrameAnalysis, FrameAnalyzer, ParcelObservation, ResultWriter, StageTimings, _init_saved_worker, assign_labels, main,
                             parse_arguments, saved_frame_results)

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "zivid" / "fixtures" / "Standstill-Capture-Baseline"
EMPTY_DIR = Path(__file__).resolve().parents[2] / "data" / "zivid" / "raw" / "Test-Captures-EmptyConveyor-RGB"


def scene(boxes, shape=(300, 400), distance=1000.0):
    """Belt 1 m below the camera, 1 mm per point; boxes = (row, col, rows, cols, height_mm)."""
    rows, cols = np.mgrid[: shape[0], : shape[1]].astype(np.float32)
    heights = np.zeros(shape, np.float32)
    for row, col, n_rows, n_cols, height in boxes:
        heights[row : row + n_rows, col : col + n_cols] = height
    xyz = np.dstack([cols, rows, distance - heights]).astype(np.float32)
    plane = ConveyorPlane.from_normal([0, 0, -1], [0, 0, distance])
    return xyz, plane


class ParcelFeatureTests(unittest.TestCase):
    def test_empty_belt_fit_ignores_guards_and_rejects_a_busy_scene(self):
        xyz, _ = scene([(0, 0, 300, 25, 80.0), (0, 375, 300, 25, 80.0)])  # raised side guards
        rows, cols = np.mgrid[:300, :400].astype(np.float32)
        xyz[..., 2] += 0.05 * cols + 0.02 * rows  # tilted belt
        xyz[::17, ::19] = np.nan
        plane = ConveyorPlane.fit_empty_belt(xyz)
        heights = plane.heights(xyz)
        np.testing.assert_allclose(heights[5:295, 40:360][np.isfinite(heights[5:295, 40:360])], 0, atol=0.01)
        self.assertAlmostEqual(float(np.nanmedian(heights[:, :20])), 80 / np.sqrt(1 + 0.05**2 + 0.02**2), delta=0.5)
        busy, _ = scene([(0, 0, 300, 130, 60.0), (0, 130, 300, 130, 30.0), (0, 260, 300, 100, 90.0)])
        with self.assertRaisesRegex(ValueError, "empty-belt capture"):
            ConveyorPlane.fit_empty_belt(busy)

    def test_frame_that_does_not_fit_the_empty_belt_is_rejected(self):
        empty, plane = scene([(0, 0, 300, 20, 70.0)])
        analyzer = FrameAnalyzer(plane, background_mask(empty, plane), label_detector=MagicMock())
        self.assertIsNone(empty_belt_mismatch(plane.heights(scene([(50, 50, 80, 80, 40.0)])[0]), empty.shape[:2]))
        moved, _ = scene([], distance=1030.0)  # camera 30 mm further away: the belt is below the empty-belt plane
        self.assertIn("below the empty-belt plane", empty_belt_mismatch(plane.heights(moved), empty.shape[:2]))
        self.assertIn("point cloud is", empty_belt_mismatch(plane.heights(moved[:200]), empty.shape[:2]))
        frame = MagicMock()
        frame.point_cloud.return_value.copy_data.return_value = moved
        with patch.object(analyzer, "_cloud_bgr", return_value=(np.zeros((300, 400, 3), np.uint8), None, None)), \
                self.assertRaisesRegex(RuntimeError, "does not match this camera placement"):
            analyzer.analyze(frame)

    def test_only_top_and_bottom_cut_offs_make_a_parcel_partial(self):
        xyz, plane = scene([(100, 0, 80, 100, 50.0), (100, 300, 80, 100, 50.0), (0, 150, 60, 100, 40.0),
                            (220, 0, 80, 100, 30.0)])  # left, right, top, bottom+left
        partial = []
        parcels = extract_parcels(xyz, plane, partial=partial)
        self.assertEqual(sorted(round(p.center_px[0]) for p in parcels), [50, 350])
        self.assertEqual(sorted(sorted(p.sides) for p in partial), [["bottom", "left"], ["top"]])

    def test_visible_vertical_side_does_not_enlarge_top_view(self):
        for cell in (1.0, 2.0, 4.0):
            for side_pixels in (0, 30):
                with self.subTest(cell=cell, side_pixels=side_pixels):
                    xyz, plane = scene([(60, 70, 80, 120, 160.0)])
                    # Extra image columns sample the vertical face at the same belt X.
                    if side_pixels:
                        side = xyz[60:140, 190:190 + side_pixels]
                        side[..., 0] = 189
                        side[..., 2] = np.linspace(845, 995, side_pixels)
                    parcel, = extract_parcels(xyz, plane, ParcelConfig(top_view_mm=cell))
                    self.assertEqual(cv2.boundingRect(parcel.contour)[2], 120 + side_pixels)
                    self.assertEqual(parcel.to_dict()["dimensions_mm"], [160.0, 120.0, 80.0])
                    self.assertEqual(parcel.volume_cm3, 1536.0)

    def test_volume_uses_filled_footprint_and_excludes_missing_corner(self):
        xyz, plane = scene([(60, 70, 80, 120, 50.0)])
        xyz[60:100, 70:110, 2] = 1000.0
        xyz[110:120, 140:150] = np.nan
        parcel, = extract_parcels(xyz, plane)
        self.assertEqual(parcel.area_mm2, 120 * 80 - 40 * 40)
        self.assertEqual(parcel.volume_cm3, 400.0)

    def test_frame_uses_top_view_geometry_and_yolo_boxes(self):
        from datetime import datetime
        from label_features import LabelDetector
        from features.sticker_size import sticker_size
        from yolo_detector import YoloDetection

        xyz, plane = scene([(60, 65, 110, 150, 40.0)])
        xyz[80, 85, 2] = 880  # One tall point changes the maximum, not the median.
        bgr = np.full((300, 400, 3), (10, 30, 120), np.uint8)
        parcel_box = np.float32([[40, 50], [230, 50], [230, 180], [40, 180]])
        label_box = np.float32([[100, 90], [160, 90], [160, 130], [100, 130]])
        barcode_box = np.float32([[140, 99], [151, 99], [151, 119], [140, 119]])
        cv2.fillConvexPoly(bgr, label_box.astype(int), (220, 220, 220))
        cv2.fillConvexPoly(bgr, barcode_box.astype(int), (0, 0, 0))
        frame = MagicMock()
        frame.info.time_stamp = datetime(2026, 12, 17)
        frame.point_cloud.return_value.copy_data.return_value = xyz
        detector = LabelDetector(label_detector="yolo", barcode_detector="yolo")
        analyzer = FrameAnalyzer(plane, label_detector=detector, detectors=DetectorOptions("yolo", "yolo", "yolo"))
        analyzer.yolo = MagicMock()
        analyzer.yolo.detect.return_value = [
            YoloDetection("parcel", parcel_box, 0.9), YoloDetection("label", label_box, 0.9),
            YoloDetection("barcode", barcode_box, 0.9)]
        intrinsics = SimpleNamespace(camera_matrix=SimpleNamespace(fx=1000, fy=1000))
        with patch.object(sticker_size, "estimate_intrinsics", return_value=intrinsics), \
                patch("label_features.require_frame_2d"), patch("parcel_pipeline.frame_bgr", return_value=bgr), \
                patch.object(analyzer, "_cloud_bgr", return_value=(bgr, None, None)):
            observation = analyzer.analyze(frame).parcels[0]

        record = observation.to_dict()
        expected_volume = 150 * 110 * 40 / 1000
        self.assertAlmostEqual(record["volume_cm3"], expected_volume, delta=0.05)
        self.assertEqual(observation.parcel.max_height_mm, 120.0)
        self.assertEqual(record["dimensions_mm"], [150.0, 120.0, 110.0])
        self.assertEqual(set(record), {
            "timestamp", "barcodes", "dimensions_mm",
            "volume_cm3", "color_lab", "image_bbox_px", "labels",
        })
        np.testing.assert_array_equal(record["color_lab"], cv2.cvtColor(bgr[:1, :1], cv2.COLOR_BGR2LAB)[0, 0])
        label = record["labels"][0]
        self.assertEqual((label["length_mm"], label["width_mm"]), (57.6, 38.4))
        self.assertNotIn("ink_ratio", label)
        np.testing.assert_array_equal(label["paper_lab"], cv2.cvtColor(bgr[91:92, 101:102], cv2.COLOR_BGR2LAB)[0, 0])
        self.assertNotIn("dhash", label)
        self.assertNotIn("orientation_deg", label)
        self.assertNotIn("center_px", label)
        self.assertNotIn("area_px", label)
        np.testing.assert_allclose(label["on_parcel"]["center_uv"], [90 / 190, 60 / 130])
        barcode = label["barcodes"][0]
        self.assertEqual(barcode["on_parcel"]["angle_deg"], -90.0)
        self.assertEqual(barcode["length_mm"], 19.2)
        self.assertNotIn("angle_deg", barcode)
        self.assertNotIn("read_angle_deg", barcode)
        self.assertNotIn("center_px", barcode)

    def test_studio_transform_and_motion_correction_feed_parcel_and_barcode_analysis(self):
        from datetime import datetime
        from barcode_scanner import BarcodeScanner
        from features import Pre_Processing
        from features.sticker_size import sticker_size
        from label_features import LabelDetector
        from yolo_detector import YoloDetection

        rows, cols = np.mgrid[:180, :240].astype(np.float32)
        z = np.full(rows.shape, 1000, np.float32)
        z[50:135, 60:150] -= 40
        xyz = np.dstack([(cols - 120) * z / 1000, (rows - 90) * z / 1000, z])
        cloud_bgr = np.repeat(rows.astype(np.uint8)[..., None], 3, axis=2)
        frame = MagicMock()
        frame.info.time_stamp = datetime(2026, 12, 17)
        frame.point_cloud.return_value.copy_data.side_effect = {
            "xyz": xyz, "bgra_srgb": cv2.cvtColor(cloud_bgr, cv2.COLOR_BGR2BGRA),
        }.__getitem__
        empty = MagicMock()
        empty_xyz = xyz.copy()
        empty_xyz[..., 2] = 1001.0
        empty.point_cloud.return_value.copy_data.return_value = empty_xyz
        transform = np.eye(4)
        transform[2, 3] = -1000

        sdk = MagicMock()
        result = SimpleNamespace(bounding_box=lambda: SimpleNamespace(x=104, y=70, width=20, height=10))
        decoded = SimpleNamespace(code=lambda: "PKG-A", code_format=lambda: "code128",
                                  bounding_box=result.bounding_box, orientation=lambda: SimpleNamespace(x=1, y=0))
        sdk.detect_linear_codes.return_value = [result]
        sdk.decode_linear_codes.return_value = [decoded]
        sdk.read_matrix_codes.return_value = []
        scanner = BarcodeScanner()
        detector = LabelDetector(scanner=scanner, label_detector="yolo", barcode_detector="yolo-guided")
        analyzer = FrameAnalyzer.from_empty_conveyor(
            empty, color_correction=(200, transform), label_detector=detector,
            detectors=DetectorOptions("3d", "yolo", "yolo-guided"))
        analyzer.yolo = MagicMock()
        label = np.float32([[92, 73], [140, 73], [140, 107], [92, 107]])
        barcode = np.float32([[104, 89], [124, 89], [124, 99], [104, 99]])
        analyzer.yolo.detect.return_value = [YoloDetection("label", label, 0.9),
                                             YoloDetection("barcode", barcode, 0.9)]
        intrinsics = SimpleNamespace(camera_matrix=SimpleNamespace(fx=1000, fy=1000, cx=120, cy=90),
                                     distortion=SimpleNamespace(k1=0, k2=0, k3=0, p1=0, p2=0))
        with (patch.object(Pre_Processing, "estimate_intrinsics", return_value=intrinsics),
              patch.object(sticker_size, "estimate_intrinsics", return_value=intrinsics),
              patch.object(scanner, "_get_detector", return_value=sdk),
              patch("barcode_scanner.require_frame_2d"),
              patch("label_features.require_frame_2d"),
              patch("parcel_pipeline.frame_bgr", return_value=cloud_bgr)):
            analysis = analyzer.analyze(frame)

        expected, _ = Pre_Processing.resample_colors(xyz, cloud_bgr, 18, np.array([0, 1, 0]), intrinsics)
        np.testing.assert_array_equal(analysis.bgr, expected)
        np.testing.assert_array_equal(analyzer.yolo.detect.call_args.args[0], expected)
        self.assertEqual(analysis.color_correction["delay_ms"], 90.0)
        self.assertEqual(analysis.color_correction["shift_mm"], 18.0)
        self.assertEqual(analysis.parcels[0].parcel.max_height_mm, 40.0)
        sdk.decode_linear_codes.assert_called_once_with([result], None)
        code = analysis.parcels[0].labels[0].barcodes[0]
        self.assertEqual((code.source, code.text), ("zivid+yolo", "PKG-A"))
        self.assertEqual(code.sdk_box_px[1], 89)

    def test_precomputed_height_map_preserves_parcel_segmentation(self):
        xyz, plane = scene([(60, 70, 90, 130, 45.0)])
        xyz[80, 90] = np.nan
        plain = extract_parcels(xyz, plane)
        shared = extract_parcels(xyz, plane, heights=plane.heights(xyz).astype(np.float32))
        self.assertEqual(len(plain), 1)
        self.assertEqual([p.to_dict() for p in plain], [p.to_dict() for p in shared])

    def test_plane_position_is_only_calculated_for_calibrated_replay(self):
        xyz, plane = scene([(60, 70, 90, 130, 45.0)])
        standard = extract_parcels(xyz, plane)[0]
        tracked = extract_parcels(xyz, plane, track_positions=True)[0]
        self.assertIsNone(standard.center_plane_mm)
        self.assertNotIn("center_plane_mm", ParcelObservation(standard).to_dict())
        self.assertEqual(len(ParcelObservation(tracked).to_dict()["center_plane_mm"]), 2)

    def test_box_passes_the_area_filter_and_border_objects_are_ignored(self):
        self.assertEqual(ParcelConfig().min_height_mm, 2.0)
        xyz, plane = scene([(100, 100, 60, 120, 50.0), (0, 0, 300, 20, 70.0)])  # box + side rail at the edge
        xyz[120:125, 150:155] = np.nan  # missing points on the box
        parcels = extract_parcels(xyz, plane)
        self.assertEqual(len(parcels), 1)
        parcel = parcels[0]
        self.assertAlmostEqual(parcel.area_mm2, 7200, delta=500)
        self.assertNotIn("area_mm2", parcel.to_dict())
        self.assertNotIn("circumference_mm", parcel.to_dict())

    def test_parcels_cut_off_by_the_no_data_band_are_partial_not_parcels(self):
        xyz, plane = scene([(40, 315, 90, 65, 50.0), (70, 50, 80, 150, 40.0), (200, 100, 60, 100, 30.0)])
        xyz[:30] = np.nan  # the camera's no-data band, deeper on the right
        xyz[:50, 300:] = np.nan
        xyz[60:68, 90:140] = np.nan  # a shadow inside the view, touching a whole box
        partial = []
        parcels = extract_parcels(xyz, plane, partial=partial)
        self.assertEqual(len(parcels), 2)
        self.assertAlmostEqual(cv2.boundingRect(parcels[0].contour)[2], 150, delta=5)
        self.assertEqual(len(partial), 1)
        self.assertEqual(partial[0].sides, ["top"])
        self.assertEqual(partial[0].to_dict()["bbox_px"][1], 50)
        self.assertEqual(len(extract_parcels(xyz, plane)), 2)

    def test_slanted_no_data_band_is_named_after_its_side_of_the_view(self):
        xyz, plane = scene([(40, 100, 100, 200, 50.0)])
        rows, cols = np.mgrid[:300, :400]
        xyz[rows < 20 + 0.25 * cols] = np.nan  # top band, deeper towards the right
        partial = []
        self.assertEqual(extract_parcels(xyz, plane, partial=partial), [])
        self.assertEqual([p.sides for p in partial], [["top"]])

    def test_flat_objects_small_objects_and_empty_belt_background_are_not_parcels(self):
        empty_xyz, plane = scene([(150, 300, 80, 80, 30.0)])  # fixed obstacle, present on the empty belt
        xyz, _ = scene([(50, 50, 100, 100, 1.5), (200, 60, 30, 30, 40.0)])  # too flat, too small
        self.assertEqual(extract_parcels(xyz, plane), [])
        xyz, _ = scene([(50, 50, 100, 100, 4.0)])
        parcels = extract_parcels(xyz, plane)
        self.assertEqual(len(parcels), 1)
        self.assertEqual(cv2.boundingRect(parcels[0].contour)[2:], (100, 100))
        ignore = background_mask(empty_xyz, plane)
        xyz, _ = scene([(150, 300, 80, 80, 30.0), (50, 50, 100, 100, 40.0)])
        self.assertEqual(len(extract_parcels(xyz, plane)), 2)
        parcels = extract_parcels(xyz, plane, ignore_mask=ignore)
        self.assertEqual(len(parcels), 1)
        self.assertAlmostEqual(parcels[0].area_mm2, 10000, delta=600)

    def test_guard_missing_from_empty_capture_is_excluded_without_masking_belt_holes(self):
        guards = [(0, 0, 300, 25, 80.0), (0, 375, 300, 25, 80.0)]
        empty, plane = scene(guards)
        empty[70:210, 375:] = np.nan  # guard is visible in parcel frames, but not in the reference
        empty[110:150, 280:320] = np.nan  # an interior belt hole must not become an obstacle
        ignore = background_mask(empty, plane)
        self.assertTrue(ignore[:, 375:].all())
        self.assertFalse(ignore[110:150, 280:320].any())
        xyz, _ = scene([*guards, (80, 260, 100, 100, 40.0)])
        for regions in (None, [np.ones(empty.shape[:2], bool)]):
            with self.subTest(yolo_regions=regions is not None):
                partial = []
                parcels = extract_parcels(xyz, plane, ignore_mask=ignore, partial=partial, regions=regions)
                self.assertEqual(len(parcels), 1)
                self.assertEqual(partial, [])
                self.assertFalse(parcels[0].mask[:, 375:].any())
                self.assertAlmostEqual(parcels[0].area_mm2, 10000, delta=600)

    def test_background_rows_without_belt_points_do_not_mask_the_whole_row(self):
        empty, plane = scene([(100, 180, 30, 40, 80.0)])
        empty[100:130, :180] = np.nan
        empty[100:130, 220:] = np.nan
        ignore = background_mask(empty, plane)
        self.assertTrue(ignore[100:130, 180:220].all())
        self.assertFalse(ignore[100:130, :160].any())
        self.assertFalse(ignore[100:130, 240:].any())

    def test_yolo_regions_split_touching_parcels_that_the_height_map_merges(self):
        xyz, plane = scene([(100, 100, 80, 100, 50.0), (100, 200, 80, 100, 40.0)])
        self.assertEqual(len(extract_parcels(xyz, plane)), 1)
        left, right = np.zeros(xyz.shape[:2], bool), np.zeros(xyz.shape[:2], bool)
        left[95:185, 95:200] = True
        right[95:185, 200:305] = True
        parcels = sorted(extract_parcels(xyz, plane, regions=[left, right]), key=lambda p: p.center_px[0])
        self.assertEqual([round(float(plane.heights(xyz[p.mask]).max())) for p in parcels], [50, 40])
        for parcel in parcels:
            self.assertEqual(cv2.boundingRect(parcel.contour)[2:], (100, 80))

    def test_isolated_yolo_region_expands_but_overlapping_regions_do_not(self):
        xyz, plane = scene([(80, 100, 80, 80, 40.0)])
        tight = np.zeros(xyz.shape[:2], bool)
        tight[95:145, 115:165] = True
        expanded = extract_parcels(xyz, plane, regions=[tight], region_dilation_px=(15, 15))
        self.assertEqual(len(expanded), 1)
        self.assertEqual(cv2.boundingRect(expanded[0].contour)[2:], (80, 80))

        overlapping_box = np.zeros(xyz.shape[:2], bool)
        overlapping_box[130:175, 130:175] = True
        not_expanded = extract_parcels(xyz, plane, regions=[tight, overlapping_box],
                                       region_dilation_px=(15, 15))
        self.assertEqual(not_expanded, [])

class PipelineTests(unittest.TestCase):
    def test_partial_bounding_box_is_mapped_to_image_coordinates(self):
        contour = np.array([[[1, 2]], [[5, 2]], [[5, 7]], [[1, 7]]], dtype=np.int32)
        partial = SimpleNamespace(contour=contour, to_dict=lambda: {"sides": ["top"]})
        analysis = FrameAnalysis([], [], None, np.zeros((1, 1, 3), np.uint8),
                                 PixelMapping(row_stride=3, col_stride=2, row_offset=1, col_offset=3),
                                 partial_parcels=[partial])
        self.assertEqual(analysis.to_dict()["partial_parcels"], [
            {"sides": ["top"], "image_bbox_px": [5, 7, 10, 18]}])

    def test_labels_go_to_the_overlapping_parcel_across_resolutions(self):
        xyz, plane = scene([(50, 50, 80, 80, 40.0), (50, 250, 80, 80, 40.0)])
        parcels = sorted(extract_parcels(xyz, plane), key=lambda p: p.center_px[0])
        mapping = PixelMapping.from_shapes((600, 800), xyz.shape)  # 2D image has twice the resolution

        def label(x, y):
            mask = np.zeros((600, 800), bool)
            mask[y : y + 20, x : x + 40] = True
            return MagicMock(mask=mask)

        on_right, on_left, on_belt = label(560, 160), label(140, 160), label(380, 500)
        assigned, unassigned = assign_labels(parcels, [on_right, on_left, on_belt], mapping, xyz.shape)
        self.assertEqual(assigned, [[on_left], [on_right]])
        self.assertEqual(unassigned, [on_belt])

    def test_capture_loop_hands_each_open_frame_to_the_analysis_hook(self):
        camera = MagicMock()
        context = camera.capture_2d_3d.return_value
        seen = []

        def on_frame(frame, path):
            self.assertEqual(context.__exit__.call_count, len(seen))  # the current frame is still open
            seen.append((frame, path))

        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            args = capture_arguments(["--output-dir", directory, "--count", "2"])
            capture_loop(camera, MagicMock(), args, on_frame=on_frame)
        self.assertEqual([frame for frame, _ in seen], [context.__enter__.return_value] * 2)
        self.assertEqual([path.suffix for _, path in seen], [".zdf", ".zdf"])

    def test_live_mode_captures_through_capture_sequence(self):
        with TemporaryDirectory() as directory, patch("parcel_pipeline.run", return_value=0) as run, \
                redirect_stdout(io.StringIO()):
            empty = Path(directory) / "empty.zdf"
            empty.touch()
            self.assertEqual(main(["--output-dir", directory, "--ip", "172.28.60.9", "--empty-conveyor", str(empty)]),
                             0)
        args = run.call_args.args[0]
        self.assertEqual((args.count, str(args.ip)), (1, "172.28.60.9"))
        self.assertTrue(callable(run.call_args.kwargs["on_frame"]))

    def test_empty_conveyor_folder_uses_newest_zdf(self):
        with TemporaryDirectory() as directory, patch("parcel_pipeline.run", return_value=0), \
                patch("parcel_pipeline.ResultWriter") as writer, redirect_stdout(io.StringIO()):
            folder = Path(directory) / "Empty-Conveyor"
            folder.mkdir()
            old, new = folder / "old.zdf", folder / "new.zdf"
            old.touch()
            new.touch()
            import os
            os.utime(old, (1, 1))
            with patch("parcel_pipeline.make_analyzer") as make:
                self.assertEqual(main(["--output-dir", directory, "--empty-conveyor", str(folder)]), 0)
                writer.call_args.args[0]()
            make.assert_called_once_with(new, None, DetectorOptions())

    def test_baseline_capture_end_to_end(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--input", str(SAMPLE_DIR), "--output-dir", directory,
                                   "--empty-conveyor", str(EMPTY_DIR)]), 0)
            results = [json.loads(line) for line in (Path(directory) / "features.jsonl").read_text().splitlines()]
            self.assertEqual(len(list(Path(directory).glob("*_features.jpg"))), 1)
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertEqual(result["unassigned_labels"], [])
        parcels = {tuple(parcel["barcodes"]): parcel for parcel in result["parcels"]}
        self.assertEqual(set(parcels), {("1085177903",), ("BG1",)})  # side rail is not a parcel
        dpd, amazon = parcels[("1085177903",)], parcels[("BG1",)]
        self.assertEqual(len(dpd["labels"]), 2)
        self.assertAlmostEqual(amazon["dimensions_mm"][0], 312, delta=15)
        self.assertAlmostEqual(amazon["dimensions_mm"][1], 222, delta=15)
        self.assertGreater(dpd["dimensions_mm"][2], amazon["dimensions_mm"][2])


class ConveyorColorTest(unittest.TestCase):
    def test_chunked_sampling_matches_original_arithmetic_at_borders_and_nans(self):
        rows, cols = np.mgrid[:7, :9].astype(np.float32)
        xyz = np.dstack([cols, rows, np.ones_like(rows)])
        xyz[1, 2] = np.nan
        image = np.random.default_rng(8).integers(0, 256, (*rows.shape, 3), dtype=np.uint8)
        intrinsics = SimpleNamespace(camera_matrix=SimpleNamespace(fx=1, fy=1, cx=0, cy=0),
                                     distortion=SimpleNamespace(k1=0, k2=0, k3=0, p1=0, p2=0))
        direction = np.array([0.25, 1.0, 0.0])
        for shift in (-0.5, 0.0, 0.4, 20.0):
            valid = ~np.isnan(xyz[..., 2])
            u, v = project(xyz[valid] - shift * direction, intrinsics)
            inside_valid = (u >= -0.5) & (u <= 8.5) & (v >= -0.5) & (v <= 6.5)
            inside = np.zeros(rows.shape, bool)
            inside[valid] = inside_valid
            expected = image.copy()
            expected[inside] = sample_bilinear(image.astype(np.float32), np.clip(u[inside_valid], 0, 8),
                                               np.clip(v[inside_valid], 0, 6))
            for chunk in (1, 4, 4096):
                actual, mask = resample_colors(xyz, image, shift, direction, intrinsics, chunk_size=chunk)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(mask, inside)
        colors, inside = resample_colors(np.full_like(xyz, np.nan), image, 1, direction, intrinsics)
        np.testing.assert_array_equal(colors, image)
        self.assertFalse(inside.any())
        with self.assertRaisesRegex(ValueError, "positive"):
            resample_colors(xyz, image, 1, direction, intrinsics, chunk_size=0)

    def test_speed_zero_leaves_colors_unchanged(self):
        bgr = np.zeros((4, 4, 3), np.uint8)
        colors, info = corrected_cloud_bgr(None, 0, None, bgr)
        self.assertIs(colors, bgr)
        self.assertFalse(info["applied"])

    def test_points_sample_the_color_where_they_were_before_the_shift(self):
        # Pinhole camera 1 m above a flat belt: pixel (row, col) sees the point (col - 20, row - 20, 1000) mm.
        rows, cols = np.mgrid[:40, :40].astype(np.float32)
        xyz = np.dstack([cols - 20, rows - 20, np.full_like(rows, 1000)])
        xyz[0, 0] = np.nan
        image = np.repeat(rows.astype(np.uint8)[:, :, None], 3, axis=2)  # color = row index
        intrinsics = SimpleNamespace(camera_matrix=SimpleNamespace(fx=1000, fy=1000, cx=20, cy=20),
                                     distortion=SimpleNamespace(k1=0, k2=0, k3=0, p1=0, p2=0))
        colors, inside = resample_colors(xyz, image, 5.0, np.array([0.0, 1.0, 0.0]), intrinsics)
        np.testing.assert_array_equal(colors[10:, :, 0], rows[10:] - 5)  # 5 mm = 5 px back up the image
        np.testing.assert_array_equal(colors[:4, :, 0], rows[:4])  # shifted outside the image: original color
        self.assertFalse(inside[0, 0])
        self.assertEqual(int(inside.sum()), 40 * 35)


class PerformanceControlsTest(unittest.TestCase):
    def test_workers_are_bounded_and_results_keep_input_order(self):
        active, peak, cancelled = set(), [], []

        class Future:
            def __init__(self, path):
                self.path = path

            def result(self):
                active.remove(self.path)
                if self.path == "bad":
                    raise RuntimeError("frame failed")
                return self.path

            def cancel(self):
                cancelled.append(self.path)

        saved_images = {}

        def submit(fn, path, save_image, index):
            active.add(path)
            peak.append(len(active))
            saved_images[path] = save_image
            return Future(path)

        executor = MagicMock()
        executor.__enter__.return_value.submit.side_effect = submit
        with patch("parcel_pipeline.ProcessPoolExecutor", return_value=executor):
            self.assertEqual(list(saved_frame_results(["a", "b", "c", "d"], 2, None, None, True, False, False,
                                                      image_every=3)),
                             ["a", "b", "c", "d"])
            self.assertLessEqual(max(peak), 2)
            self.assertEqual(saved_images, {"a": True, "b": False, "c": False, "d": True})
            with self.assertRaisesRegex(RuntimeError, "frame failed"):
                list(saved_frame_results(["bad", "pending", "not submitted"], 2, None, None, True, False, False))
        self.assertEqual(cancelled, ["pending"])
        self.assertNotIn("not submitted", active)
        self.assertEqual(executor.__exit__.call_count, 2)

    def test_worker_releases_scanner_before_application(self):
        events = []
        application, analyzer = MagicMock(), MagicMock()
        application.__exit__.side_effect = lambda *args: events.append("application")
        analyzer.release.side_effect = lambda: events.append("scanner")
        with patch("zivid.Application", return_value=application), \
                patch("parcel_pipeline.make_analyzer", return_value=analyzer), \
                patch("parcel_pipeline._saved_analyzer", None), patch("parcel_pipeline.Finalize") as finalize:
            _init_saved_worker(None, None, True, False, False)
            self.assertEqual(events, [])
            finalize.call_args.args[1]()
        self.assertEqual(events, ["scanner", "application"])

    def test_image_every_saves_first_and_every_nth_annotation_but_all_features(self):
        analysis = MagicMock()
        analysis.to_dict.return_value = {"parcels": []}
        analyzer = MagicMock()
        analyzer.analyze.return_value = analysis
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), \
                patch("parcel_pipeline.describe", return_value="ok"), \
                patch("parcel_pipeline.draw_analysis", return_value=np.zeros((4, 4, 3), np.uint8)):
            root = Path(folder)
            writer = ResultWriter(lambda: analyzer, root / "features.jsonl", root / "images", image_every=3)
            for index in range(5):
                writer(MagicMock(), Path(f"frame{index}.zdf"))
            images = sorted(path.name for path in (root / "images").iterdir())
            records = (root / "features.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(images, ["frame0_features.jpg", "frame3_features.jpg"])
        self.assertEqual(len(records), 5)

    def test_invalid_worker_options_fail_before_starting_processes(self):
        with redirect_stdout(io.StringIO()), patch("sys.stderr", new=io.StringIO()):
            for argv in (["--workers", "0"], ["--workers", "2"], ["--image-every", "0"], []):
                with self.assertRaises(SystemExit):
                    parse_arguments(argv if not argv else [*argv, "--empty-conveyor", "empty.zdf"])

    def test_stage_timings_are_opt_in_and_count_calls(self):
        disabled = StageTimings()
        with disabled.measure("stage"):
            pass
        self.assertEqual(disabled.summary(), {})
        enabled = StageTimings(True)
        with patch("parcel_pipeline.perf_counter", side_effect=[1.0, 1.25, 2.0, 2.75]):
            for _ in range(2):
                with enabled.measure("stage"):
                    pass
        self.assertEqual(enabled.summary()["stage"]["count"], 2)
        self.assertEqual(enabled.summary()["stage"]["total_s"], 1.0)


if __name__ == "__main__":
    unittest.main()
