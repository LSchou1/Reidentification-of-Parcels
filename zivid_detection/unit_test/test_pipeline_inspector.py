import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from feature_walkthrough import feature_walkthrough
from inspect_pipeline import DEFAULT_OUTPUT_ROOT, _matching_event, _same_parcel_features, _validate_output_root, parse_arguments
from label_features import ConveyorPlane
from parcel_features import extract_parcels
from parcel_pipeline import ParcelObservation
from pipeline_diagnostics import DiagnosticTrace


def observation():
    return {
        "image_bbox_px": [20, 40, 180, 160],
        "length_mm": 400.0,
        "width_mm": 250.0,
        "max_height_mm": 60.0,
        "volume_cm3": 6000.0,
        "color_lab": [150.0, 128.0, 128.0],
        "barcodes": [],
        "labels": [],
    }


class InspectorTests(unittest.TestCase):
    def test_trace_filters_workflows_and_writes_readable_manifest(self):
        trace = DiagnosticTrace(["labels"])
        trace.record("parcels", "ignored", image=np.zeros((4, 4), dtype=bool))
        trace.record("labels", "label_mask", image=np.eye(4, dtype=bool),
                     explanation="Synthetic label mask.", status="completed", count=1)
        with TemporaryDirectory() as temp:
            report = Path(temp) / "report"
            report.mkdir()
            manifest_path = trace.write(report)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["events"]), 1)
            self.assertEqual(manifest["events"][0]["workflow"], "labels")
            self.assertTrue((report / manifest["events"][0]["image"]).is_file())
            self.assertTrue((report / "overview.jpg").is_file())
            with self.assertRaises(FileExistsError):
                trace.write(report)

    def test_inspector_parser_selects_workflows_without_activating_normal_pipeline(self):
        with TemporaryDirectory() as temp:
            input_path = Path(temp) / "frame.zdf"
            empty_path = Path(temp) / "empty.zdf"
            input_path.touch()
            empty_path.touch()
            args = parse_arguments([
                "--input", str(input_path), "--empty-conveyor", str(empty_path),
                "--workflow", "labels", "--workflow", "barcodes",
            ])
        self.assertEqual(args.workflows, {"labels", "barcodes"})

    def test_report_root_cannot_escape_ignored_inspection_folder(self):
        self.assertEqual(_validate_output_root(DEFAULT_OUTPUT_ROOT / "nested"),
                         (DEFAULT_OUTPUT_ROOT / "nested").resolve())
        with TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "must be below"):
                _validate_output_root(temp)

    def test_replay_is_ephemeral_and_marks_feature_match(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            first = root / "first.zdf"
            target = root / "target.zdf"
            features = root / "features.jsonl"
            saved_records = [
                {"file": str(first), "parcels": [observation()]},
                {"file": str(target), "parcels": [observation()]},
            ]
            original = "".join(json.dumps(record) + "\n" for record in saved_records).encode("utf-8")
            features.write_bytes(original)
            analysis = SimpleNamespace(parcels=[SimpleNamespace(to_dict=observation)])
            trace = DiagnosticTrace(["matching"])

            _matching_event(trace, features, target, analysis, None)

            event = next(event for event in trace.events if event["stage"] == "catalog_replay")
            self.assertEqual(event["status"], "completed")
            self.assertTrue(event["details"]["analysis_matches_saved_features"])
            self.assertEqual(event["details"]["matches"][0]["package"], "PKG-001")
            self.assertEqual(features.read_bytes(), original)

    def test_saved_and_reanalysed_features_are_not_linked_when_they_differ(self):
        current = [observation()]
        saved = [dict(observation(), length_mm=410.0)]
        self.assertFalse(_same_parcel_features(current, saved))
        self.assertTrue(_same_parcel_features(current, [observation()]))
        self.assertTrue(_same_parcel_features(current, [dict(observation(), dimensions_mm=[400.0, 250.0, 60.0])]))
        current[0]["labels"] = [{"boundary": "paper_region", "texts": ["PKG"], "corners_px": [[0, 0]],
                                 "length_mm": 10.0, "width_mm": 8.0, "paper_lab": [230, 128, 128],
                                 "on_parcel": {"center_uv": [0.5, 0.5], "angle_deg": 0.0}}]
        self.assertTrue(_same_parcel_features(current, [dict(observation(), labels=[
            {**current[0]["labels"][0], "ink_ratio": 0.3}])]))
        self.assertFalse(_same_parcel_features(current, [dict(observation(), labels=[
            {**current[0]["labels"][0], "corners_px": [[1, 0]]}])]))

    def test_inspector_reconstructs_temporal_settings_without_loading_catalog_state(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "target.zdf"
            features = root / "features.jsonl"
            settings = root / "catalog.json"
            rows = [{"file": str(root / "first.zdf"), "parcels": [
                {**observation(), "timestamp": "2026-01-01T00:00:00", "center_plane_mm": [0, 0]}]},
                {"file": str(target), "parcels": [
                    {**observation(), "timestamp": "2026-01-01T00:00:02", "center_plane_mm": [0, 0]}]},
                {"file": str(root / "later.zdf"), "parcels": [
                    {**observation(), "timestamp": "2026-01-01T00:00:02.500", "center_plane_mm": [50, 0]}]}]
            features.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            original = json.dumps({"temporal": {"min_lap_s": 10, "max_gap_s": 1,
                                               "position_tolerance_mm": 5, "velocity_plane_mm_s": [100, 0]},
                                   "parcels": [{"id": "must-not-be-loaded"}]})
            settings.write_text(original, encoding="utf-8")
            trace = DiagnosticTrace(["matching"])
            analysis = SimpleNamespace(parcels=[SimpleNamespace(to_dict=lambda: rows[1]["parcels"][0])])
            _matching_event(trace, features, target, analysis, settings)
            event = next(event for event in trace.events if event["stage"] == "catalog_replay")
            self.assertEqual(event["details"]["matches"][0]["package"], "PKG-002")
            self.assertEqual(event["details"]["compared_frames"], 3)
            self.assertEqual(event["details"]["matches"][0]["breakdown"]["passage"]["sighting_count"], 2)
            self.assertEqual(settings.read_text(encoding="utf-8"), original)

    def test_parcel_trace_records_actual_stages_without_changing_measurements(self):
        rows, columns = np.mgrid[:180, :240].astype(np.float32)
        xyz = np.dstack([columns, rows, np.full(rows.shape, 1000.0, np.float32)])
        xyz[40:120, 50:140, 2] = 950.0
        plane = ConveyorPlane.from_normal([0, 0, -1], [0, 0, 1000])
        expected = extract_parcels(xyz, plane)
        trace = DiagnosticTrace(["parcels"])

        actual = extract_parcels(xyz, plane, diagnostics=trace)

        self.assertEqual([parcel.to_dict() for parcel in actual], [parcel.to_dict() for parcel in expected])
        stages = {event["stage"] for event in trace.events}
        self.assertTrue({"height_threshold", "morphological_opening", "morphological_closing",
                         "candidate_contours", "field_edge_classification", "measurement_footprint",
                         "minimum_area_filter"}.issubset(stages))

    def test_feature_walkthrough_lists_steps_and_frame_values(self):
        rows, columns = np.mgrid[:180, :240].astype(np.float32)
        xyz = np.dstack([columns, rows, np.full(rows.shape, 1000.0, np.float32)])
        xyz[40:120, 50:140, 2] = 950.0
        plane = ConveyorPlane.from_normal([0, 0, -1], [0, 0, 1000])
        parcel = extract_parcels(xyz, plane)[0]
        parcel.volume_cm3 = 123.4
        analysis = SimpleNamespace(parcels=[ParcelObservation(parcel)], partial_parcels=[], unassigned_labels=[],
                                   timestamp=None, color_correction=None)

        text = feature_walkthrough(analysis)

        for heading in ("Minimum-area filter (internal)", "Volume", "Material colour", "Timestamp",
                        "Label pose on parcel"):
            self.assertIn(heading, text)
        self.assertNotIn("Circumference", text)
        for field in ("area_mm2", "area_px", "center_px", "center_plane_mm", "image_bbox_px"):
            self.assertNotIn(f"| {field} |", text)
        self.assertIn(f"| volume_cm3 | {parcel.to_dict()['volume_cm3']} |", text)


if __name__ == "__main__":
    unittest.main()
