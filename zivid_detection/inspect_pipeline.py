"""Inspect selected stages of one saved capture without running production catalog writers."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from uuid import uuid4

import cv2
import numpy as np

from feature_walkthrough import feature_walkthrough
from parcel_catalog import ParcelCatalog, _config_from_dict, _same_file_key, dimensions
from passage_tracking import TemporalConfig
from parcel_pipeline import draw_analysis, make_analyzer
from pipeline_diagnostics import DiagnosticTrace, WORKFLOWS
from yolo_detector import add_detector_arguments, detector_options


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "data" / "zivid" / "inspection"


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Inspect saved-frame pipeline stages offline; never writes or updates a production catalog.")
    parser.add_argument("--input", type=Path, required=True, help="One saved .zdf frame to inspect")
    parser.add_argument("--empty-conveyor", type=Path, required=True,
                        help="Matching empty-belt .zdf file or folder containing one")
    parser.add_argument("--workflow", choices=("all", *WORKFLOWS), action="append",
                        help="Workflow to inspect; repeat to select more than one (default: all)")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help="New report folder is created below data/zivid/inspection (default)")
    parser.add_argument("--speed", type=float, default=0.0, help="Conveyor speed in mm/s (default: 0)")
    parser.add_argument("--conveyor-transform", type=Path,
                        help="Zivid camera-to-conveyor transform; required with non-zero --speed")
    parser.add_argument("--features", type=Path,
                        help="Ordered features.jsonl for read-only, in-memory matching replay")
    parser.add_argument("--catalog-settings", type=Path,
                        help="Existing catalog JSON used only to read comparison/temporal settings; "
                             "its catalog state is ignored")
    add_detector_arguments(parser)
    args = parser.parse_args(argv)
    if args.input.suffix.lower() != ".zdf":
        parser.error(f"--input must name a .zdf file: {args.input}")
    if args.empty_conveyor.is_dir():
        candidates = sorted(args.empty_conveyor.glob("*.zdf"), key=lambda path: path.stat().st_mtime)
        if candidates:
            args.empty_conveyor = candidates[-1]
    if args.speed and args.conveyor_transform is None:
        parser.error("--speed needs --conveyor-transform")
    try:
        args.output_root = _validate_output_root(args.output_root)
    except ValueError as error:
        parser.error(str(error))
    selected = args.workflow or ["all"]
    args.workflows = set(WORKFLOWS if "all" in selected else selected)
    args.detectors = detector_options(parser, args)
    return args


def _validate_output_root(output_root):
    output_root = Path(output_root).resolve()
    allowed_root = DEFAULT_OUTPUT_ROOT.resolve()
    if output_root != allowed_root and allowed_root not in output_root.parents:
        raise ValueError(f"Inspection output must be below {allowed_root}")
    return output_root


def _create_report_folder(output_root, frame_path):
    output_root.mkdir(parents=True, exist_ok=True)
    for _ in range(5):
        name = f"{datetime.now():%Y%m%d_%H%M%S}_{frame_path.stem}_{uuid4().hex[:8]}"
        folder = output_root / name
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise FileExistsError(f"Could not create a unique inspection folder below {output_root}")


def _matching_event(trace, features_path, frame_path, current_analysis, settings_path):
    if "matching" not in trace.workflows:
        return
    if features_path is None:
        trace.record("matching", "catalog_replay", status="not applicable",
                     explanation="No --features file was supplied; the production catalog was not opened.")
        return

    records = []
    target = _same_file_key(frame_path)
    target_record = None
    with Path(features_path).open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            records.append(record)
            if _same_file_key(record["file"]) == target:
                target_record = record
    if target_record is None:
        raise ValueError(f"No record for {frame_path} in {features_path}")

    settings = {} if settings_path is None else json.loads(Path(settings_path).read_text(encoding="utf-8"))
    config = _config_from_dict(settings.get("config", {}))
    temporal = TemporalConfig(**settings["temporal"]) if settings.get("temporal") is not None else None
    catalog = ParcelCatalog(config, temporal=temporal)
    result = []
    score_evidence = None
    package_ids = []
    if temporal is not None:
        finalized = catalog.replay_temporal(records)
        for file, sightings in finalized:
            if _same_file_key(file) == target:
                result = [{"parcel": f"P{s.parcel_index}", "package": package, "confidence": s.confidence,
                           "reason": s.reason, "breakdown": s.breakdown} for package, s in sightings]
        package_ids = [package.id for package in catalog.parcels]
        scores = []
        for match in result:
            candidates = {item["package"]: item["confidence"] for item in match["breakdown"]["candidates"]}
            scores.append([candidates.get(package, 0.0) for package in package_ids])
        score_evidence = {"scores": scores, "threshold": config.match_threshold}
    else:
        records = records[:records.index(target_record) + 1]
    for record in ([] if temporal is not None else records):
        if _same_file_key(record["file"]) != target:
            catalog.add_frame(record["file"], record["parcels"])
            continue
        package_ids = [package.id for package in catalog.parcels]
        matches = catalog.add_frame(record["file"], record["parcels"], diagnostics=trace)
        score_evidence = trace.events[-1]["details"]
        for index, (package, confidence, reason) in enumerate(matches):
            sighting = next(s for p in catalog.parcels if p.id == package for s in p.sightings
                            if _same_file_key(s.file) == target and s.parcel_index == index)
            result.append({"parcel": f"P{index}", "package": package, "confidence": confidence,
                           "reason": reason, "breakdown": sighting.breakdown})

    current = [observation.to_dict() for observation in current_analysis.parcels]
    saved = target_record.get("parcels", [])
    matches_analysis = _same_parcel_features(current, saved)
    status = "completed" if matches_analysis else "mismatch"
    explanation = ("Replayed from ordered saved features in a fresh in-memory catalog; no production catalog was read "
                   "or written." if matches_analysis else
                   "Saved features differ from this re-analysis; package IDs are not linked to current detections.")
    if temporal is not None:
        explanation += " Temporal IDs use complete passages; scores compare their aggregates with all earlier passages."
    image = _matching_image(result, score_evidence.get("scores", []), package_ids)
    trace.record("matching", "catalog_replay", image=image, status=status, explanation=explanation,
                 features_file=str(features_path), compared_frames=len(records), initial_catalog="empty",
                 config_source="defaults" if settings_path is None else str(settings_path),
                 analysis_matches_saved_features=matches_analysis, matches=result,
                 scores=score_evidence.get("scores", []), threshold=score_evidence.get("threshold"))


def _same_parcel_features(current, saved):
    if len(current) != len(saved):
        return False
    for actual, expected in zip(current, saved):
        if not _same_fields(actual, expected, ("image_bbox_px", "volume_cm3", "color_lab", "barcodes")):
            return False
        if not _same_value(dimensions(actual), dimensions(expected)):
            return False
        labels_a, labels_b = actual.get("labels", []), expected.get("labels", [])
        if len(labels_a) != len(labels_b):
            return False
        for label_a, label_b in zip(labels_a, labels_b):
            if not _same_fields(label_a, label_b, (
                    "boundary", "texts", "corners_px", "length_mm", "width_mm", "paper_lab", "on_parcel")):
                return False
            barcodes_a, barcodes_b = label_a.get("barcodes", []), label_b.get("barcodes", [])
            if len(barcodes_a) != len(barcodes_b):
                return False
            for barcode_a, barcode_b in zip(barcodes_a, barcodes_b):
                if not _same_fields(barcode_a, barcode_b, (
                        "text", "format", "kind", "geometry", "sdk_box_px", "corners_px",
                        "length_mm", "height_mm")):
                    return False
                if not _same_value(barcode_a.get("on_parcel"), barcode_b.get("on_parcel")):
                    return False
    return True


def _same_fields(actual, expected, fields):
    return all(key in actual and key in expected and _same_value(actual[key], expected[key]) for key in fields)


def _same_value(actual, expected):
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            return False
        return all(_same_value(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, (int, float, np.number)) and isinstance(expected, (int, float, np.number)):
        return bool(np.isclose(actual, expected, rtol=0.0, atol=0.15, equal_nan=False))
    return actual == expected


def _matching_image(matches, scores, package_ids):
    row_count = max(len(matches), len(scores))
    image = np.full((max(90, 70 + 50 * row_count), 1200, 3), 255, np.uint8)
    for row, values in enumerate(scores):
        text = f"P{row} scores: " + ", ".join(
            f"{package_ids[column]}={value:.3f}" for column, value in enumerate(values)
            if column < len(package_ids))
        cv2.putText(image, text[:170], (12, 24 + row * 50), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                    (40, 40, 40), 1, cv2.LINE_AA)
    for index, match in enumerate(matches):
        text = f"{match['parcel']} -> {match['package']} [{match['confidence']}] {match['reason']}"
        cv2.putText(image, text[:170], (12, 45 + index * 50), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                    (20, 20, 20), 1, cv2.LINE_AA)
        breakdown = match.get("breakdown") or {}
        parts = breakdown.get("features") or {}
        summary = "  " + ", ".join(f"{key}={value.get('similarity')}" for key, value in parts.items()
                                    if isinstance(value, dict))
        if summary.strip():
            cv2.putText(image, summary[:170], (22, 63 + index * 50), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                        (60, 60, 60), 1, cv2.LINE_AA)
    return image


def inspect(args):
    if not args.input.is_file():
        raise FileNotFoundError(f"Input ZDF not found: {args.input}")
    if not args.empty_conveyor.is_file():
        raise FileNotFoundError(f"Empty-belt capture not found: {args.empty_conveyor}")
    if args.conveyor_transform is not None and not args.conveyor_transform.is_file():
        raise FileNotFoundError(f"Conveyor transform not found: {args.conveyor_transform}")
    if args.features is not None and not args.features.is_file():
        raise FileNotFoundError(f"Features file not found: {args.features}")
    if args.catalog_settings is not None and not args.catalog_settings.is_file():
        raise FileNotFoundError(f"Catalog settings file not found: {args.catalog_settings}")
    folder = _create_report_folder(args.output_root, args.input)
    trace = DiagnosticTrace(args.workflows, folder)
    import zivid

    analyzer = None
    try:
        with zivid.Application():
            analyzer = make_analyzer(
                args.empty_conveyor,
                (args.speed, args.conveyor_transform) if args.conveyor_transform is not None else None,
                args.detectors,
                diagnostics=trace,
            )
            try:
                with zivid.Frame(args.input) as frame:
                    analysis = analyzer.analyze(frame)
            finally:
                analyzer.release()
        trace.record("assembly", "final_result", image=draw_analysis(analysis),
                     status="completed" if analysis.parcels else "no candidates",
                     explanation=f"{len(analysis.parcels)} whole parcel(s), {len(analysis.partial_parcels)} partial "
                                 f"parcel(s), {len(analysis.unassigned_labels)} unassigned label(s).")
        _matching_event(trace, args.features, args.input, analysis, args.catalog_settings)
        compare = None if args.catalog_settings is None else _config_from_dict(
            json.loads(args.catalog_settings.read_text(encoding="utf-8")).get("config", {}))
        (folder / "features.md").write_text(
            feature_walkthrough(analysis, analyzer.parcel_config, compare, args.detectors), encoding="utf-8")
    except Exception as error:
        trace.fail(error)
        trace.write(folder, _configuration(args, analyzer))
        print(f"Partial inspection report: {folder.resolve()}", flush=True)
        raise
    trace.write(folder, _configuration(args, analyzer))
    print(f"Inspection report: {folder.resolve()}", flush=True)
    return 0


def _configuration(args, analyzer):
    settings = {
        "input": args.input.resolve(),
        "empty_conveyor": args.empty_conveyor.resolve(),
        "speed_mm_s": args.speed,
        "conveyor_transform": None if args.conveyor_transform is None else args.conveyor_transform.resolve(),
        "detectors": args.detectors.describe(),
        "features_file": None if args.features is None else args.features.resolve(),
    }
    if analyzer is not None:
        settings["parcel_config"] = analyzer.parcel_config.__dict__
        settings["label_config"] = analyzer.label_detector.config.__dict__
    return settings


def main(argv=None):
    args = parse_arguments(argv)
    try:
        return inspect(args)
    except Exception as error:
        print(f"Inspection failed: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
