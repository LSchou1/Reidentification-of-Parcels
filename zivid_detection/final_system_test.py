"""Independent-run offline diagnostics; unlabelled replay does not measure identity accuracy."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np

from parcel_catalog import CompareConfig, ParcelCatalog, _check_dataset, _config_from_dict, find_dataset, load_datasets
from passage_tracking import TemporalConfig
from yolo_detector import add_detector_arguments, detector_options

ROOT = Path(__file__).resolve().parent
RUN_PATTERN = re.compile(r"^(\d{8}_\d{6}_\d{6}_[0-9a-f]{32})_\d{6}$")


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Live-Flow")
    parser.add_argument("--manifest", type=Path, default=ROOT / "datasets.json")
    parser.add_argument("--features", type=Path, help="Reuse features; no camera, model or ZDF analysis")
    parser.add_argument("--mode", choices=("baseline", "temporal", "both"), default="baseline")
    parser.add_argument("--calibration", type=Path, help="Measured TemporalConfig JSON; required for temporal/both")
    parser.add_argument("--catalog-settings", type=Path, help="Read comparison settings from a catalog JSON's config")
    parser.add_argument("--overviews", action="store_true", help="Write parcel contact sheets per mode from source PNGs")
    parser.add_argument("--speed", type=float, help="Verified belt speed in mm/s for raw analysis")
    parser.add_argument("--empty-conveyor", type=Path, help="Verified matching 3D empty-belt reference")
    parser.add_argument("--output-root", type=Path, default=ROOT.parent / "data" / "zivid" / "results" / "Final-System")
    parser.add_argument("--max-frames", type=int, help="Bounded smoke replay; summary marks coverage limited")
    parser.add_argument("--join-recordings", action="store_true",
                        help="Replay all recordings in time order through one catalog (one continuous session)")
    add_detector_arguments(parser)
    parser.set_defaults(parcel_detector="yolo", label_detector="yolo", barcode_detector="hybrid")
    args = parser.parse_args(argv)
    if args.speed is not None and (not np.isfinite(args.speed) or args.speed < 0):
        parser.error("--speed must be finite and nonnegative")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    return args


def distribution(values):
    if not values:
        return {"count": 0, "mean_s": None, "p50_s": None, "p95_s": None, "max_s": None}
    return {"count": len(values), "mean_s": float(np.mean(values)), "p50_s": float(np.median(values)),
            "p95_s": float(np.percentile(values, 95)), "max_s": float(max(values))}


def recording_id(record):
    match = RUN_PATTERN.match(Path(record["file"]).stem)
    if match:
        return match.group(1)
    run_id = record.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError(f"Unrecognized recording filename: {record['file']}; "
                         "supply an explicit run_id on nonstandard feature records")
    return run_id


def validate_records(records):
    if not records:
        raise ValueError("No feature records to replay")
    groups = {}
    files = set()
    timezone = None
    for record in records:
        file = str(Path(record["file"]).resolve()).casefold()
        if file in files:
            raise ValueError(f"Duplicate source frame: {record['file']}")
        files.add(file)
        if not record.get("timestamp"):
            raise ValueError(f"Missing SDK capture timestamp: {record['file']}")
        stamp = datetime.fromisoformat(record["timestamp"])
        aware = stamp.utcoffset() is not None
        if timezone is not None and aware != timezone:
            raise ValueError("Mixed timezone-aware and timezone-unspecified capture timestamps")
        timezone = aware
        run = recording_id(record)
        rows = groups.setdefault(run, [])
        if rows and stamp <= datetime.fromisoformat(rows[-1]["timestamp"]):
            raise ValueError(f"Non-increasing capture timestamp in {run}: {record['file']}")
        for observation in record["parcels"]:
            if observation.get("timestamp") != record["timestamp"]:
                raise ValueError(f"Parcel timestamp differs from frame: {record['file']}")
        rows.append(record)
    return groups


def join_recordings(groups):
    """One continuous session: recordings must not overlap in time, so returns across them can match."""
    ordered = sorted(groups.items(), key=lambda item: datetime.fromisoformat(item[1][0]["timestamp"]))
    rows = [row for _, group in ordered for row in group]
    for a, b in zip(rows, rows[1:]):
        if datetime.fromisoformat(b["timestamp"]) <= datetime.fromisoformat(a["timestamp"]):
            raise ValueError(f"Overlapping recordings cannot be joined: {b['file']}")
    return {"+".join(run_id for run_id, _ in ordered): rows}


def replay(records, temporal=None, config: CompareConfig | None = None):
    if temporal is None:
        config = replace(config or CompareConfig(), timestamp_gate=False)
    catalog = ParcelCatalog(config, temporal=temporal)
    decisions = []
    matching_times = []
    if temporal is not None:
        started = time.perf_counter()
        finalized = catalog.replay_temporal(records)
        matching_times.append(time.perf_counter() - started)
    else:
        finalized = []
    for record in ([] if temporal is not None else records):
        started = time.perf_counter()
        matches = catalog.add_frame(record["file"], record["parcels"])
        matching_times.append(time.perf_counter() - started)
        for index, (package, confidence, reason) in enumerate(matches):
            stored = next(p for p in catalog.parcels if p.id == package)
            sighting = next(s for s in stored.sightings
                            if s.file == record["file"] and s.parcel_index == index)
            decisions.append({"file": record["file"], "parcel_index": index, "package": package,
                              "timestamp": sighting.timestamp, "confidence": confidence, "reason": reason,
                              "passage": sighting.observation.get("passage"), "breakdown": sighting.breakdown,
                              "temporal_exclusions": [v for v in catalog.last_temporal_exclusions
                                                      if v["parcel_index"] == index]})
    for file, sightings_in_frame in finalized:
        for package, sighting in sightings_in_frame:
            decisions.append({"file": file, "parcel_index": sighting.parcel_index, "package": package,
                              "timestamp": sighting.timestamp, "confidence": sighting.confidence,
                              "reason": sighting.reason, "passage": sighting.observation["passage"],
                              "breakdown": sighting.breakdown,
                              "temporal_exclusions": sighting.breakdown["temporal_exclusions"]})
    sightings = len(decisions)
    passages = {d["passage"]["id"] for d in decisions if d["passage"]}
    exclusions = sum(len(d["temporal_exclusions"]) for d in decisions)
    queue_delays = []
    delay = 0.0
    for i, record in enumerate(records):
        if temporal is not None:
            break
        if record.get("offline_analysis_s") is None:
            queue_delays = []
            break
        if not np.isfinite(record["offline_analysis_s"]) or record["offline_analysis_s"] < 0:
            raise ValueError("Recorded offline_analysis_s must be finite and nonnegative")
        queue_delays.append(delay)
        service = record["offline_analysis_s"] + matching_times[i]
        if i + 1 < len(records):
            gap = (datetime.fromisoformat(records[i + 1]["timestamp"])
                   - datetime.fromisoformat(record["timestamp"])).total_seconds()
            delay = max(0.0, delay + service - gap)
    summary = {"frames": len(records), "sightings": sightings, "packages": len(catalog.parcels),
               "passages": len(passages) if temporal else None,
               "uncertain_continuity": sum(d["passage"] is not None
                                           and d["passage"]["status"] == "uncertain_continuity" for d in decisions),
               "ambiguous_matches": sum("ambiguous" in d["reason"] for d in decisions),
               "temporal_excluded_pairs": exclusions,
               "catalog_matching_latency": distribution(matching_times),
               "matching_latency_scope": "complete offline replay" if temporal else "per frame",
               "identity_availability": "after complete replay" if temporal else "per frame",
               "simulated_serial_queue_delay": distribution(queue_delays),
               "identification_accuracy": "not evaluated: physical identity annotations deferred"}
    return catalog, decisions, summary


def barcode_counts(records):
    counts = {"decoded": 0, "sdk_only_decoded": 0, "sdk_yolo_decoded": 0, "yolo_only_undecoded": 0}
    for record in records:
        labels = [label for observation in record["parcels"] for label in observation.get("labels", [])]
        labels += record.get("unassigned_labels", [])
        for label in labels:
            for code in label.get("barcodes", []):
                if code.get("text"):
                    counts["decoded"] += 1
                    key = "sdk_yolo_decoded" if code.get("source") == "zivid+yolo" else "sdk_only_decoded"
                    counts[key] += 1
                elif code.get("source") == "yolo":
                    counts["yolo_only_undecoded"] += 1
    return counts


def run(args):
    compare = CompareConfig()
    if args.catalog_settings is not None:
        settings = json.loads(args.catalog_settings.read_text(encoding="utf-8"))
        config = settings.get("config") if isinstance(settings, dict) else None
        if not isinstance(config, dict):
            raise ValueError("--catalog-settings must contain a 'config' object")
        # Older catalogs can contain retired matching settings.
        config.pop("ink_tolerance", None)
        config.pop("label_angle_tolerance", None)
        if isinstance(config.get("label_weights"), dict):
            config["label_weights"].pop("ink_ratio", None)
        defaults = asdict(compare)
        for name, value in config.items():
            if name not in defaults:
                raise ValueError(f"Unknown comparison setting: {name}")
            if isinstance(defaults[name], dict):
                if not isinstance(value, dict) or value.keys() - defaults[name].keys():
                    raise ValueError(f"Invalid feature weights for {name}")
                if any(type(w) not in (int, float) or not np.isfinite(w) or w < 0 for w in value.values()):
                    raise ValueError(f"Weights for {name} must be finite and nonnegative")
                if not any({**defaults[name], **value}.values()):
                    raise ValueError(f"At least one weight for {name} must be positive")
        compare = _config_from_dict(config)
    temporal = None
    if args.mode != "baseline":
        if args.calibration is None:
            raise ValueError("INCOMPLETE: temporal replay requires measured --calibration; use --mode baseline "
                             "explicitly for timing-disabled diagnostics")
        temporal = TemporalConfig(**json.loads(args.calibration.read_text(encoding="utf-8")))
    output_root = args.output_root.resolve()
    data_root = (ROOT.parent / "data").resolve()
    if output_root != data_root and data_root not in output_root.parents:
        raise ValueError("--output-root must be inside the ignored repository data folder")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    analysis_times = []
    stage_timings = None
    if args.features is not None:
        records = [json.loads(line) for line in args.features.read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.max_frames is not None:
            records = records[:args.max_frames]
        groups = validate_records(records)
        source = {"features": str(args.features.resolve()),
                  "sha256": hashlib.sha256(args.features.read_bytes()).hexdigest(),
                  "detectors": "as recorded in features; CLI detector options do not re-analyse them"}
    else:
        from parcel_pipeline import StageTimings, make_analyzer
        import zivid

        dataset = find_dataset(load_datasets(args.manifest), args.dataset)
        dataset = replace(dataset, speed_mm_s=dataset.speed_mm_s if args.speed is None else args.speed,
                          empty_conveyor=dataset.empty_conveyor if args.empty_conveyor is None
                          else args.empty_conveyor)
        paths = _check_dataset(dataset)
        if args.max_frames is not None:
            paths = paths[:args.max_frames]
        if temporal is not None and not np.isclose(np.linalg.norm(temporal.velocity_plane_mm_s),
                                                  dataset.speed_mm_s, rtol=0.05):
            raise ValueError("Measured temporal velocity magnitude must agree with belt speed within 5%")
        empty = dataset.empty_conveyor
        if empty.is_dir():
            candidates = list(empty.glob("*.zdf"))
            if not candidates:
                raise ValueError(f"No empty-belt ZDF in {empty}")
            empty = max(candidates, key=lambda p: p.stat().st_mtime)
        options = detector_options(argparse.ArgumentParser(), args)
        measured = StageTimings(True)
        records = []
        with zivid.Application():
            analyzer = make_analyzer(empty, (dataset.speed_mm_s, dataset.conveyor_transform)
                                     if dataset.conveyor_transform is not None else None, options)
            analyzer.timings = measured
            try:
                for path in paths:
                    started = time.perf_counter()
                    with zivid.Frame(path) as frame:
                        analysis = analyzer.analyze(frame, track_positions=temporal is not None)
                        record = {"file": str(path.resolve()), **analysis.to_dict()}
                    elapsed = time.perf_counter() - started
                    analysis_times.append(elapsed)
                    record["offline_analysis_s"] = elapsed
                    records.append(record)
            finally:
                analyzer.release()
        groups = validate_records(records)
        stage_timings = measured.summary()
        source = {"dataset": dataset.name, "input": str(dataset.input.resolve()),
                  "speed_mm_s": dataset.speed_mm_s, "empty_conveyor": str(empty.resolve()),
                  "conveyor_transform": str(dataset.conveyor_transform), "detectors": asdict(options),
                  "weights_sha256": hashlib.sha256(options.yolo.weights.read_bytes()).hexdigest()}
    if args.join_recordings:
        groups = join_recordings(groups)
    output = output_root / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex}"
    output.mkdir(parents=True)
    summary = {"status": "diagnostics completed", "revision": revision, "worktree_dirty": dirty,
               "source": source, "mode": args.mode, "temporal": None if temporal is None else temporal.to_dict(),
               "config": asdict(compare),
               "session": "joined recordings" if args.join_recordings else "independent recordings",
               "coverage": "limited smoke replay" if args.max_frames is not None else "all supplied records",
               "analysis_latency": distribution(analysis_times), "stage_timings": stage_timings,
               "runs": {}, "accuracy": "not evaluated: annotations deferred",
               "hardware_streaming": "not evaluated by offline replay"}
    for number, (run_id, rows) in enumerate(groups.items(), 1):
        folder = output / f"run_{number:02d}"
        folder.mkdir()
        (folder / "features.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        stamps = [datetime.fromisoformat(row["timestamp"]) for row in rows]
        gaps = [(b - a).total_seconds() for a, b in zip(stamps, stamps[1:])]
        run_summary = {"recording_id": run_id, "capture_intervals": distribution(gaps),
                       "empty_frames": sum(not row["parcels"] for row in rows),
                       "partial_parcels": sum(len(row.get("partial_parcels", [])) for row in rows),
                       "barcodes": barcode_counts(rows), "modes": {}}
        modes = ("baseline", "temporal") if args.mode == "both" else (args.mode,)
        for mode in modes:
            catalog, decisions, metrics = replay(rows, temporal if mode == "temporal" else None, compare)
            catalog.save(folder / f"{mode}_catalog.json")
            if args.overviews:
                catalog.write_outputs(folder / mode, comparisons=False)
            (folder / f"{mode}_decisions.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in decisions), encoding="utf-8")
            run_summary["modes"][mode] = metrics
        summary["runs"][folder.name] = run_summary
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Diagnostics: {output}")
    print("Identity accuracy and hardware streaming: not evaluated.")
    return output


def main(argv=None):
    args = parse_arguments(argv)
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, TypeError, KeyError) as error:
        print(f"Final-system diagnostics FAILED/INCOMPLETE: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
