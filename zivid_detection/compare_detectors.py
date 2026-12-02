"""Compare the Zivid barcode API / 3D pipeline with the trained YOLO model on the same saved frames.

Every .zdf is loaded once and analysed with each selected preset against one shared empty-belt plane:

  api            3D parcels, heuristic labels, Zivid barcode API (the default pipeline)
  yolo-guided    as api, but the API result is kept only inside YOLO barcode boxes (status per box)
  yolo-barcodes  as api, but barcodes are YOLO boxes only (located, not decoded)
  yolo-all       YOLO parcel regions (measured in 3D), YOLO labels, yolo-guided barcodes

Output in --output-dir: ``<preset>/features.jsonl`` (same format as parcel_pipeline.py), ``compare_<frame>.jpg``
(API results vs YOLO boxes) and ``summary.csv`` (one row per frame and preset, scored against the expected
barcodes fixture when the frame is listed there).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from yolo_detector import INSTALL_HINT, DetectorOptions, YoloConfig

ROOT = Path(__file__).resolve().parents[1]
PRESETS = {
    "api": dict(),
    "yolo-guided": dict(barcode="yolo-guided"),
    "yolo-barcodes": dict(barcode="yolo"),
    "yolo-all": dict(parcel="yolo", label="yolo", barcode="yolo-guided"),
}
DEFAULT_EXPECTED = ROOT / "data" / "zivid" / "fixtures" / "expected-barcodes.json"
GUIDED = ("decoded", "sdk_candidate_not_decoded", "missed_by_sdk")
FIELDS = ["frame", "preset", "parcels", "labels", "decoded", "undecoded_barcodes", "expected", "expected_found",
          "expected_missed", "unexpected", "yolo_barcodes", *(f"guided_{name}" for name in GUIDED),
          "yolo_inference_s", "barcode_scan_s", "analysis_s", "decoded_texts"]


def frame_key(path):
    """``20261119_125154_...`` -> ``20261119_125154`` (the key used in expected-barcodes.json)."""
    return "_".join(Path(path).stem.split("_")[:2])


def all_labels(analysis):
    return [label for observation in analysis.parcels for label in observation.labels] + analysis.unassigned_labels


def summary_row(frame, preset, analysis, timings, expected=None):
    barcodes = [barcode for label in all_labels(analysis) for barcode in label.barcodes]
    texts = sorted({barcode.text for barcode in barcodes if barcode.decoded})
    counts = analysis.detectors or {}
    seconds = {name: round(float(sum(values)), 4) for name, values in timings.samples.items()}
    row = {
        "frame": frame, "preset": preset, "parcels": len(analysis.parcels), "labels": len(all_labels(analysis)),
        "decoded": len(texts), "undecoded_barcodes": sum(not barcode.decoded for barcode in barcodes),
        "yolo_barcodes": counts.get("yolo_barcodes", ""),
        **{f"guided_{name}": counts.get(name, "") for name in GUIDED},
        "yolo_inference_s": seconds.get("yolo_inference", ""), "barcode_scan_s": seconds.get("barcode_scan", ""),
        "analysis_s": seconds.get("analysis", ""), "decoded_texts": ";".join(texts),
        "expected": "", "expected_found": "", "expected_missed": "", "unexpected": "",
    }
    if expected is not None:
        row.update(expected=len(expected), expected_found=len(set(expected) & set(texts)),
                   expected_missed=";".join(sorted(set(expected) - set(texts))),
                   unexpected=";".join(sorted(set(texts) - set(expected))))
    return row


def draw_comparison(api_analysis, detections):
    """Zivid API results (red decoded / blue + grey undecoded) with YOLO boxes: barcode yellow, label cyan,
    parcel green."""
    from label_features import draw_candidates
    from report_figures import _draw_yolo, _put

    canvas = draw_candidates(api_analysis.bgr, api_analysis.barcode_candidates)
    for cls, color in (("parcel", (0, 200, 0)), ("label", (255, 255, 0)), ("barcode", (0, 220, 255))):
        _draw_yolo(canvas, detections, cls, color)
    _put(canvas, "Zivid API: red decoded, blue/grey undecoded | YOLO: yellow barcode, cyan label, green parcel",
         (20, 40), (255, 255, 255), 1.0, 2)
    return canvas


def _inputs(paths):
    for path in paths:
        if path.is_dir():
            yield from sorted(path.glob("*.zdf"))
        else:
            yield path


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=r"""Example (run from zivid_detection):
  python compare_detectors.py --input ..\data\zivid\raw\Test-Captures-SpeedTest-Standstill --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB

Presets: api, yolo-guided, yolo-barcodes, yolo-all (see the module docstring / README.md).""",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", nargs="+", type=Path, required=True, help=".zdf files or folders (2D+3D)")
    parser.add_argument("--empty-conveyor", type=Path, required=True,
                        help="Empty-belt .zdf or folder (newest .zdf) from the same camera placement")
    parser.add_argument("--output-dir", type=Path,
                        help="Output folder (default: ../data/zivid/results/Detector-Comparison/<date_time>)")
    parser.add_argument("--presets", nargs="+", choices=list(PRESETS), default=list(PRESETS),
                        help="Configurations to run (default: all)")
    parser.add_argument("--expected", type=Path, default=DEFAULT_EXPECTED,
                        help="Expected barcodes per frame (default: data/zivid/fixtures/expected-barcodes.json)")
    defaults = YoloConfig()
    parser.add_argument("--yolo-weights", type=Path, default=defaults.weights,
                        help="YOLO OBB weights (default: ../model_training/models/batch16-best.pt)")
    parser.add_argument("--yolo-device", help="YOLO device, e.g. cpu or 0 (default: CUDA if available)")
    parser.add_argument("--no-images", action="store_true", help="Do not write compare_<frame>.jpg")
    args = parser.parse_args(argv)
    if args.empty_conveyor.is_dir():
        candidates = sorted(args.empty_conveyor.glob("*.zdf"), key=lambda path: path.stat().st_mtime)
        if candidates:
            args.empty_conveyor = candidates[-1]
    if not args.empty_conveyor.is_file():
        parser.error(f"Empty-conveyor capture not found: {args.empty_conveyor}")
    args.frames = list(_inputs(args.input))
    if not args.frames:
        parser.error("No .zdf files found in --input")
    if any(preset != "api" for preset in args.presets):
        import importlib.util

        if not args.yolo_weights.is_file():
            parser.error(f"YOLO weights not found: {args.yolo_weights}")
        if importlib.util.find_spec("ultralytics") is None:
            parser.error(INSTALL_HINT)
    if args.output_dir is None:
        args.output_dir = (ROOT / "data" / "zivid" / "results" / "Detector-Comparison"
                           / datetime.now().strftime("%Y%m%d_%H%M%S"))
    return args


def main(argv=None):
    args = parse_arguments(argv)
    import zivid

    from parcel_pipeline import FrameAnalyzer, StageTimings, describe

    expected = json.loads(args.expected.read_text(encoding="utf-8")) if args.expected.is_file() else {}
    yolo = YoloConfig(weights=args.yolo_weights, device=args.yolo_device)
    options = {name: DetectorOptions(**PRESETS[name], yolo=yolo) for name in args.presets}
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name in options:
        (out / name / "features.jsonl").unlink(missing_ok=True)  # written per run, not appended across runs
    rows = []
    with zivid.Application():
        with zivid.Frame(args.empty_conveyor) as empty:
            analyzers = {name: FrameAnalyzer.from_empty_conveyor(empty, detectors=option)
                         for name, option in options.items()}
        shared = next((analyzer.yolo for analyzer in analyzers.values() if analyzer.yolo is not None), None)
        for analyzer in analyzers.values():
            if analyzer.yolo is not None:
                analyzer.yolo = shared  # one model for every preset
        with zivid.Frame(args.frames[0]) as frame:
            for analyzer in analyzers.values():
                analyzer.analyze(frame)  # untimed warm-up (SDK barcode detector, CUDA kernels)
        print(f"Comparing {', '.join(analyzers)} on {len(args.frames)} frame(s) -> {out}", flush=True)
        try:
            for path in args.frames:
                key = frame_key(path)
                results = {}
                with zivid.Frame(path) as frame:
                    for name, analyzer in analyzers.items():
                        analyzer.timings = StageTimings(True)
                        with analyzer.timings.measure("analysis"):
                            analysis = analyzer.analyze(frame)
                        results[name] = analysis
                        folder = out / name
                        folder.mkdir(exist_ok=True)
                        with (folder / "features.jsonl").open("a", encoding="utf-8") as file:
                            file.write(json.dumps({"file": str(path), **analysis.to_dict()}) + "\n")
                        rows.append(summary_row(path.name, name, analysis, analyzer.timings, expected.get(key)))
                        print(f"{path.name} [{name}]: {describe(analysis).splitlines()[0]}", flush=True)
                detections = next((analysis.yolo_detections for analysis in results.values()
                                   if analysis.yolo_detections), [])
                base = results.get("api") or next(iter(results.values()))
                if not args.no_images:
                    cv2.imwrite(str(out / f"compare_{path.stem}.jpg"), draw_comparison(base, detections),
                                [cv2.IMWRITE_JPEG_QUALITY, 92])
        finally:
            for analyzer in analyzers.values():
                analyzer.release()
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print("\npreset          frames  expected found  unexpected  undecoded  median analysis s")
    for name in analyzers:
        mine = [row for row in rows if row["preset"] == name]
        scored = [row for row in mine if row["expected"] != ""]
        found = f"{sum(r['expected_found'] for r in scored)}/{sum(r['expected'] for r in scored)}" if scored else "-"
        unexpected = sum(len(r["unexpected"].split(";")) for r in scored if r["unexpected"])
        median = np.median([row["analysis_s"] for row in mine])
        print(f"{name:<15} {len(mine):>6}  {found:>14}  {unexpected:>10}  {sum(r['undecoded_barcodes'] for r in mine):>9}"
              f"  {median:>17.3f}")
    print(f"Summary: {(out / 'summary.csv').resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
