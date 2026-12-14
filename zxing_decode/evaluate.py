"""Compare Zivid API and YOLO + ZXing on the final 76-image barcode test split."""

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import csv
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from model_training.src.obb_evaluation import match, read_pixels, scores
from model_training.src.obb_workflow import file_hash
from zivid_detection.barcode_scanner import BarcodeScanner, require_frame_2d

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "data/reports/zxing_decode"
CONFIDENCE = 0.30
MATCH_IOU = 0.50
REPORTED_COUNTS = (231, 21, 14)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_file(path, dataset, manifest):
    if file_hash(path) != manifest.get(path.relative_to(dataset).as_posix()):
        raise ValueError(f"File does not match the frozen dataset: {path.name}")


def load_test(dataset, report_path):
    """Verify the saved inputs and reproduce the original polygon-IoU counts."""
    manifest_path = dataset / "manifest.json"
    manifest = read_json(manifest_path)
    split_path = dataset / "split.json"
    check_file(split_path, dataset, manifest)
    split = read_json(split_path)
    samples = {
        row["file"]: (original, row["batch"])
        for original, row in split["images"].items()
        if row["split"] == "test"
    }
    report = read_json(report_path)
    provenance = {
        "dataset_sha256": file_hash(manifest_path),
        "model_sha256": file_hash(ROOT / "model_training/models/batch16-best.pt"),
    }
    if report["provenance"] != provenance or (
        report["split"], report["confidence"], report["iou"], report["metric"]
    ) != ("test", CONFIDENCE, MATCH_IOU, "exact_polygon_iou"):
        raise ValueError("Use the full final batch 16 test report at confidence 0.30 and polygon IoU 0.50.")

    frames = report["images"]
    names = [frame["image"] for frame in frames]
    if len(samples) != 76 or len(names) != 76 or set(names) != samples.keys():
        raise ValueError("The report must cover each of the 76 frozen test images exactly once.")

    images = {}
    counts = Counter()
    for frame in frames:
        name = frame["image"]
        if Path(name).name != name or frame["batch"] != samples[name][1]:
            raise ValueError(f"Invalid frame name or scenario in the test report: {name}")
        image = dataset / "images/test" / name
        labels = dataset / "labels/test" / (image.stem + ".txt")
        check_file(image, dataset, manifest)
        check_file(labels, dataset, manifest)
        height, width = read_pixels(image).shape[:2]
        boxes = []
        for line in labels.read_text(encoding="utf-8").splitlines():
            class_id, *coords = line.split()
            class_name = split["classes"][int(class_id)]
            if class_name == "barcode":
                points = [float(v) * (width if i % 2 == 0 else height) for i, v in enumerate(coords)]
                boxes.append({"class": class_name, "points": points})
        if boxes != [box for box in frame["references"] if box["class"] == "barcode"]:
            raise ValueError(f"Barcode reference boxes changed for {name}.")
        predictions = [box for box in frame["predictions"] if box["class"] == "barcode"]
        if any(box["confidence"] <= CONFIDENCE for box in predictions):
            raise ValueError(f"Predictions below the fixed confidence threshold for {name}.")
        tp = len(match(predictions, boxes, MATCH_IOU))
        counts.update(tp=tp, fp=len(predictions) - tp, fn=len(boxes) - tp)
        original_png, scenario = samples[name]
        images[name] = {
            "file": image, "original_png": original_png,
            "zdf_stem": Path(original_png).stem, "scenario": scenario,
            "references": boxes, "predictions": predictions,
        }
    if tuple(counts[k] for k in ("tp", "fp", "fn")) != REPORTED_COUNTS or counts != report["classes"]["barcode"]:
        raise ValueError("Saved YOLO boxes do not reproduce the original barcode counts of 231/21/14.")
    return images, provenance


def write_test_pairs(path, images):
    """Export the original capture name and the exact frozen PNG used in the test."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("scenario", "original_png", "original_zdf", "test_png"))
        for sample in sorted(images.values(), key=lambda sample: sample["original_png"]):
            writer.writerow((
                sample["scenario"], sample["original_png"],
                sample["zdf_stem"] + ".zdf", sample["file"].name,
            ))


def reference_template(images, provenance):
    return {
        "dataset_sha256": provenance["dataset_sha256"],
        "images": {
            name: [dict(points=box["points"], kind=None, text=None) for box in sample["references"]]
            for name, sample in images.items()
        },
    }


def load_references(path, template):
    if path is None:
        return template["images"]
    source = read_json(path)
    if source.get("dataset_sha256") != template["dataset_sha256"] or source["images"].keys() != template["images"].keys():
        raise ValueError("Use the reference template for this frozen split.")
    for name, expected in template["images"].items():
        for actual, box in zip(source["images"][name], expected, strict=True):
            text = actual["text"]
            if actual["points"] != box["points"] or actual["kind"] not in (None, "1d", "2d"):
                raise ValueError(f"Invalid reference box or type for {name}.")
            if text is not None and (not isinstance(text, str) or not text):
                raise ValueError(f"Barcode values must be nonempty strings or null for {name}.")
    return source["images"]


def find_zdfs(directory, images):
    if not directory.is_dir():
        raise ValueError("Supply the local directory containing the original Zivid captures.")
    expected = {sample["zdf_stem"] for sample in images.values()}
    if len(expected) != len(images):
        raise ValueError("The test split contains ambiguous original frame names.")
    found = {}
    for path in directory.rglob("*"):
        if path.suffix.lower() == ".zdf" and path.stem in expected and path.is_file():
            if path.stem in found:
                raise ValueError(f"The original ZDF occurs more than once: {path.stem}")
            found[path.stem] = path
    missing = expected - found.keys()
    if missing:
        names = "\n".join(f"  {stem}.zdf" for stem in sorted(missing))
        raise ValueError(f"Found {len(found)}/{len(expected)} original ZDFs. Missing files:\n{names}")
    return found


@contextmanager
def open_scanner(zdf_paths):
    if not zdf_paths:
        yield None
        return
    try:
        import zivid
    except ImportError as error:
        raise RuntimeError("The API comparison needs the Zivid SDK and Python binding on Windows or Ubuntu.") from error
    with zivid.Application():
        with BarcodeScanner() as scanner:
            yield scanner


def zivid_predictions(scanner, path, image):
    import zivid

    frame_type = zivid.read_frame_file_type(str(path))
    frame_class = zivid.Frame2D if frame_type == zivid.FrameFileType.frame_2d else zivid.Frame
    with frame_class(path) as frame:
        frame_2d = require_frame_2d(frame)
        bgr = cv2.cvtColor(frame_2d.image_bgra_srgb().copy_data(), cv2.COLOR_BGRA2BGR)
        if not np.array_equal(bgr, image):
            raise ValueError(f"Zivid 2D pixels differ from the frozen PNG for {path.name}.")
        observations = scanner.scan(frame_2d)

    records = []
    for result in observations:
        x, y, w, h = result.box_px
        records.append({
            "points": [x, y, x + w, y, x + w, y + h, x, y + h],
            "kind": result.kind,
            "status": "decoded" if result.decoded else "unread",
            "text": result.text,
            "format": result.format,
        })
    return records


def match_boxes(predictions, references):
    """Match the original polygons. Zivid has no confidence and keeps its output order."""
    ranked = [dict(box, confidence=box.get("confidence", 1.0)) for box in predictions]
    return {ref: pred for pred, ref, _ in match(ranked, references, MATCH_IOU, require_same=False)}


def evaluate_image(sample, references, scanner, zdf_paths, *, compare_preprocessing=False):
    # Import the optional decoder only when a decoding run is requested.
    from .decode import PREPROCESSING_METHODS, decode_barcode, decode_preprocessing

    image = read_pixels(sample["file"])
    predictions: dict[str, list[dict]] = {"yolo_zxing": []}
    if compare_preprocessing:
        predictions.update((f"yolo_zxing_{method}", []) for method in PREPROCESSING_METHODS)
    for box in sample["predictions"]:
        corners = box["points"]
        predictions["yolo_zxing"].append(dict(box, **asdict(decode_barcode(image, corners))))
        if compare_preprocessing:
            for method, result in decode_preprocessing(image, corners).items():
                predictions[f"yolo_zxing_{method}"].append(dict(box, **asdict(result)))
    if scanner is not None:
        predictions["zivid_api"] = zivid_predictions(scanner, zdf_paths[sample["zdf_stem"]], image)
    return {
        "scenario": sample["scenario"],
        "references": references,
        "methods": {
            name: {"predictions": boxes, "matches": match_boxes(boxes, references)}
            for name, boxes in predictions.items()
        },
    }


def draw_comparison(image, methods):
    """Draw each method's numbered boxes and decoded values on the same image."""
    zxing_panel = (("yolo_zxing_combined", "YOLO + ZXing (combined)") if "yolo_zxing_combined" in methods
                   else ("yolo_zxing", "YOLO + ZXing"))
    panels = [
        (title, methods[name]["predictions"])
        for name, title in (zxing_panel, ("zivid_api", "Zivid API"))
        if name in methods
    ]
    if not panels:
        raise ValueError("No barcode methods to visualize.")

    height, width = image.shape[:2]
    panel_width = max(width, 960)
    scale = max(0.8, min(1.5, panel_width / 1600))
    header = int(82 * scale)
    padding = int(12 * scale)
    line_height = int(34 * scale)
    rows = max(1, *(len(predictions) for _, predictions in panels))
    panel_height = header + height + 2 * padding + rows * line_height
    colors = {"decoded": (35, 220, 35), "unread": (30, 40, 255), "ambiguous": (0, 170, 255)}
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, round(2 * scale))
    detail_scale = 0.75 * scale
    result = []

    for title, predictions in panels:
        canvas = np.full((panel_height, panel_width, 3), 24, dtype=np.uint8)
        canvas[header:header + height, :width] = image
        photo = canvas[header:header + height, :width]
        decoded = sum(prediction["status"] == "decoded" for prediction in predictions)
        cv2.putText(canvas, f"{title}: {len(predictions)} found, {decoded} decoded",
                    (padding, int(30 * scale)), font, scale, (255, 255, 255), thickness)
        cv2.putText(canvas, "Green: decoded   Red: unread   Orange: ambiguous",
                    (padding, int(62 * scale)), font, detail_scale, (255, 255, 255), thickness)
        if not predictions:
            cv2.putText(canvas, "No detections", (padding, header + height + padding + line_height),
                        font, detail_scale, (255, 255, 255), thickness)

        for index, prediction in enumerate(predictions, 1):
            color = colors[prediction["status"]]
            points = np.rint(np.asarray(prediction["points"]).reshape(4, 2)).astype(np.int32)
            cv2.polylines(photo, [points], True, (0, 0, 0), thickness + 4)
            cv2.polylines(photo, [points], True, color, thickness + 1)
            x, y = points.min(axis=0)
            x = max(0, min(int(x), width - int(60 * scale)))
            y = min(height - 1, max(int(22 * scale), int(y) - 5))
            label = f"#{index}"
            cv2.putText(photo, label, (x, y), font, 0.8 * scale, (0, 0, 0), thickness + 3)
            cv2.putText(photo, label, (x, y), font, 0.8 * scale, color, thickness)

            parts = [label, prediction["status"]]
            if prediction.get("kind"):
                parts.append(prediction["kind"])
            if "confidence" in prediction:
                parts.append(f"confidence {prediction['confidence']:.2f}")
            if prediction.get("format"):
                parts.append(prediction["format"])
            if prediction.get("text") is not None:
                parts.append(ascii(prediction["text"]))
            caption = " | ".join(parts)
            max_chars = max(10, int((panel_width - 2 * padding) / (18 * detail_scale)))
            if len(caption) > max_chars:
                caption = caption[:max_chars - 3] + "..."
            baseline = header + height + padding + index * line_height - int(6 * scale)
            cv2.putText(canvas, caption, (padding, baseline), font, detail_scale, color, thickness)
        result.append(canvas)
    return np.hstack(result)


def write_comparison_image(path, image, methods):
    written, encoded = cv2.imencode(".jpg", draw_comparison(image, methods), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not written:
        raise OSError(f"Cannot encode barcode comparison image: {path}")
    Path(path).write_bytes(encoded.tobytes())


def ratio(number, total):
    return number / total if total else None


def summarize(frames):
    """Produce pooled scores, with occurrence types taken from the independent references."""
    totals = {}
    for frame in frames.values():
        for method, result in frame["methods"].items():
            predictions, matches = result["predictions"], result["matches"]
            for scenario in ("all", frame["scenario"]):
                overall = totals.setdefault((method, scenario, "all"), Counter())
                overall["fp"] += len(predictions) - len(matches)
                overall["decoded_unmatched"] += sum(
                    predictions[i]["status"] == "decoded" for i in set(range(len(predictions))) - set(matches.values())
                )
                for i, ref in enumerate(frame["references"]):
                    pred = predictions[matches[i]] if i in matches else None
                    kind = ref["kind"] or "unknown"
                    counts = totals.setdefault((method, scenario, kind), Counter())
                    for bucket in (overall, counts):
                        bucket["references"] += 1
                        bucket["tp"] += pred is not None
                        bucket["decoded_matched"] += pred is not None and pred["status"] == "decoded"
                        if ref["text"] is None:
                            continue
                        bucket["known"] += 1
                        if pred is None:
                            bucket["missed_known"] += 1
                            continue
                        bucket["found_known"] += 1
                        if pred["status"] == "decoded":
                            status = "correct" if pred["text"] == ref["text"] else "wrong"
                        else:
                            status = pred["status"]
                        bucket[status] += 1

    rows = []
    for (method, scenario, kind), c in sorted(totals.items()):
        tp, fn = c["tp"], c["references"] - c["tp"]
        detection = scores(tp, c["fp"], fn) if kind == "all" else {
            "tp": tp, "fp": None, "fn": fn,
            "precision": None, "recall": ratio(tp, c["references"]), "f1": None,
        }
        rows.append({
            "method": method, "scenario": scenario, "kind": kind, "references": c["references"],
            **detection, "decoded_matched": c["decoded_matched"],
            "decoded_unmatched": c["decoded_unmatched"] if kind == "all" else None,
            **{name: c[name] for name in ("known", "found_known", "correct", "wrong", "unread", "ambiguous", "missed_known")},
            "correct_among_found_known": ratio(c["correct"], c["found_known"]),
            "correct_among_all_known": ratio(c["correct"], c["known"]),
        })
    return rows


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def validate_output_directory(path, root=OUTPUT_ROOT):
    output = Path(path).resolve()
    root = Path(root).resolve()
    if output == root or not output.is_relative_to(root) or output.exists():
        raise ValueError(f"--output must be a new folder below {root}")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    final = ROOT / "data/output/obb/final"
    parser.add_argument("--dataset", type=Path, default=final / "dataset")
    parser.add_argument("--ml-report", type=Path, default=final / "batch16/test/analysis.json")
    parser.add_argument("--mode", choices=("prepare", "check-files", "yolo-zxing", "compare"), default="compare")
    parser.add_argument("--zdf-root", type=Path, help="Local folder with the original Zivid captures")
    parser.add_argument("--references", type=Path, help="Optional references.json with independently verified readings")
    parser.add_argument("--pilot", metavar="TEST_PNG", help="Run the comparison on one exact frozen test filename")
    parser.add_argument("--compare-preprocessing", action="store_true",
                        help="Also test padded, deskewed, sharpened and combined ZXing reads on the same YOLO boxes")
    parser.add_argument("--output", type=Path, help="New folder under data/reports/zxing_decode/ (except for check-files)")
    args = parser.parse_args(argv)
    if args.mode != "check-files":
        if args.output is None:
            parser.error("--output is required for this mode")
        try:
            output = validate_output_directory(args.output)
        except ValueError as error:
            parser.error(str(error))
    if args.pilot and args.mode != "compare":
        parser.error("--pilot is only for a Zivid API comparison")
    if args.compare_preprocessing and args.mode not in ("yolo-zxing", "compare"):
        parser.error("--compare-preprocessing requires a decoding mode")
    if args.mode in ("check-files", "compare") and args.zdf_root is None:
        parser.error(f"{args.mode} requires --zdf-root")

    try:
        images, provenance = load_test(args.dataset, args.ml_report)
        if args.mode == "check-files":
            find_zdfs(args.zdf_root, images)
            print(f"Verified {len(images)} frozen PNGs and found {len(images)} matching ZDF filenames.")
            return

        template = reference_template(images, provenance)
        if args.mode == "prepare":
            output.mkdir(parents=True)
            write_test_pairs(output / "test_pairs.csv", images)
            write_json(output / "references.json", template)
            print(f"Wrote {len(images)} PNG/ZDF pairs and 245 barcode references to {output}")
            return

        references = load_references(args.references, template)
        if args.pilot:
            if args.pilot not in images:
                raise ValueError("--pilot must name a PNG from the frozen test split.")
            images = {args.pilot: images[args.pilot]}
        zdf_paths = find_zdfs(args.zdf_root, images) if args.mode == "compare" else {}
        with open_scanner(zdf_paths) as scanner:
            frames = {
                name: evaluate_image(sample, references[name], scanner, zdf_paths,
                                     compare_preprocessing=args.compare_preprocessing)
                for name, sample in images.items()
            }
        rows = summarize(frames)
    except (OSError, KeyError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Barcode evaluation failed: {error}\n")

    output.mkdir(parents=True)
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "details.json", {
        "mode": args.mode, "pilot": args.pilot, "image_count": len(images),
        "provenance": provenance, "ml_report_sha256": file_hash(args.ml_report),
        "confidence": CONFIDENCE, "matching_iou": MATCH_IOU, "matching_geometry": "polygon_iou",
        "original_yolo_polygon_scores": scores(*REPORTED_COUNTS), "frames": frames,
    })
    pictures = output / "images"
    pictures.mkdir()
    for name, frame in frames.items():
        write_comparison_image(pictures / f"{Path(name).stem}.jpg", read_pixels(images[name]["file"]), frame["methods"])
    print(f"Evaluated {len(images)} image(s). Summary: {output / 'summary.csv'}")
    print(f"Pictures: {pictures}")


if __name__ == "__main__":
    main()
