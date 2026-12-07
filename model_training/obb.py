"""User-facing commands for the oriented bounding box (OBB) project.

Start here when reading the code: main() loads obb.yaml, checks the inputs,
and chooses a command. Training and inference run in src/obb_workflow.py.
See docs/code_guide.md for a walkthrough.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parent

import yaml


def resolve_weights(config, run_output, *, explicit=None, initialization=False):
    """Model config paths belong to the module, independently of private data paths."""
    if explicit is not None:
        return Path(explicit).resolve()
    if initialization:
        return (ROOT / config["weights"]).resolve()
    checkpoint = run_output / "training/weights/best.pt"
    if checkpoint.is_file():
        return checkpoint
    if config.get("trained_weights"):
        return (ROOT / config["trained_weights"]).resolve()
    return checkpoint


def prediction_directory(run_output, pretrained=False):
    """Use a new child directory for every prediction, preserving earlier output."""
    group = "pretrained_predictions" if pretrained else "predictions"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return run_output / group / f"{timestamp}_{uuid4().hex[:8]}"


def parse_arguments():
    """Read CLI options and reject combinations before touching project files."""
    parser = argparse.ArgumentParser(description="Rotated-box review, training and analysis")
    parser.add_argument("command", choices=["gallery", "split", "train", "validate", "test", "predict", "compare", "check", "analyze"],
                        help="train runs training, confidence selection on validation, then test")
    parser.add_argument("--confidence", type=float, help="Confidence for validation or prediction")
    parser.add_argument("--select-confidence", action="store_true", help="Choose confidence by F1 on validation")
    parser.add_argument("--pretrained", action="store_true", help="Predict with the original OBB model")
    parser.add_argument("--against", help="Other run name for a test comparison")
    parser.add_argument("--config", type=Path, help="Configuration file (default: obb.yaml)")
    parser.add_argument("--data-root", type=Path, help="Folder containing private data/ and experiment outputs (default: repository root)")
    parser.add_argument("--run-name", help="Override experiment name without editing YAML")
    parser.add_argument("--device", help="cpu, mps, CUDA index such as 0, or auto")
    parser.add_argument("--source", type=Path, help="Prediction image or directory")
    parser.add_argument("--weights", type=Path, help="Checkpoint for prediction/validation/test, or initialization for training")
    parser.add_argument("--dataset", type=Path, help="Frozen dataset folder; overrides the configured dataset location")
    parser.add_argument("--output", type=Path, help="New output folder for predict/validate/test; existing folders are protected")
    parser.add_argument("--threshold-from", type=Path, help="Test: validation analysis.json for these exact weights and dataset")
    args = parser.parse_args()
    if args.select_confidence and args.command != "validate":
        parser.error("Use --select-confidence with validate.")
    if args.output is not None and args.command not in ("predict", "validate", "test"):
        parser.error("--output is only available for predict, validate and test.")
    if args.output is not None and args.output.exists():
        parser.error(f"Output already exists; choose a new folder: {args.output}")
    if args.threshold_from is not None and args.command != "test":
        parser.error("--threshold-from is only available for test.")
    if args.weights is not None and args.command not in ("predict", "train", "validate", "test"):
        parser.error("--weights is only available for train, predict, validate and test.")
    if args.pretrained and (args.command != "predict" or args.weights is not None):
        parser.error("--pretrained is only available for predict and cannot be combined with --weights.")
    if args.dataset is not None and args.command not in ("split", "train", "validate", "test", "check"):
        parser.error("--dataset is only available for split, train, validate, test and check.")
    return parser, args


def simple_folder_name(value):
    """Accept one folder name, never a path or a parent-directory reference."""
    return isinstance(value, str) and bool(value) and value not in (".", "..") and Path(value).name == value


def main():
    parser, args = parse_arguments()
    config = yaml.safe_load((args.config or ROOT / "obb.yaml").read_text(encoding="utf-8"))
    asset_root = (args.data_root or ROOT.parent).resolve()
    if args.run_name:
        config["run_name"] = args.run_name
    if args.device:
        config["device"] = args.device
    batches, classes = config["batches"], config["classes"]
    if not batches or len(set(batches)) != len(batches) or any(
            not simple_folder_name(b) for b in batches):
        parser.error("Choose one or more different batch folder names in obb.yaml.")
    if not classes or len(set(classes)) != len(classes) or set(classes) - {"barcode", "label", "parcel"}:
        parser.error("Choose any non-empty subset of barcode, label and parcel in obb.yaml.")
    run = config["run_name"]
    if not simple_folder_name(run):
        parser.error("run_name must be a simple folder name.")
    dataset_name = config["dataset_name"]
    if not simple_folder_name(dataset_name):
        parser.error("dataset_name must be a simple folder name.")
    # A frozen dataset contains the same train/validation/test images for every run.
    if args.dataset:
        data = args.dataset.resolve()
    else:
        data = asset_root / "data/output/obb/datasets" / dataset_name
    output = asset_root / "data/output/obb" / run
    initialization = resolve_weights(config, output, initialization=True,
                                     explicit=args.weights if args.command == "train" else None)
    if args.command == "train":
        # After training, evaluate the newly trained checkpoint, not its starting weights.
        model = output / "training/weights/best.pt"
    else:
        model = resolve_weights(config, output, explicit=args.weights)
    def source(batch):
        """Original images for one named batch."""
        return asset_root / "data/raw" / batch

    def annotations(batch):
        """Manually reviewed boxes belonging to that batch."""
        return asset_root / "data/annotated" / batch / "obb/annotations.json"

    if args.command == "analyze":
        from src.obb_analysis import analyze_runs
        runs = [output]
        if args.against:
            if not simple_folder_name(args.against):
                parser.error("--against must be a simple run name")
            runs.append(output.parent / args.against)
        analyze_runs(runs, output / "analysis")
        return

    if args.command == "check":
        from src.obb_workflow import read_samples, verify_dataset
        if args.dataset is not None:
            verify_dataset(data)
            print(f"Frozen dataset verified: {data}")
            return
        missing = [p for batch in batches for p in (source(batch), annotations(batch)) if not p.exists()]
        weight_file = initialization
        if not weight_file.is_file():
            missing.append(weight_file)
        if missing:
            parser.error("Missing local assets (see docs/data.md):\n" + "\n".join(map(str, missing)))
        for batch in batches:
            print(f"{batch}: {len(read_samples(source(batch), annotations(batch), classes))} reviewed images")
        if data.exists():
            verify_dataset(data)
            print(f"Frozen dataset verified: {data}")
        else:
            print("No frozen dataset yet. Run split once before training.")
        print(f"Pretrained weights: {weight_file}")
        return

    if args.command == "gallery":
        from src.obb_gallery import build_gallery
        for batch in batches:
            # Draw copies next to the new OBB JSON. Clean photos remain in raw/.
            build_gallery(source(batch), annotations(batch), asset_root / "tmp/obb_review" / batch,
                          annotations(batch).parent)
        return

    if args.command == "compare":
        from src.obb_evaluation import scores
        other = args.against
        if not simple_folder_name(other) or other == run:
            parser.error("Use compare --against OTHER_RUN with a different simple run name.")
        reports = [json.loads((asset_root / "data/output/obb" / name / "test/analysis.json").read_text(encoding="utf-8"))
                   for name in (run, other)]
        if (any(r.get("split") != "test" for r in reports)
                or reports[0]["provenance"]["dataset_sha256"] != reports[1]["provenance"]["dataset_sha256"]
                or reports[0]["iou"] != reports[1]["iou"]
                or set(reports[0]["classes"]) != set(reports[1]["classes"])):
            raise ValueError("Compare only test reports from the same frozen dataset, classes and IoU threshold.")
        rows = []
        for name, report in zip((run, other), reports):
            for cls, values in report["classes"].items():
                tp, fp, fn = (values[k] for k in ("tp", "fp", "fn"))
                metrics = scores(tp, fp, fn)
                rows.append(f"<tr><td>{html.escape(name)}</td><td>{html.escape(cls)}</td><td>{report['confidence']:.3f}</td><td>{tp}</td><td>{fp}</td><td>{fn}</td><td>{metrics['precision']:.3f}</td><td>{metrics['recall']:.3f}</td><td>{metrics['f1']:.3f}</td></tr>")
        target = output / f"comparison_{other}" / "index.html"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('<!doctype html><meta charset="utf-8"><title>OBB model comparison</title>'
                          '<h1>OBB test comparison</h1><p>Same frozen test dataset. Confidence is fixed during each model’s validation and reused for its test. '
                          'Counts use exact oriented polygon IoU.</p><table border="1" cellpadding="6"><tr><th>Run</th><th>Class</th><th>Confidence</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th><th>F1</th></tr>'
                          + ''.join(rows) + '</table>', encoding="utf-8")
        print(f"Saved {target}")
        return

    if args.command in ("train", "validate", "test") and (data / "split.json").is_file():
        split_info = json.loads((data / "split.json").read_text(encoding="utf-8"))
        from src.obb_workflow import source_identity
        sources = [source_identity(item) for item in split_info.get("sources", [])]
        if [item["batch"] for item in sources] != batches or split_info.get("classes") != classes:
            raise ValueError("Batches or classes changed after splitting. Choose a matching configuration or a new dataset_name.")
        for batch, saved in zip(batches, sources):
            master = annotations(batch)
            # Evaluation can use only a frozen dataset with its labels; source JSON is optional.
            if not master.is_file() and args.command != "train":
                continue
            if not master.is_file():
                raise ValueError(f"Training source annotations not found: {master}")
            if hashlib.sha256(master.read_bytes()).hexdigest() != saved["annotation_sha256"]:
                raise ValueError("Annotations changed after splitting. Choose a new dataset_name and split again.")

    def run_stage(stage, arguments):
        """Run one workflow step using the same Python environment as this script."""
        command = [sys.executable, "-m", "src.obb_workflow", stage, *arguments]
        if stage != "split":
            command += ["--device", str(config["device"]), "--imgsz", str(config["imgsz"])]
        result = subprocess.run(command, cwd=ROOT, check=False)
        if result.returncode:
            raise SystemExit(result.returncode)

    def evaluate(stage, select_confidence=False):
        """Validation chooses a threshold; test reuses it without tuning on test images."""
        destination = args.output.resolve() if args.output else output / stage
        arguments = ["--weights", str(model), "--dataset", str(data), "--output", str(destination)]
        if stage == "val":
            confidence = config["confidence"] if args.confidence is None else args.confidence
            arguments += ["--confidence", str(confidence), "--iou", str(config["iou"])]
            if select_confidence:
                arguments.append("--select-confidence")
        else:
            # The test stage checks the weights and split before reading the saved thresholds.
            if args.threshold_from:
                validation_report = args.threshold_from.resolve()
            else:
                validation_report = output / "val/analysis.json"
            arguments += ["--threshold-from", str(validation_report)]
        run_stage(stage, arguments)

    if args.command == "split":
        arguments = ["--dataset", str(data), "--seed", str(config["seed"]), "--classes", *classes]
        if config.get("split_by_recording", False):
            arguments.append("--split-by-recording")
        for batch in batches:
            arguments += ["--batch", str(source(batch)), str(annotations(batch))]
        run_stage("split", arguments)
    elif args.command == "train":
        for stage in ("training", "val", "test"):
            if (output / stage).exists():
                parser.error(f"Results already exist in {output / stage}. Choose a new run_name in obb.yaml.")
        train = config["training"]
        run_stage("train", ["--weights", str(initialization), "--dataset", str(data),
                            "--output", str(output / "training"), "--epochs", str(train["epochs"]),
                            "--batch", str(train["batch"]), "--patience", str(train["patience"]),
                            "--seed", str(train.get("seed", 0)), "--workers", str(train.get("workers", 0))])
        print("Training finished. Selecting confidence on the validation set.", flush=True)
        evaluate("val", select_confidence=True)
        print("Validation finished. Testing with the saved thresholds.", flush=True)
        evaluate("test")
    elif args.command == "validate":
        evaluate("val", select_confidence=args.select_confidence)
    elif args.command == "test":
        evaluate("test")
    else:
        if args.source is None and len(batches) != 1:
            parser.error("For prediction, select one batch in obb.yaml.")
        weights = resolve_weights(config, output, explicit=args.weights, initialization=args.pretrained)
        destination = args.output.resolve() if args.output else prediction_directory(output, args.pretrained)
        if args.pretrained:
            print("The pretrained OBB model uses aerial-image classes, not our three classes.", flush=True)
        confidence = config["confidence"] if args.confidence is None else args.confidence
        run_stage("predict", ["--weights", str(weights), "--source", str(args.source.resolve() if args.source else source(batches[0])),
                              "--output", str(destination),
                              "--confidence", str(confidence)])


if __name__ == "__main__":
    main()
