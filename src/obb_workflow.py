"""YOLO oriented-box dataset, training and evaluation workflow.

Run ``python -m src.obb_workflow --help`` for the small command-line guide.
Coordinates in the reviewed JSON are four ordered image-pixel corners per box.
"""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import tempfile

import cv2
import numpy as np
import yaml

CLASSES = ("barcode", "label", "parcel")
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_training_map(training_dir):
    """Export Ultralytics' validation mAP scores per epoch for MATLAB."""
    training_dir = Path(training_dir)
    source = training_dir / "results.csv"
    columns = {"epoch": "epoch", "map50": "metrics/mAP50(B)", "map50_95": "metrics/mAP50-95(B)"}
    with source.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        reader.fieldnames = [name.strip() for name in (reader.fieldnames or [])]
        if not set(columns.values()).issubset(reader.fieldnames):
            raise ValueError(f"Missing epoch or validation mAP columns in {source}")
        rows = [{name: row[original] for name, original in columns.items()} for row in reader]

    target = training_dir / "matlab_training_map.csv"
    with tempfile.TemporaryDirectory(dir=training_dir) as temp:
        staged = Path(temp) / target.name
        with staged.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(columns))
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(target)
    return target


def dataset_hashes(root):
    root = Path(root)
    # Ultralytics writes these cache files next to the frozen label folders.
    caches = {f'labels/{subset}.cache' for subset in ('train', 'val', 'test')}
    return {p.relative_to(root).as_posix(): file_hash(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p.relative_to(root).as_posix() != 'manifest.json'
            and p.relative_to(root).as_posix() not in caches}


def verify_dataset(root):
    root = Path(root)
    manifest = root / 'manifest.json'
    if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")) != dataset_hashes(root):
        raise ValueError('Frozen OBB dataset changed or is incomplete. Create a new split.')


def source_identity(source):
    """Compare content and batch identity, not a previous computer's absolute paths."""
    batch = source.get("batch")
    if batch is None:
        batch = source["raw"].replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    return {"batch": batch, "annotation_sha256": source["annotation_sha256"]}


def resolve_device(device):
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@contextmanager
def training_yaml(root):
    """Resolve a moved frozen dataset without changing its manifest or provenance."""
    root = Path(root).resolve()
    config = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    config.update(path=str(root), train="images/train", val="images/val", test="images/test")
    with tempfile.TemporaryDirectory(prefix="obb_dataset_") as temp:
        path = Path(temp) / "data.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        yield path


def read_samples(raw, annotation_file, classes=CLASSES):
    """Validate every image and its reviewed, oriented annotations."""
    raw = Path(raw).resolve()
    records = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
    images = sorted(p for p in raw.rglob("*") if p.suffix.lower() in EXTENSIONS)
    if not images or set(records) != {p.relative_to(raw).as_posix() for p in images}:
        raise ValueError("Raw photos and annotation JSON must contain the same images.")
    samples = []
    for image in images:
        if not image.resolve().is_relative_to(raw):
            raise ValueError(f"Image is outside raw folder: {image}")
        name = image.relative_to(raw).as_posix()
        record = records[name]
        pixels = cv2.imdecode(np.frombuffer(image.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if pixels is None:
            raise ValueError(f"Cannot read image: {name}")
        height, width = pixels.shape[:2]
        if (record.get("width"), record.get("height")) != (width, height):
            raise ValueError(f"Wrong image dimensions: {name}")
        if record.get("reviewed") is not True:
            raise ValueError(f"Review all rotated boxes first: {name}")
        labels = []
        for cls, category in enumerate(classes):
            if not isinstance(record.get(category), list):
                raise ValueError(f"Missing class {category}: {name}")
            for box in record[category]:
                if not isinstance(box, list) or len(box) != 8 or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box
                ):
                    raise ValueError(f"Expected four ordered corners for {category}: {name}")
                points = np.asarray(box, dtype=np.float32).reshape(4, 2)
                if (any(not (0 <= x <= width and 0 <= y <= height) for x, y in points)
                        or not cv2.isContourConvex(points) or cv2.contourArea(points) < 1):
                    raise ValueError(f"Invalid or out-of-bounds rotated box for {category}: {name}")
                edges = np.roll(points, -1, axis=0) - points
                lengths = np.linalg.norm(edges, axis=1)
                if min(lengths) < 1 or any(abs(float(np.dot(edges[i], edges[(i + 1) % 4]))) >
                        .05 * lengths[i] * lengths[(i + 1) % 4] for i in range(4)):
                    raise ValueError(f"Rotated box must be rectangular for {category}: {name}")
                labels.append((cls, [float(v) / (width if i % 2 == 0 else height) for i, v in enumerate(box)]))
        pixel_hash = hashlib.sha256(str(pixels.shape).encode() + pixels.tobytes()).hexdigest()
        samples.append({"name": name, "path": image, "labels": labels, "pixels": pixel_hash})
    return samples


def assign_groups(groups, rng):
    """Assign complete groups to train, validation and test, with at least one each."""
    groups = sorted(groups, key=lambda group: group[0]["name"])
    if len(groups) < 3:
        raise ValueError("At least three independent groups are needed for train, val and test.")
    rng.shuffle(groups)
    holdout_count = max(1, round(len(groups) * .15))
    train_count = len(groups) - 2 * holdout_count
    for index, group in enumerate(groups):
        subset = "train" if index < train_count else "val" if index < train_count + holdout_count else "test"
        for sample in group:
            sample["split"] = subset


def split_dataset(raw, annotation_file, destination, classes=CLASSES, seed=42, batches=None,
                  split_by_recording=False):
    """Freeze a dataset, optionally holding out whole captures from each batch."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError(f"Split already exists; use a new folder: {destination}")
    pairs = batches if batches is not None else [(raw, annotation_file)]
    samples = []
    rng = random.Random(seed)
    recording_splits = {}
    for index, (raw_dir, annotations) in enumerate(pairs):
        batch = read_samples(raw_dir, annotations, classes)
        recordings = {}
        for sample in batch:
            if split_by_recording:
                # Captures share a filename prefix. Only the final frame number changes.
                recording, _, frame = Path(sample["name"]).stem.rpartition("_")
                if not recording or not frame.isdecimal():
                    raise ValueError(f'Expected a capture filename ending in a frame number: {sample["name"]}')
                sample["recording"] = recording
                recordings.setdefault(recording, []).append(sample)
            if batches is not None:
                sample['name'] = f'batch_{index + 1}/{sample["name"]}'
            sample["batch"] = Path(raw_dir).name
        if split_by_recording:
            if len(recordings) < 3:
                raise ValueError(f"{raw_dir}: at least three recordings are needed to represent this batch in every split.")
            assign_groups(recordings.values(), rng)
            for name, group in recordings.items():
                subset = group[0]["split"]
                if recording_splits.setdefault(name, subset) != subset:
                    raise ValueError(f"Recording {name} occurs in more than one split.")
        samples.extend(batch)
    identical_images = {}
    for sample in samples:
        identical_images.setdefault(sample["pixels"], []).append(sample)
    if split_by_recording:
        for group in identical_images.values():
            if len({sample["split"] for sample in group}) > 1:
                raise ValueError(f'Identical photos would cross splits: {", ".join(s["name"] for s in group)}')
        warning = "Whole recordings are held out. The same physical parcels may appear in different recordings."
    else:
        assign_groups(identical_images.values(), rng)
        warning = "Exploratory: related parcels or video frames may appear in different splits."
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="obb_split_") as temp:
        root = Path(temp) / "dataset"
        mapping = {}
        for sample in samples:
            subset = sample["split"]
            # Hash path into the name to avoid collisions between subfolders.
            token = hashlib.sha256(sample["name"].encode()).hexdigest()[:12]
            filename = f'{token}_{Path(sample["name"]).name}'
            image_dir = root / "images" / subset
            label_dir = root / "labels" / subset
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sample["path"], image_dir / filename)
            lines = [f'{cls} ' + ' '.join(f'{v:.8f}' for v in corners) for cls, corners in sample["labels"]]
            (label_dir / (Path(filename).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            mapping[sample["name"]] = {"split": subset, "file": filename, "pixel_sha256": sample["pixels"],
                                       "batch": sample["batch"]}
            if split_by_recording:
                mapping[sample["name"]]["recording"] = sample["recording"]
        (root / "data.yaml").write_text(yaml.safe_dump({"path": ".", "train": "images/train", "val": "images/val", "test": "images/test", "names": dict(enumerate(classes))}, sort_keys=False))
        sources = [{"batch": Path(raw_dir).name,
                    "annotation_sha256": file_hash(annotation)} for raw_dir, annotation in pairs]
        (root / "split.json").write_text(json.dumps({"seed": seed, "warning": warning, "sources": sources,
                                                     "classes": list(classes), "images": mapping}, indent=2) + "\n")
        (root / 'manifest.json').write_text(json.dumps(dataset_hashes(root), indent=2) + '\n')
        root.rename(destination)
    return mapping


def open_obb_model(path):
    """Load only an existing local OBB checkpoint, never an automatic download."""
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"Local OBB weights not found: {path}")
    from ultralytics import YOLO
    model = YOLO(str(path))
    if model.task != "obb":
        raise ValueError("These weights are not a YOLO OBB model. Choose local OBB weights.")
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate YOLO rotated bounding boxes.")
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split", help="Freeze a reviewed OBB dataset")
    split.add_argument("--raw")
    split.add_argument("--annotations", help="Path to reviewed OBB JSON")
    split.add_argument('--batch', action='append', nargs=2, metavar=('RAW', 'ANNOTATIONS'), help='Repeat for each batch in one model')
    split.add_argument("--dataset", required=True, help="New temporary dataset folder")
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--split-by-recording", action="store_true", help="Hold out complete recordings from each batch")
    split.add_argument('--classes', nargs='+', choices=CLASSES, default=list(CLASSES), help='Enabled classes, in model order')
    for command in ("train", "val", "test", "predict"):
        sub = commands.add_parser(command)
        sub.add_argument("--weights", required=True, help="Existing local YOLO OBB .pt file")
        sub.add_argument("--output", required=True, help="Results directory")
        sub.add_argument("--device", default="cpu")
        sub.add_argument("--imgsz", type=int, default=1280)
        if command == "predict":
            sub.add_argument("--source", required=True)
            sub.add_argument("--confidence", type=float, default=.25)
        else:
            sub.add_argument("--dataset", required=True, help="Frozen OBB dataset folder")
        if command in ("val", "test"):
            if command == 'val':
                sub.add_argument("--confidence", type=float, default=.25)
                sub.add_argument("--iou", type=float, default=.5)
                sub.add_argument("--select-confidence", action="store_true", help="Choose confidence by F1 on validation")
            else:
                sub.add_argument('--threshold-from', required=True, help='analysis.json from validation of the same model and dataset')
        if command == "train":
            sub.add_argument("--epochs", type=int, default=30)
            sub.add_argument("--batch", type=int, default=4)
            sub.add_argument("--patience", type=int, default=10)
            sub.add_argument("--seed", type=int, default=0, help="Training seed; independent of split seed")
            sub.add_argument("--workers", type=int, default=0, help="Data-loader workers (0 is portable)")
    args = parser.parse_args(argv)
    if args.command == "split":
        if len(set(args.classes)) != len(args.classes):
            raise ValueError('Each enabled class must be listed once.')
        if bool(args.batch) == bool(args.raw or args.annotations) or (not args.batch and not (args.raw and args.annotations)):
            raise ValueError('Use --raw and --annotations together, or one or more --batch RAW ANNOTATIONS pairs.')
        result = split_dataset(args.raw, args.annotations, args.dataset, classes=args.classes, seed=args.seed,
                               batches=args.batch, split_by_recording=args.split_by_recording)
        print(f"Saved frozen split for {len(result)} images in {args.dataset}.")
        return
    args.device = resolve_device(args.device)
    model = open_obb_model(args.weights)
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError(f"Output already exists; choose a new folder: {output}")
    common = dict(project=str(output.parent), name=output.name, exist_ok=False, device=args.device, imgsz=args.imgsz)
    if args.command == "predict":
        source = Path(args.source).resolve()
        if not source.exists():
            raise ValueError(f"Image source does not exist: {source}")
        model.predict(source=str(source), conf=args.confidence, save=True, save_txt=True, save_conf=True, **common)
    else:
        dataset = Path(args.dataset).resolve() / "data.yaml"
        if not dataset.is_file():
            raise ValueError(f"Frozen dataset not found: {dataset}")
        verify_dataset(dataset.parent)
        if args.command == "train":
            train_classes = {int(line.split()[0]) for label in (dataset.parent / 'labels' / 'train').glob('*.txt')
                             for line in label.read_text(encoding="utf-8").splitlines() if line.strip()}
            expected_classes = set(range(len(yaml.safe_load(dataset.read_text(encoding="utf-8"))['names'])))
            if train_classes != expected_classes:
                raise ValueError('Training split must contain at least one example of every enabled class.')
            with training_yaml(dataset.parent) as resolved:
                model.train(data=str(resolved), epochs=args.epochs, batch=args.batch,
                            patience=args.patience, seed=args.seed, workers=args.workers, **common)
            export_training_map(output)
        else:
            names = yaml.safe_load(dataset.read_text(encoding="utf-8"))["names"]
            expected = list(names.values()) if isinstance(names, dict) else names
            actual = [model.names[i] for i in range(len(model.names))]
            if actual != expected:
                raise ValueError("Model classes do not match this dataset; use weights trained for these classes.")
            provenance = {'model_sha256': file_hash(args.weights), 'dataset_sha256': file_hash(dataset.parent / 'manifest.json')}
            if args.command == 'test':
                selected = json.loads(Path(args.threshold_from).read_text(encoding="utf-8"))
                if selected.get('split') != 'val' or selected.get('provenance') != provenance:
                    raise ValueError('Test requires the validation analysis.json for these exact weights and dataset.')
                args.confidence, args.iou = selected['confidence'], selected['iou']
            from src.obb_evaluation import make_report
            make_report(model, dataset.parent, args.command, output, confidence=args.confidence,
                        iou=args.iou, imgsz=args.imgsz, device=args.device, provenance=provenance,
                        select_confidence=getattr(args, 'select_confidence', False))
    print(f"Results saved in {output}")


if __name__ == "__main__":
    main()
