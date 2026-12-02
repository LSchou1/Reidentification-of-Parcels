"""Exercise real data boundaries and the complete lifecycle without expensive ML."""

from copy import deepcopy
import csv
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest
import yaml

import workflow
from src.barcode_dataset import label_path, read_annotations
from src.workflow_data import dataset_directory, frozen_dataset, inspection_samples, prepare_photos, related_groups, save_json, split_photos
import src.workflow_reports as reports


CLASSES = ["barcode", "label", "parcel"]
RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


@pytest.fixture
def batch(tmp_path):
    source, project = tmp_path / "raw/batch", tmp_path / "annotated/batch"
    for group in range(10):
        for frame in range(2):
            image = source / f"physical_{group}" / f"frame_{frame}.png"
            image.parent.mkdir(parents=True, exist_ok=True)
            # Similar-looking, independently generated photos must stay independent.
            pixels = np.full((80, 100, 3), 90 + group * 2 + frame, np.uint8)
            cv2.imwrite(str(image), pixels)
    prepare_photos(source, project, tmp_path / "tmp/batch", CLASSES)
    coordinates = json.loads((project / "annotations.json").read_text())
    for record in coordinates.values():
        record.update(reviewed=True, barcode=[[40, 32, 60, 48]],
                      label=[[25, 20, 75, 60]], parcel=[[5, 4, 95, 76]])
    save_json(project / "annotations.json", coordinates)
    return source, project, tmp_path / "tmp/batch", tmp_path / "output/batch"


def test_prepare_keeps_independent_clean_copies_and_no_fake_annotations(tmp_path):
    source, project = tmp_path / "input", tmp_path / "project"
    source.mkdir()
    image = source / "photo.png"
    cv2.imwrite(str(image), np.full((10, 12, 3), 80, np.uint8))
    prepare_photos(source, project, tmp_path / "tmp/batch", CLASSES)
    output = tmp_path / "output/batch"
    temporary = tmp_path / "tmp/batch"
    assert sorted(p.name for p in project.iterdir()) == ["annotations.json"]
    assert image.exists()
    assert json.loads((project / "annotations.json").read_text())["photo.png"]["reviewed"] is False
    with pytest.raises(ValueError, match="Missing group"):
        split_photos(source, project, temporary, output, RATIOS, 42, CLASSES)


def test_transitive_parcel_ids_and_duplicate_pixels_are_kept_together(tmp_path):
    records = [{"image": name, "pixel_sha256": fingerprint} for name, fingerprint in
               [("a", "a"), ("both", "b"), ("b", "c"), ("copy", "a"), ("lookalike", "d")]]
    groups = tmp_path / "groups.csv"
    groups.write_text("image,group\na,parcel_A\nboth,parcel_A|parcel_B\nb,parcel_B\ncopy,other\nlookalike,different_parcel\n")
    components = related_groups(records, list(csv.DictReader(groups.open())))
    assert sorted(map(sorted, components)) == [["a", "b", "both", "copy"], ["lookalike"]]


def test_group_split_and_class_toggle_preserve_assignments_and_master_boxes(batch):
    source, project, temporary, output = batch
    originals = {p: p.read_bytes() for p in source.rglob("*.png")}
    split_photos(source, project, temporary, output, RATIOS, 42, CLASSES)
    all_data, _ = frozen_dataset(temporary, CLASSES)
    assigned = {sample["path"].parts[-2]: split for split, samples in all_data["splits"].items() for sample in samples}
    assert len(assigned) == 10
    assert all(len({split for split, samples in all_data["splits"].items() for s in samples if s["path"].parts[-2] == group}) == 1 for group in assigned)
    plan = (output / "dataset_split.json").read_bytes()
    # Remove label and reorder the remaining classes: output IDs must be remapped.
    active = ["parcel", "barcode"]
    split_photos(source, project, temporary, output, RATIOS, 42, active)
    view, _ = frozen_dataset(temporary, active)
    assert view["names"] == active
    for split, samples in view["splits"].items():
        for sample in samples:
            assert assigned[sample["path"].parts[-2]] == split
            annotations = read_annotations(label_path(sample["path"]), 100, 80, active)
            assert [a["class"] for a in annotations] == ["barcode", "parcel"]
            assert label_path(sample["path"]).read_text().splitlines()[0].startswith("1 ")
    assert (output / "dataset_split.json").read_bytes() == plan
    assert all(r["parcel"] == [[5, 4, 95, 76]] for r in json.loads((project / "annotations.json").read_text()).values())
    assert all(p.is_file() and (p.suffix == ".png" or p.name == "annotations.json") for p in project.iterdir())
    assert all(p.read_bytes() == content for p, content in originals.items())


def test_frozen_split_rejects_annotation_edits_and_seed_changes(batch):
    source, project, temporary, output = batch
    split_photos(source, project, temporary, output, RATIOS, 42, CLASSES)
    with pytest.raises(ValueError, match="frozen"):
        split_photos(source, project, temporary, output, RATIOS, 10, CLASSES)
    data, _ = frozen_dataset(temporary, CLASSES)
    label_path(data["splits"]["train"][0]["path"]).write_text("")
    with pytest.raises(ValueError, match="Frozen image or annotation changed"):
        frozen_dataset(temporary, CLASSES)


def test_single_connected_collection_cannot_be_randomly_split(batch):
    source, project, temporary, output = batch
    path = project / "annotations.json"
    coordinates = json.loads(path.read_text())
    for record in coordinates.values():
        record["group"] = "one_physical_parcel"
    save_json(path, coordinates)
    with pytest.raises(ValueError, match="at least 3 independent"):
        split_photos(source, project, temporary, output, RATIOS, 42, CLASSES)
    assert not dataset_directory(temporary, CLASSES).exists()


def test_missing_annotation_cannot_be_treated_as_a_negative(batch):
    source, project, temporary, output = batch
    path = project / "annotations.json"
    coordinates = json.loads(path.read_text())
    next(iter(coordinates.values()))["reviewed"] = False
    save_json(path, coordinates)
    with pytest.raises(ValueError, match="Missing annotation"):
        split_photos(source, project, temporary, output, RATIOS, 42, CLASSES)


def configuration(tmp_path, project, temporary, output):
    config = yaml.safe_load(Path("workflow.yaml").read_text())
    config.pop("batches", None)  # These fixtures exercise legacy explicit paths.
    config["split_mode"] = "grouped"
    config["annotations"] = str(project)
    config["output"] = str(output)
    config["temporary"] = str(temporary)
    for key in ("barcode_weights", "world_weights"):
        weights = tmp_path / f"{key}.pt"
        weights.write_bytes(key.encode())
        config[key] = str(weights)
    return config


def test_batch_selection_routes_same_named_images_and_reports_separately(tmp_path, monkeypatch):
    config = yaml.safe_load(Path("workflow.yaml").read_text())
    config["batches"] = ["delivery_A", "delivery_B"]
    for name in [*config["batches"], "not_selected"]:
        photo = tmp_path / "data/raw" / name / "photo.png"
        photo.parent.mkdir(parents=True)
        cv2.imwrite(str(photo), np.full((80, 100, 3), 50 + len(name), np.uint8))
    for key in ("barcode_weights", "world_weights"):
        weights = tmp_path / config[key]
        weights.parent.mkdir(exist_ok=True)
        weights.write_bytes(key.encode())
    config_path = tmp_path / "workflow.yaml"
    config_path.write_text(yaml.safe_dump(config))
    selected = workflow.batch_configs(workflow.read_config(config_path))
    assert [c["batch"] for c in selected] == config["batches"]
    assert [Path(c["output"]) for c in selected] == [tmp_path / "data/output" / name for name in config["batches"]]
    assert workflow.main(["--config", str(config_path), "prepare"]) == 0
    for name in config["batches"]:
        path = tmp_path / "data/annotated" / name / "annotations.json"
        coordinates = json.loads(path.read_text())
        coordinates["photo.png"].update(reviewed=True, parcel=[[0, 0, 100, 80]])
        if name == "delivery_A":
            coordinates["photo.png"]["barcode"] = [[10, 10, 30, 20]]
        save_json(path, coordinates)
    assert not (tmp_path / "data/annotated/not_selected").exists()
    calls = []

    def predict(samples, names, settings, kind):
        calls.append(settings["batch"])
        assert len(samples) == 1 and samples[0]["path"].parent.name == settings["batch"]
        return {"model": {"kind": kind}, "settings": {}, "images": [
            {**{key: s[key] for key in ("image", "sha256", "width", "height")},
             "detections": [{**a, "confidence": 0.9} for a in s["annotations"]]} for s in samples]}

    monkeypatch.setattr(reports, "predict_boxes", predict)
    assert workflow.main(["--config", str(config_path), "inspect", "--confidence", "0.05"]) == 0
    assert calls == config["batches"]
    for name, expected in [("delivery_A", 1), ("delivery_B", 0)]:
        output = tmp_path / "data/output" / name
        report = json.loads((output / "inference/evaluation.json").read_text())
        assert report["per_class"]["barcode"]["tp"] == expected
        assert report["per_class"]["parcel"]["tp"] == 1
        assert len(report["images"]) == 1
        assert (output / "inference/index.html").is_file()
        assert (output / "index.html").is_file()
    from src.export_annotation_gallery import main as gallery
    gallery(["--config", str(config_path)])
    for name in config["batches"]:
        assert (tmp_path / "data/annotated" / name / "photo.jpg").is_file()
        assert (tmp_path / "tmp" / name / "annotation_review/index.html").is_file()


def test_single_image_example_saves_under_the_matching_selected_batch(tmp_path, monkeypatch):
    from src.simple_ml_example import ParcelDetector

    config = yaml.safe_load(Path("workflow.yaml").read_text())
    config["batches"] = ["delivery_A", "delivery_B"]
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(config))
    photo = tmp_path / "data/raw/delivery_B/photo.png"
    photo.parent.mkdir(parents=True)
    cv2.imwrite(str(photo), np.full((20, 30, 3), 100, np.uint8))
    detector = ParcelDetector(path)
    monkeypatch.setattr(detector, "findObjects", lambda filepath, pixels: [])
    assert detector.detectImage(photo) == []
    assert (tmp_path / "data/output/delivery_B/example/photo.jpg").is_file()
    assert not (tmp_path / "data/output/delivery_A").exists()
    with pytest.raises(ValueError, match="inside one selected raw batch"):
        detector.detectImage(tmp_path / "outside.png")


@pytest.fixture
def multiple_batches(tmp_path):
    config = yaml.safe_load(Path("workflow.yaml").read_text())
    config.update(batches=["delivery_A", "delivery_B"], run_name="shared_01", device="cpu", split_mode="exploratory")
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(config))
    for key in ("barcode_weights", "world_weights"):
        weights = tmp_path / config[key]
        weights.parent.mkdir(exist_ok=True)
        weights.write_bytes(key.encode())
    for batch_index, name in enumerate(config["batches"]):
        source = tmp_path / "data/raw" / name
        source.mkdir(parents=True)
        for number in range(10):
            cv2.imwrite(str(source / f"photo_{number:02}.png"),
                        np.full((80, 100, 3), 40 + batch_index * 30 + number, np.uint8))
    workflow.main(["--config", str(path), "prepare"])
    for name in config["batches"]:
        annotations = tmp_path / "data/annotated" / name / "annotations.json"
        coordinates = json.loads(annotations.read_text())
        for image, record in coordinates.items():
            record.update(reviewed=True, group=f"{name}_{image}", parcel=[[0, 0, 100, 80]],
                          barcode=[[10, 10, 30, 20]] if name == "delivery_A" else [],
                          label=[[5, 5, 50, 40]] if name == "delivery_B" else [])
        save_json(annotations, coordinates)
    return path


@pytest.mark.parametrize("split_mode", ["exploratory", "grouped"])
def test_selected_batches_train_one_model_and_share_the_full_analysis(multiple_batches, monkeypatch, split_mode):
    path = multiple_batches
    settings = yaml.safe_load(path.read_text())
    settings["split_mode"] = split_mode
    path.write_text(yaml.safe_dump(settings))
    config = workflow.read_config(path)
    shared = workflow.model_config(config)
    assert Path(shared["output"]) == path.parent / "data/output/combined"
    assert workflow.main(["--config", str(path), "split"]) == 0
    combined, _ = frozen_dataset(shared["temporary"], CLASSES, split_mode)
    # Identical filenames are kept separate by batch; old test images stay test.
    for batch in workflow.batch_configs(config):
        original, _ = frozen_dataset(batch["temporary"], CLASSES, split_mode)
        for split in ("train", "val", "test"):
            expected = {f"images/{split}/{batch['batch']}/{Path(s['image']).relative_to('images/' + split)}" for s in original["splits"][split]}
            assert expected <= {s["image"] for s in combined["splits"][split]}
    calls, trained = [], []

    def predict(samples, names, settings, kind, weights):
        calls.append((kind, [s["image"] for s in samples]))
        assert all(any(f"/{b}/" in s["image"] for s in samples) for b in config["batches"])
        return {"model": {"kind": kind, "weights": reports.model_files(settings, kind, weights)},
                "settings": {}, "images": [{**{k: s[k] for k in ("image", "sha256", "width", "height")},
                "detections": [{**a, "confidence": 0.9} for a in s["annotations"]]} for s in samples]}

    def train(args):
        trained.append(args)
        checkpoint = args.output / "detector/weights/best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"one shared model")
        return {"trained_weights": {"sha256": workflow.sha256(checkpoint)}}

    def write(result, samples, output):
        save_json(output / "evaluation.json", result)
        (output / "index.html").write_text("<h1>Analysis</h1>")

    monkeypatch.setattr(reports, "predict_boxes", predict)
    monkeypatch.setattr(reports, "write_report", write)
    monkeypatch.setattr(workflow, "run_training", train)
    for command in ["baseline", "train", "validate", "test"]:
        assert workflow.main(["--config", str(path), command]) == 0
    assert len(trained) == 1
    assert [kind for kind, _ in calls] == ["baseline", "finetuned", "baseline", "finetuned"]
    assert workflow.require_trained_model(shared).read_bytes() == b"one shared model"
    run = workflow.run_directory(shared)
    result = json.loads((run / "finetuned_test/evaluation.json").read_text())
    validation = json.loads((run / "finetuned_val/evaluation.json").read_text())
    assert result["settings"]["confidence"] == validation["settings"]["confidence"]
    assert "One shared model" in result["notes"][0]
    assert (run / "comparison/index.html").is_file()
    assert (run / "comparison/comparison.csv").is_file()
    # A batch without labels still belongs in the shared dataset, but cannot
    # accidentally be trained alone with that absent class enabled.
    first = workflow.batch_configs(config)[0]
    with pytest.raises(ValueError, match="lacks a configured class"):
        split_photos(first["input"], first["annotations"], first["temporary"], first["output"], RATIOS, 42, CLASSES, split_mode)


def test_combined_split_rebuilds_and_class_toggles_keep_test_images(multiple_batches):
    settings = workflow.read_config(multiple_batches)
    shared = workflow.model_config(settings)
    workflow.split_selected(shared)
    original, original_hash = frozen_dataset(shared["temporary"], CLASSES, "exploratory")
    expected = {split: [s["image"] for s in samples] for split, samples in original["splits"].items()}
    changed = {**shared, "classes": ["parcel", "barcode"]}
    workflow.split_selected(changed)
    filtered, _ = frozen_dataset(changed["temporary"], changed["classes"], "exploratory")
    assert {split: [s["image"] for s in samples] for split, samples in filtered["splits"].items()} == expected
    # tmp/ really is disposable: both source and combined views rebuild identically.
    shutil.rmtree(multiple_batches.parent / "tmp")
    workflow.split_selected(shared)
    assert frozen_dataset(shared["temporary"], CLASSES, "exploratory")[1] == original_hash
    # Removing one of the pooled sources without a new run must be rejected too.
    selected = deepcopy(shared)
    selected["source_batches"] = shared["source_batches"][:1]
    with pytest.raises(ValueError, match="new run_name"):
        workflow.split_selected(selected)


def test_combining_batches_rejects_a_duplicate_in_old_train_and_new_test(multiple_batches):
    shared = workflow.model_config(workflow.read_config(multiple_batches))
    workflow.split_selected(shared)
    first, second = shared["source_batches"]
    first_data, _ = frozen_dataset(first["temporary"], CLASSES, "exploratory")
    second_data, _ = frozen_dataset(second["temporary"], CLASSES, "exploratory")
    old_train = first_data["splits"]["train"][0]
    new_test = second_data["splits"]["test"][0]
    new_raw = Path(second["input"]) / Path(new_test["image"]).relative_to("images/test")
    shutil.copy2(old_train["path"], new_raw)
    shutil.rmtree(second["temporary"])
    shutil.rmtree(second["output"])
    with pytest.raises(ValueError, match="Data leakage between batches"):
        workflow.split_selected({**shared, "run_name": "duplicate_check", "temporary": shared["temporary"] + "_check"})


@pytest.mark.parametrize("names", [[], "next_batch", ["same", "same"], ["../other"], ["a/b"], [None], [["nested"]]])
def test_invalid_batch_selection_is_rejected(tmp_path, names):
    config = yaml.safe_load(Path("workflow.yaml").read_text())
    config["batches"] = names
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="batches must"):
        workflow.read_config(path)


def test_batches_require_separate_template_paths(tmp_path):
    config = yaml.safe_load(Path("workflow.yaml").read_text())
    config["output"] = "data/output/shared"
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="keep.*batch"):
        workflow.read_config(path)


def test_choose_confidence_uses_all_scores_and_can_keep_a_simple_tied_value():
    samples = [{"image": "a", "annotations": [{"class": "barcode", "xyxy": [0, 0, 10, 10]}],
                "predictions": [{"class": "barcode", "xyxy": [0, 0, 10, 10], "confidence": 0.5321},
                                {"class": "barcode", "xyxy": [30, 30, 40, 40], "confidence": 0.3142}]}]
    chosen, rows = reports.choose_confidence(samples, ["barcode"], 0.001, 0.5)
    assert chosen == 0.35
    assert 0.3142 in [row["confidence"] for row in rows]
    assert max(row["f1"] for row in rows) == 1


def test_unsplit_inspection_html_includes_all_classes_and_reuses_predictions(batch, tmp_path, monkeypatch):
    source, project, temporary, output = batch
    coordinates_path = project / "annotations.json"
    coordinates = json.loads(coordinates_path.read_text())
    for record in coordinates.values():
        record["group"] = ""  # Inspection must not require or invent split groups.
    save_json(coordinates_path, coordinates)
    original = coordinates_path.read_bytes()
    config = configuration(tmp_path, project, temporary, output)
    config["input"] = str(source)
    config_path = tmp_path / "workflow.yaml"
    config_path.write_text(yaml.safe_dump(config))
    calls = []

    def predict(samples, names, settings, kind):
        calls.append(len(samples))
        assert names == CLASSES and kind == "baseline"
        assert all(s["path"].is_relative_to(source) for s in samples)
        return {"model": {"kind": kind}, "settings": {}, "images": [
            {**{key: s[key] for key in ("image", "sha256", "width", "height")},
             "detections": [{**a, "confidence": {"barcode": 0.9, "label": 0.04, "parcel": 0.08}[a["class"]]}
                            for a in s["annotations"]]} for s in samples]}

    monkeypatch.setattr(reports, "predict_boxes", predict)
    assert workflow.main(["--config", str(config_path), "inspect", "--confidence", "0.05"]) == 0
    report = json.loads((output / "inference/evaluation.json").read_text())
    assert report["purpose"] == "annotated_batch_inspection"
    assert report["settings"]["matrix_labels"] == CLASSES + ["background"]
    assert report["per_class"]["parcel"]["tp"] == 20
    assert report["per_class"]["label"]["fn"] == 20
    assert report["iou_summary"]["per_class"]["parcel"]["mean"] == 1.0
    page = (output / "inference/index.html").read_text()
    assert 'Evaluering: barcode, label, parcel' in page
    assert 'ikke en endelig testmåling' in page
    assert 'parcel: 1/1 korrekt fundet · falske: 0 · oversete: 0 · modelbokse: 1' in page
    assert all(f'href="{name}"' in page for name in ("metrics.csv", "detections.csv", "predictions.json"))
    assert all((output / "inference" / name).is_file() for name in (
        "confusion_matrix.png", "confidence_analysis.png", "iou_distribution.png"))
    assert 'inference/index.html' in (output / "index.html").read_text()
    assert workflow.main(["--config", str(config_path), "inspect", "--confidence", "0.1"]) == 0
    report = json.loads((output / "inference/evaluation.json").read_text())
    assert calls == [20]
    assert report["per_class"]["parcel"]["tp"] == 0
    assert report["per_class"]["parcel"]["fn"] == 20
    assert 'parcel: 0/1 korrekt fundet · falske: 0 · oversete: 1 · modelbokse: 0' in (output / "inference/index.html").read_text()
    assert coordinates_path.read_bytes() == original
    assert yaml.safe_load(config_path.read_text())["confidence"] == 0.35
    assert not (output / "dataset_split.json").exists()
    assert not (output / "experiments").exists()
    assert not dataset_directory(temporary, CLASSES).exists()


def test_inspect_can_use_one_saved_model_on_another_batch_without_training(batch, tmp_path, monkeypatch):
    source, project, temporary, output = batch
    config = configuration(tmp_path, project, temporary, output)
    config["input"] = str(source)
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(config))
    weights = tmp_path / "trained.pt"
    weights.write_bytes(b"existing model")
    calls = []

    def predict(samples, names, settings, kind, trained_weights):
        assert kind == "finetuned" and trained_weights == weights
        calls.append(len(samples))
        return {"model": {"kind": kind, "weights": reports.model_files(settings, kind, trained_weights)},
                "settings": {}, "images": [{**{k: s[k] for k in ("image", "sha256", "width", "height")},
                "detections": [{**a, "confidence": 0.9} for a in s["annotations"]]} for s in samples]}

    monkeypatch.setattr(reports, "predict_boxes", predict)
    monkeypatch.setattr(workflow, "run_training", lambda args: pytest.fail("Inspection must not train"))
    command = ["--config", str(path), "inspect", "--weights", str(weights)]
    assert workflow.main(command + ["--confidence", "0.35"]) == 0
    result = json.loads((output / "inference_trained/evaluation.json").read_text())
    assert result["purpose"] == "trained_batch_inspection"
    assert "Gemt trænet model" in (output / "inference_trained/index.html").read_text()
    assert "Fortrænede modeller" not in (output / "inference_trained/index.html").read_text()
    assert result["model"]["weights"]["joint"]["sha256"] == workflow.sha256(weights)
    assert result["per_class"]["label"]["tp"] == 20
    assert 'inference_trained/index.html' in (output / "index.html").read_text()
    assert not (output / "inference").exists()
    assert not dataset_directory(temporary, CLASSES).exists()
    assert workflow.main(command + ["--confidence", "0.1"]) == 0
    assert calls == [20]  # A different display confidence reuses predictions.
    weights.write_bytes(b"changed model")
    assert workflow.main(command + ["--confidence", "0.1"]) == 0
    assert calls == [20, 20]  # Changed weights cannot reuse old predictions.


def test_inspection_rejects_unreviewed_and_incomplete_annotation_sets(batch):
    source, project, _, _ = batch
    path = project / "annotations.json"
    coordinates = json.loads(path.read_text())
    first = next(iter(coordinates))
    coordinates[first]["reviewed"] = False
    save_json(path, coordinates)
    with pytest.raises(ValueError, match="annotation review"):
        inspection_samples(source, project, CLASSES)
    coordinates.pop(first)
    save_json(path, coordinates)
    with pytest.raises(ValueError, match="same images"):
        inspection_samples(source, project, CLASSES)


@pytest.mark.parametrize("split_mode", ["grouped", "exploratory"])
def test_full_lifecycle_freezes_val_confidence_and_rejects_stale_comparisons(batch, tmp_path, monkeypatch, split_mode):
    source, project, temporary, output = batch
    split_photos(source, project, temporary, output, RATIOS, 42, CLASSES, split_mode)
    config = configuration(tmp_path, project, temporary, output)
    config["split_mode"] = split_mode
    root = workflow.run_directory(config)
    seen = []

    def predict(samples, names, config, kind, trained_weights):
        seen.append([s["image"] for s in samples])
        return {"model": {"kind": kind, "weights": reports.model_files(config, kind, trained_weights)},
                "settings": {"confidence": config["prediction_floor"]},
                "images": [{**{key: s[key] for key in ("image", "sha256", "width", "height")},
                            # Test scores differ: using test to retune would change the threshold.
                            "detections": [{**a, "confidence": 0.72 if '/val/' in s['image'] else 0.11} for a in s["annotations"]]}
                           for s in samples]}

    def write(result, samples, output):
        save_json(output / "evaluation.json", result)
        (output / "index.html").write_text("test report")

    monkeypatch.setattr(reports, "predict_boxes", predict)
    monkeypatch.setattr(reports, "write_report", write)
    with pytest.raises(ValueError, match="Run train"):
        workflow.test_models(config)
    baseline = reports.run_analysis(config, root, "baseline", "val")
    assert all('/val/' in image for image in seen[-1])
    # Mock only the expensive optimizer; use the real workflow/trainer boundary.
    def training(args):
        checkpoint = args.output / "detector/weights/best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"trained")
        return {"trained_weights": {"sha256": workflow.sha256(checkpoint)}}
    monkeypatch.setattr(workflow, "run_training", training)
    workflow.train(config)
    weights = workflow.require_trained_model(config)
    reports.run_analysis(config, root, "finetuned", "val", weights)
    comparison = workflow.test_models(config)
    assert comparison.is_file()
    assert (root / "baseline_val/metrics.csv").is_file()
    links = json.loads((root / "baseline_val/associations.json").read_text())["objects"]
    barcode_link = next(link for link in links if link["class"] == "barcode")
    assert barcode_link["label_index"] == 1 and barcode_link["parcel_index"] == 2
    test = json.loads((root / "baseline_test/evaluation.json").read_text())
    assert test["settings"]["confidence"] == baseline["settings"]["confidence"] == 0.35
    assert test["overall"]["tp"] == 0  # No test-driven threshold rescue.
    assert len(seen) == 4
    workflow.test_models(config)
    assert len(seen) == 4  # Completed tests are reused, not silently rerun/tuned.
    altered = deepcopy(test)
    altered["image_hashes"][next(iter(altered["image_hashes"]))] = "different"
    with pytest.raises(ValueError, match="different image_hashes"):
        reports.compatible_results(test, altered)
    changed = deepcopy(config)
    changed["iou"] = 0.6
    with pytest.raises(ValueError, match="validation model/setting changed"):
        workflow.test_models(changed)
    exported = json.loads((comparison.parent / "comparison.json").read_text())
    assert all("accuracy" not in row for row in exported["rows"])
    if split_mode == "exploratory":
        assert all(row["purpose"] == "exploratory_frame_split" for row in exported["rows"])
        assert "Exploratory experiment on familiar parcels" in comparison.read_text()
        assert "Final held-out test results" not in comparison.read_text()


def test_deleting_tmp_rebuilds_identical_split_without_changing_json(batch):
    source, project, temporary, output = batch
    split_photos(source, project, temporary, output, RATIOS, 42, CLASSES)
    _, before_hash = frozen_dataset(temporary, CLASSES)
    source_json = (project / "annotations.json").read_bytes()
    permanent_split = (output / "dataset_split.json").read_bytes()
    shutil.rmtree(temporary)
    split_photos(source, project, temporary, output, RATIOS, 42, CLASSES)
    assert frozen_dataset(temporary, CLASSES)[1] == before_hash
    assert (project / "annotations.json").read_bytes() == source_json
    assert (output / "dataset_split.json").read_bytes() == permanent_split


def test_json_edits_cannot_silently_replace_frozen_benchmark(batch):
    source, project, temporary, output = batch
    split_photos(source, project, temporary, output, RATIOS, 42, CLASSES)
    path = project / "annotations.json"
    coordinates = json.loads(path.read_text())
    next(iter(coordinates.values()))["barcode"] = [[10, 10, 30, 30]]
    save_json(path, coordinates)
    with pytest.raises(ValueError, match="frozen"):
        split_photos(source, project, temporary, output, RATIOS, 42, CLASSES)


@pytest.mark.parametrize("change", ["invalid_box", "missing_class"])
def test_json_coordinates_need_valid_complete_boxes(batch, change):
    source, project, temporary, output = batch
    path = project / "annotations.json"
    coordinates = json.loads(path.read_text())
    record = next(iter(coordinates.values()))
    if change == "invalid_box":
        record["parcel"] = [[-1, 0, 200, 200]]
    else:
        del record["parcel"]
    save_json(path, coordinates)
    with pytest.raises(ValueError, match="Invalid|Missing annotation"):
        split_photos(source, project, temporary, output, RATIOS, 42, CLASSES)
    assert not dataset_directory(temporary, CLASSES).exists()


def test_training_uses_clean_raw_pixels_instead_of_boxed_previews(batch):
    source, project, temporary, output = batch
    preview = project / "physical_0__frame_0.jpg"
    cv2.imwrite(str(preview), np.zeros((80, 100, 3), np.uint8))
    split_photos(source, project, temporary, output, RATIOS, 42, CLASSES)
    dataset, _ = frozen_dataset(temporary, CLASSES)
    for samples in dataset["splits"].values():
        for sample in samples:
            relative = Path(*Path(sample["image"]).parts[2:])
            assert sample["path"].read_bytes() == (source / relative).read_bytes()
    assert preview.is_file()


def test_gallery_rebuilds_from_json_and_respects_phone_orientation(tmp_path):
    from PIL import Image
    from src.export_annotation_gallery import main as gallery

    raw, annotated, temporary = (tmp_path / name for name in ('raw', 'annotated', 'tmp'))
    raw.mkdir()
    # Stored pixels are portrait; EXIF rotates them to 100x80 for viewers/OpenCV.
    photo = raw / 'phone.jpg'
    exif = Image.Exif()
    exif[274] = 6
    Image.new('RGB', (80, 100), 'white').save(photo, exif=exif)
    record = {'width': 100, 'height': 80, 'group': 'parcel_A', 'reviewed': True,
              'barcode': [[10, 10, 40, 30]], 'label': [], 'parcel': [[0, 0, 100, 80]]}
    save_json(annotated / 'annotations.json', {'phone.jpg': record})
    config = yaml.safe_load(Path('workflow.yaml').read_text())
    config.pop('batches', None)
    config.update(input=str(raw), annotations=str(annotated), temporary=str(temporary),
                  output=str(tmp_path / 'output'))
    config_path = tmp_path / 'workflow.yaml'
    config_path.write_text(yaml.safe_dump(config))
    original, coordinates = photo.read_bytes(), (annotated / 'annotations.json').read_bytes()
    for attempt in range(2):
        gallery(['--config', str(config_path)])
        with Image.open(annotated / 'phone.jpg') as preview:
            assert preview.size == (100, 80)
        assert (temporary / 'annotation_review/index.html').exists()
        if attempt == 0:
            shutil.rmtree(temporary)
    assert photo.read_bytes() == original
    assert (annotated / 'annotations.json').read_bytes() == coordinates
    assert sorted(p.name for p in annotated.iterdir()) == ['annotations.json', 'phone.jpg']


@pytest.mark.parametrize('source_group', ['same_collection', ''])
def test_exploratory_split_preserves_physical_ids_and_exact_duplicates(batch, source_group):
    source, project, temporary, output = batch
    path = project / 'annotations.json'
    coordinates = json.loads(path.read_text())
    for record in coordinates.values():
        record['group'] = source_group
    save_json(path, coordinates)
    original = path.read_bytes()
    # Metadata/filename differences must not let identical pixels cross splits.
    shutil.copy2(source / 'physical_0/frame_0.png', source / 'physical_0/frame_1.png')
    (temporary / 'preparation.json').unlink()
    with pytest.raises(ValueError, match='at least 3 independent' if source_group else 'Missing group'):
        split_photos(source, project, temporary, output, RATIOS, 42, CLASSES)
    split_photos(source, project, temporary, output, RATIOS, 42, CLASSES, 'exploratory')
    dataset, before_hash = frozen_dataset(temporary, CLASSES, 'exploratory')
    assigned = {Path(*Path(s['image']).parts[2:]).as_posix(): split
                for split, samples in dataset['splits'].items() for s in samples}
    assert assigned['physical_0/frame_0.png'] == assigned['physical_0/frame_1.png']
    assert set(assigned.values()) == {'train', 'val', 'test'}
    plan = json.loads((output / 'dataset_split_exploratory.json').read_text())
    assert set(plan['source_groups'].values()) == {source_group}
    assert not (output / 'dataset_split.json').exists()
    assert not dataset_directory(temporary, CLASSES).exists()
    split_photos(source, project, temporary, output, RATIOS, 42, ['parcel'], 'exploratory')
    filtered, _ = frozen_dataset(temporary, ['parcel'], 'exploratory')
    assert {Path(*Path(s['image']).parts[2:]).as_posix(): split
            for split, samples in filtered['splits'].items() for s in samples} == assigned
    shutil.rmtree(temporary)
    split_photos(source, project, temporary, output, RATIOS, 42, CLASSES, 'exploratory')
    assert frozen_dataset(temporary, CLASSES, 'exploratory')[1] == before_hash
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match='frozen'):
        split_photos(source, project, temporary, output, RATIOS, 43, CLASSES, 'exploratory')


def test_modes_have_separate_datasets_and_reports(batch, tmp_path, monkeypatch):
    source, project, temporary, output = batch
    for mode in ('grouped', 'exploratory'):
        split_photos(source, project, temporary, output, RATIOS, 42, CLASSES, mode)
        frozen_dataset(temporary, CLASSES, mode)
    config = configuration(tmp_path, project, temporary, output)
    strict_root = workflow.run_directory(config)
    config['split_mode'] = 'exploratory'
    assert workflow.run_directory(config) != strict_root

    def predict(samples, names, config, kind, trained_weights):
        return {'model': {'kind': kind}, 'settings': {}, 'images': [
            {**{key: s[key] for key in ('image', 'sha256', 'width', 'height')},
             'detections': [{**a, 'confidence': 0.8} for a in s['annotations']]}
            for s in samples]}

    monkeypatch.setattr(reports, 'predict_boxes', predict)
    result = reports.run_analysis(config, workflow.run_directory(config), 'baseline', 'val')
    assert result['purpose'] == 'exploratory_frame_split'
    assert 'Exploratory experiment on familiar parcels' in (
        workflow.run_directory(config) / 'baseline_val/index.html').read_text()
    reports.write_output_index(config)
    assert 'exploratory/index.html' in (output / 'index.html').read_text()
    assert 'dataset_split_exploratory.json' in (output / 'index.html').read_text()
    altered = deepcopy(result)
    altered['purpose'] = 'real_data_experiment'
    with pytest.raises(ValueError, match='different evaluation purposes'):
        reports.compatible_results(result, altered)


@pytest.mark.parametrize('mode', ['random', True, None])
def test_invalid_split_mode_is_rejected(tmp_path, mode):
    config = yaml.safe_load(Path('workflow.yaml').read_text())
    config['split_mode'] = mode
    path = tmp_path / 'workflow.yaml'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='split_mode'):
        workflow.read_config(path)
