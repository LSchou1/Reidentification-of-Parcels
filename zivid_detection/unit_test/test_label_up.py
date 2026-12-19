import json
from dataclasses import replace

import pytest

import parcel_catalog

from parcel_catalog import CompareConfig, ParcelCatalog, load_datasets, main
from passage_tracking import PassageTracker


DATASET = load_datasets()["FastSpeed-MainDataV2"]


def parcel(x=0, y=0, lightness=100):
    return {"image_bbox_px": [x, y, 100, 100], "color_lab": [lightness, 128, 128]}


def test_label_up_uses_frame_numbers_and_clears_only_tracks_between_runs():
    catalog = ParcelCatalog(DATASET.compare, temporal=DATASET.temporal)
    finalized = catalog.replay_temporal([
        {"file": "a_1.zdf", "parcels": [parcel()]},
        {"file": "a_5.zdf", "parcels": [parcel(-4, 404)]},
        {"file": "b_1.zdf", "parcels": [parcel()]}])
    first = finalized[0][1][0][0]
    assert [frame[1][0][0] for frame in finalized] == [first] * 3
    assert list(catalog.passage_packages.values()) == [first, first]
    assert not catalog.passage_tracker.tracks


def test_label_up_checks_frame_order_box_and_scale():
    tracker = PassageTracker(DATASET.temporal)
    tracker.assign([parcel()], "a_2.zdf")
    with pytest.raises(ValueError, match="increase"):
        tracker.assign([parcel()], "a_1.zdf")
    with pytest.raises(ValueError, match="image_bbox_px"):
        tracker.assign([{}], "a_3.zdf")
    with pytest.raises(ValueError, match="image_mm_per_px"):
        replace(DATASET.temporal, image_mm_per_px=0)


@pytest.mark.parametrize("preset", [True, False])
def test_label_up_replay_with_and_without_preset(tmp_path, preset, monkeypatch):
    def manifest_not_needed(*args, **kwargs):
        pytest.fail("Label Up replay should not read a dataset manifest")

    monkeypatch.setattr(parcel_catalog, "load_datasets", manifest_not_needed)
    assert CompareConfig() == DATASET.compare
    features = tmp_path / "features.jsonl"
    rows = [{"file": "a_1.zdf", "parcels": [parcel()]},
            {"file": "a_2.zdf", "parcels": [parcel(-1, 101, 240), parcel(600, 0)]}]
    if not preset:
        for row in rows:
            row["file"] = "C:/recordings/Test-Captures-FastSpeed-MainDataV2/" + row["file"]
    features.write_text("".join(json.dumps(row) + "\n" for row in rows))
    options = ["--preset", DATASET.name] if preset else []
    assert main(["--features", str(features), *options, "--no-comparisons",
                 "--output-dir", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "parcel_catalog.json").read_text())
    assert data["config"]["weights"] == dict(dimension1=1, dimension2=1, dimension3=0.025,
                                              volume=0.1, color=1)
    assert not data["config"]["timestamp_gate"]
    assert data["config"]["match_threshold"] == 0.89
    assert data["config"]["universal_threshold"] == 0.30
    assert data["temporal"]["position_tolerance_mm"] == 90
    assert [len(p["sightings"]) for p in data["parcels"]] == [2, 1]


def test_other_recordings_use_default_weights_without_label_up_calibration(tmp_path):
    features = tmp_path / "features.jsonl"
    features.write_text(json.dumps({"file": "other.zdf", "parcels": [{"color_lab": [100, 128, 128]}]}))
    assert main(["--features", str(features), "--no-comparisons", "--output-dir", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "parcel_catalog.json").read_text())
    assert data["config"]["weights"] == DATASET.compare.weights
    assert "temporal" not in data
