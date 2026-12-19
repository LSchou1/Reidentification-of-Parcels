import copy
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile

import pytest

from final_system_test import join_recordings, main, parse_arguments, replay, run, validate_records
from parcel_catalog import ParcelCatalog
from passage_tracking import TemporalConfig


CONFIG = TemporalConfig(10, 1, 5, (100, 0))
START = datetime(2026, 1, 1)


def observation(seconds, x=0):
    return {"timestamp": (START + timedelta(seconds=seconds)).isoformat(),
            "center_plane_mm": [x, 0], "length_mm": 400, "width_mm": 250, "max_height_mm": 60,
            "volume_cm3": 6000, "color_lab": [150, 128, 128],
            "labels": [{"barcodes": [{"text": "1234567890"}]}]}


def record(seconds, *xs, run_id="run"):
    return {"file": f"{run_id}_{seconds}.zdf", "run_id": run_id,
            "timestamp": observation(seconds)["timestamp"],
            "parcels": [observation(seconds, x) for x in xs]}


def test_continuous_frames_then_identical_adjacent_passage_then_return():
    rows = [record(0, 0), record(0.5, 50), record(2, 0), record(10, 0)]
    _, decisions, metrics = replay(rows, CONFIG)
    assert [d["package"] for d in decisions] == ["PKG-001", "PKG-001", "PKG-002", "PKG-001"]
    assert decisions[1]["passage"]["status"] == "continued"
    assert decisions[2]["temporal_exclusions"][0]["package"] == "PKG-001"
    assert metrics["temporal_excluded_pairs"] == 2
    assert metrics["packages"] == 2
    assert [d["package"] for d in replay(rows)[1]] == ["PKG-001"] * 4


def test_minimum_lap_boundary_and_old_sighting_cannot_bypass_veto():
    catalog = ParcelCatalog(temporal=CONFIG)
    results = catalog.replay_temporal([record(0, 0), record(10, 0), record(12, 0)])
    assert [frame[1][0][0] for frame in results] == ["PKG-001", "PKG-001", "PKG-002"]
    assert results[-1][1][0][1].breakdown["temporal_exclusions"][0]["elapsed_s"] == 2


def test_simultaneous_identical_parcels_and_ambiguous_continuity_are_not_joined():
    catalog = ParcelCatalog(temporal=CONFIG)
    results = catalog.replay_temporal([record(0, 0, 2), record(0.5, 51)])[0][1]
    assert len({r[0] for r in results}) == 2
    assert catalog.parcels[-1].sightings[-1].observation["passage"]["status"] == "uncertain_continuity"


@pytest.mark.parametrize("centers", [(50, 54), (54, 50)])
def test_continuation_cannot_be_stolen_by_an_identical_nearby_parcel(centers):
    catalog = ParcelCatalog(temporal=CONFIG)
    results = catalog.replay_temporal([record(0, 0), record(0.5, *centers)])[1][1]
    assert results[centers.index(50)][0] == "PKG-001"
    assert results[centers.index(54)][0] == "PKG-002"


@pytest.mark.parametrize("rows", [
    [record(0), record(0)], [record(1), record(0)],
    [{**record(0), "timestamp": None}],
    [{**record(0, 0), "timestamp": observation(1)["timestamp"]}],
])
def test_replay_rejects_invalid_timestamps(rows):
    with pytest.raises(ValueError):
        validate_records(rows)


def test_nonstandard_features_require_explicit_recording_boundaries():
    row = record(0)
    row.pop("run_id")
    with pytest.raises(ValueError, match="run_id"):
        validate_records([row])


def test_temporal_requires_geometry_and_consistent_timezones():
    for key in ("timestamp", "center_plane_mm"):
        obs = observation(0)
        obs.pop(key)
        with pytest.raises(ValueError):
            ParcelCatalog(temporal=CONFIG).replay_temporal([{"file": "a", "parcels": [obs]}])
    rows = [record(0), {**record(1), "timestamp": observation(1)["timestamp"] + "+00:00"}]
    with pytest.raises(ValueError, match="timezone"):
        validate_records(rows)


def test_independent_runs_and_legacy_catalogs_and_non_destructive_outputs():
    root = Path(__file__).resolve().parents[2] / "data" / "zivid" / "results"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        features = Path(folder) / "input.jsonl"
        rows = [record(0, 0, run_id="one"), record(0, 0, run_id="two")]
        features.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        args = parse_arguments(["--features", str(features), "--output-root", folder])
        first = run(args)
        second = run(args)
        assert first != second
        summary = json.loads((first / "summary.json").read_text())
        assert len(summary["runs"]) == 2
        assert all(r["modes"]["baseline"]["packages"] == 1 for r in summary["runs"].values())
        calibration = Path(folder) / "calibration.json"
        calibration.write_text(json.dumps(CONFIG.to_dict()), encoding="utf-8")
        both_args = parse_arguments(["--features", str(features), "--output-root", folder,
                                     "--mode", "both", "--calibration", str(calibration)])
        both = run(both_args)
        both_summary = json.loads((both / "summary.json").read_text())
        assert all(set(row["modes"]) == {"baseline", "temporal"} for row in both_summary["runs"].values())
        assert (both / "run_02" / "temporal_decisions.jsonl").is_file()
        catalog = ParcelCatalog.load(first / "run_01" / "baseline_catalog.json")
        assert catalog.parcels[0].id == "PKG-001"
        temporal_catalog = ParcelCatalog(temporal=CONFIG)
        temporal_catalog.replay_temporal([record(0, 0)])
        path = Path(folder) / "temporal.json"
        temporal_catalog.save(path)
        with pytest.raises(ValueError, match="replay"):
            ParcelCatalog.load(path)
        assert features.read_text() == "".join(json.dumps(row) + "\n" for row in rows)


def test_joined_recordings_allow_a_return_across_recordings_but_reject_overlap():
    rows = [record(0, 0, run_id="one"), record(10, 0, run_id="two")]
    groups = validate_records(list(reversed(rows)))
    joined = join_recordings(groups)
    assert len(joined) == 1
    assert [d["package"] for d in replay(next(iter(joined.values())), CONFIG)[1]] == ["PKG-001", "PKG-001"]
    with pytest.raises(ValueError, match="Overlapping"):
        join_recordings(validate_records([record(0, run_id="one"), record(2, run_id="one"), record(1, run_id="two")]))


def test_missing_calibration_and_unsafe_output_fail_before_writes(capsys):
    assert main(["--mode", "both"]) == 1
    assert "INCOMPLETE" in capsys.readouterr().err
    with pytest.raises(ValueError, match="ignored"):
        run(parse_arguments(["--features", "missing.jsonl", "--output-root", str(Path.cwd().parent)]))


def test_temporal_replay_does_not_mutate_reusable_features():
    rows = [record(0, 0), record(0.5, 50)]
    original = copy.deepcopy(rows)
    replay(rows, CONFIG)
    assert rows == original


def test_temporal_empty_frames_close_tracks_and_latency_is_offline():
    catalog, decisions, metrics = replay([record(0, 0), record(2), record(10, 0)], CONFIG)
    assert [d["package"] for d in decisions] == ["PKG-001", "PKG-001"]
    assert len(catalog.parcels[0].passages) == 2
    assert not catalog.passage_tracker.tracks
    assert metrics["matching_latency_scope"] == "complete offline replay"
    assert metrics["identity_availability"] == "after complete replay"
    with pytest.raises(ValueError, match="deferred"):
        ParcelCatalog(temporal=CONFIG).add_frame("a", [observation(0)])


def test_catalog_settings_change_matches_and_overviews_are_opt_in():
    root = Path(__file__).resolve().parents[2] / "data" / "zivid" / "results"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        folder = Path(directory)
        rows = [record(0, 0), record(1, 0)]
        for index, (row, circumference) in enumerate(zip(rows, (800, 1400))):
            row["parcels"][0].update(labels=[], circumference_mm=circumference)
            if index:
                row["parcels"][0]["volume_cm3"] *= 5
        features = folder / "input.jsonl"
        features.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        settings = folder / "settings.json"
        settings.write_text(json.dumps({"config": {
            "weights": {"volume": 0}, "ink_tolerance": 0.05, "label_weights": {"ink_ratio": 2.0},
            "label_angle_tolerance": 0.05,
        }}), encoding="utf-8")
        args = ["--features", str(features), "--output-root", directory]
        default = run(parse_arguments(args))
        tuned = run(parse_arguments([*args, "--catalog-settings", str(settings), "--overviews"]))
        for path, expected in ((default, 2), (tuned, 1)):
            summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            assert summary["runs"]["run_01"]["modes"]["baseline"]["packages"] == expected
            assert "ink_tolerance" not in summary["config"]
            assert "ink_ratio" not in summary["config"]["label_weights"]
            assert summary["config"]["label_angle_tolerance_deg"] == 9.48
        assert not (default / "run_01" / "baseline").exists()
        assert (tuned / "run_01" / "baseline" / "catalog_overview.jpg").is_file()
        settings.write_text(json.dumps({"config": {"weights": {"perimeter": 0}}}), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid feature weights"):
            run(parse_arguments([*args, "--catalog-settings", str(settings)]))
