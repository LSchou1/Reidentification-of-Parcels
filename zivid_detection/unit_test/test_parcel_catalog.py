from contextlib import redirect_stderr, redirect_stdout
import copy
import csv
import io
import json
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from parcel_catalog import (CompareConfig, ParcelCatalog, clean_output_dir, compare_identity, compare_observations,
                            find_dataset,
                            aggregate_passage, label_similarity, list_datasets, load_datasets, main, parse_arguments, run_dataset,
                            run_datasets)


def label(along, across, angle=0.0, size=(100.0, 70.0), lab=(240.0, 128.0, 128.0), texts=()):
    return {"length_mm": size[0], "width_mm": size[1], "paper_lab": list(lab),
            "texts": list(texts), "barcodes": [{"text": t} for t in texts],
            "on_parcel": {"center_uv": [0.5 + along / 400, 0.5 + across / 250], "angle_deg": angle}}


def parcel(labels, length=400.0, width=250.0, height=60.0, lab=(150.0, 128.0, 128.0)):
    return {"length_mm": length, "width_mm": width, "max_height_mm": height, "volume_cm3": length * width * height / 1000,
            "area_mm2": length * width, "circumference_mm": 2 * (length + width), "color_lab": list(lab),
            "labels": labels, "timestamp": None}


def turned_180(observation):
    turned = copy.deepcopy(observation)
    for item in turned["labels"]:
        u, v = item["on_parcel"]["center_uv"]
        item["on_parcel"]["center_uv"] = [1.0 - u, 1.0 - v]
    return turned


def test_passage_medians_associate_labels_and_keep_missing_evidence_missing():
    observations = [parcel([label(80, 40, 179), label(-100, -50, 90, (60, 60))]),
                    parcel([label(-100, -50, 0, (60, 60)), label(80, 40, 1)], length=410),
                    parcel([label(80, 40, 0)], length=900)]
    observations[0]["barcodes"] = ["A"]
    observations[1]["barcodes"] = ["B", "A"]
    observations[1]["color_lab"] = [200, 128, 128]
    observations[2]["color_lab"] = [100, 128, 128]
    original = copy.deepcopy(observations)
    aggregate = aggregate_passage(observations + [{}])
    assert aggregate["dimensions_mm"] == [410, 250, 60]
    assert aggregate["volume_cm3"] == 6150
    assert aggregate["color_lab"] == [150, 128, 128]
    assert aggregate["barcodes"] == ["A", "B"]
    assert len(aggregate["labels"]) == 2
    assert aggregate["labels"][0]["on_parcel"]["angle_deg"] == 0
    assert aggregate["labels"][1]["on_parcel"]["angle_deg"] == 0
    assert aggregate["labels"][0]["on_parcel"]["center_uv"] == [0.7, 0.66]
    assert observations == original
    assert aggregate_passage([{}]) == {"barcodes": [], "labels": []}


def test_passage_label_groups_follow_running_median_and_any_quarter_turn():
    cfg = CompareConfig(match_threshold=0.9, label_size_tolerance=0.1)
    # Each width is close to the group's median, but 108 is far from the first 100.
    drifting = [parcel([label(0, 0, size=(150, width))]) for width in (100, 104, 104, 108)]
    assert len(aggregate_passage(drifting, cfg)["labels"]) == 1

    def frame(sides, big, small):
        return {"dimensions_mm": [*sides, 50], "labels": [
            {"length_mm": 157, "width_mm": 112, "on_parcel": {"center_uv": big[0], "angle_deg": big[1]}},
            {"length_mm": 68, "width_mm": 40, "on_parcel": {"center_uv": small[0], "angle_deg": small[1]}}]}
    # A near-square parcel whose measured length/width swap: the second frame is the first turned 90 degrees.
    square = frame((330, 304), ([0.6, 0.6], 91), ([0.3, 0.3], 77))
    swapped = frame((400, 330), ([0.6, 0.4], 1), ([0.3, 0.7], 167))
    assert len(aggregate_passage([square, square, swapped, swapped], cfg)["labels"]) == 2
    assert compare_identity(aggregate_passage([square], cfg), aggregate_passage([swapped], cfg),
                            cfg, all_turns=True)["turn_deg"] == 90


def test_passage_trusts_recurring_labels_one_group_per_label():
    cfg = CompareConfig(match_threshold=0.9, label_size_tolerance=0.1)
    small = label(-100, -50, size=(68, 40))
    # Width noise scores well below the match threshold, yet tracking says these are the same two labels.
    frames = [parcel([label(80, 40, size=(157, width)), small]) for width in (113, 124, 113, 124, 118)]
    frames.append(parcel([small, label(80, 40, size=(157, 118)), label(0, 0, size=(30, 20))]))
    groups = aggregate_passage(frames, cfg)["labels"]
    assert sorted((g["length_mm"], g["width_mm"]) for g in groups) == [(68, 40), (157, 118)]

    # Frames without labels are the majority here, but must not decide the group count.
    missed = [parcel([]), parcel([small]), parcel([]), parcel([small]), parcel([])]
    assert len(aggregate_passage(missed, cfg)["labels"]) == 1
    tie = [parcel([small]), parcel([small]), parcel([small, label(80, 40)]), parcel([small, label(80, 40)])]
    assert len(aggregate_passage(tie, cfg)["labels"]) == 2


def test_passage_keeps_barcode_only_geometry_separate_from_real_labels():
    codes = [{"text": text, "length_mm": length, "height_mm": 10,
              "on_parcel": {"center_uv": [0.3, 0.6], "angle_deg": angle}}
             for text, length, angle in (("A", 20, 179), ("B", 20.2, 1), ("A", 20.1, 0))]
    result = aggregate_passage([{"labels": [{"boundary": "barcode_only", "barcodes": [code]}]}
                                for code in codes])
    assert result["barcodes"] == ["A", "B"]
    assert len(result["labels"]) == 1
    assert result["labels"][0]["boundary"] == "barcode_only"
    barcode = result["labels"][0]["barcodes"][0]
    assert barcode["length_mm"] == 20.1
    assert barcode["on_parcel"]["angle_deg"] == 0


def test_completed_passage_majority_and_match_through_any_earlier_passage():
    temporal = load_datasets()["FastSpeed-MainDataV2"].temporal
    catalog = ParcelCatalog(temporal=temporal)
    frames = []
    for series, colors, codes in (("a", [100, 100, 100], [["A"]] * 3),
                                 ("b", [220, 100, 100], [["A", "B"]] * 3),
                                 ("c", [100], [["B"]])):
        for index, (color, values) in enumerate(zip(colors, codes), start=1):
            frames.append({"file": f"{series}_{index}.zdf", "parcels": [{
                "image_bbox_px": [-index, index * 101, 100, 100], "color_lab": [color, 128, 128],
                "barcodes": values}]})
    original = copy.deepcopy(frames)
    finalized = catalog.replay_temporal(frames + [frames[-1]])
    # "c" shares no barcode with the first passage, only with the second one.
    assert [items[0][0] for _, items in finalized] == ["PKG-001"] * 7
    first = catalog.parcels[0]
    assert first.passages[1]["aggregate"]["color_lab"] == [100, 128, 128]
    assert first.sightings[-1].breakdown["compared_with_passage"] == first.passages[1]["id"]
    assert first.barcodes == ["A", "B"]
    assert len(first.sightings) == 7
    assert frames == original
    assert not catalog.passage_tracker.tracks


def test_joint_interval_assignment_allows_nonoverlapping_recurrence():
    temporal = load_datasets()["FastSpeed-MainDataV2"].temporal
    catalog = ParcelCatalog(temporal=temporal)
    def obs(x, y=0, color=100):
        return {"image_bbox_px": [x, y, 100, 100], "color_lab": [color, 128, 128]}
    finalized = catalog.replay_temporal([
        {"file": "a_1.zdf", "parcels": [obs(0)]},
        {"file": "b_1.zdf", "parcels": [obs(0, color=103)]},
        {"file": "b_2.zdf", "parcels": [obs(-1, 101, 103), obs(600)]},
        {"file": "b_10.zdf", "parcels": []},
        {"file": "b_11.zdf", "parcels": [obs(0)]}])
    assert finalized[1][1][0][0] != finalized[2][1][1][0]
    # The stronger concurrent candidate gets the original ID, not the first completed one.
    assert finalized[2][1][1][0] == "PKG-001"
    assert finalized[-1][1][0][0] == "PKG-001"
    assert sum(len(p.sightings) for p in catalog.parcels) == 5


def test_temporal_matching_never_uses_a_later_arbitrary_sighting():
    temporal = load_datasets()["FastSpeed-MainDataV2"].temporal
    catalog = ParcelCatalog(temporal=temporal)
    frames = []
    for series, lengths in (("a", [400]), ("b", [450, 400, 400]), ("c", [450])):
        for frame, length in enumerate(lengths, start=1):
            frames.append({"file": f"{series}_{frame}.zdf", "parcels": [{
                **parcel([], length=length), "image_bbox_px": [-frame, frame * 101, 100, 100]}]})
    finalized = catalog.replay_temporal(frames)
    assert [items[0][0] for _, items in finalized] == ["PKG-001"] * 4 + ["PKG-002"]
    assert catalog.parcels[0].passages[0]["aggregate"]["dimensions_mm"] == [400, 250, 60]
    assert catalog.parcels[0].passages[1]["aggregate"]["dimensions_mm"] == [400, 250, 60]


class CompareTest(unittest.TestCase):
    def test_turned_parcel_matches_but_label_in_another_corner_does_not(self):
        a = parcel([label(80, 40), label(-120, -60, 90, (60, 60), (200, 120, 190))])
        self.assertGreater(compare_observations(a, turned_180(a))[0], 0.95)
        moved = copy.deepcopy(a)
        moved["labels"][0]["on_parcel"]["center_uv"] = [0.7, 0.34]  # mirrored corner
        moved["labels"][1]["on_parcel"]["center_uv"] = [0.8, 0.26]
        matched_score = compare_observations(a, turned_180(a))[1]["features"]["labels"]
        moved_score = compare_observations(a, moved)[1]["features"]["labels"]
        self.assertLess(moved_score, matched_score)

    def test_quarter_turn_matches_nearly_square_parcel(self):
        for width, expected_turn, expected_score in ((285.0, 90, 1.0), (200.0, 0, 0.0)):
            with self.subTest(width=width):
                a = parcel([label(80, 40)], length=300, width=width)
                b = copy.deepcopy(a)
                a["dimensions_mm"] = [a.pop("length_mm"), a.pop("width_mm"), a.pop("max_height_mm")]
                u, v = a["labels"][0]["on_parcel"]["center_uv"]
                b["labels"][0]["on_parcel"] = {"center_uv": [v, 1.0 - u], "angle_deg": -90.0}
                _, details = compare_observations(a, b)
                self.assertEqual(details["turn_deg"], expected_turn)
                self.assertEqual(details["features"]["labels"], expected_score)

    def test_nearly_square_label_can_switch_axes_without_moving(self):
        for width, expected_angle_gap in ((98.0, 3), (70.0, 87)):
            with self.subTest(width=width):
                a = label(80, 40, angle=87)
                b = label(80, 40, angle=0)
                for item in (a, b):
                    item["corners_px"] = [[0, 0], [100, 0], [100, width], [0, width]]
                _, parts = label_similarity(a, b)
                self.assertEqual(parts["position"], 1.0)
                self.assertAlmostEqual(parts["angle"], np.exp(-0.5 * (expected_angle_gap / 9.48) ** 2))

    def test_timestamp_precedes_decoded_barcode(self):
        a = dict(parcel([]), timestamp="2026-01-01T12:00:00", barcodes=["PKG"])
        b = dict(a, timestamp="2026-01-01T12:00:09")
        self.assertEqual(compare_observations(a, b)[1]["stage"], "barcode")
        cfg = CompareConfig(timestamp_gate=True)
        self.assertEqual(compare_observations(a, b, cfg)[1]["stage"], "timestamp")
        self.assertEqual(compare_observations(a, b, cfg)[0], 0.0)
        for timestamp in ("2026-01-01T12:00:08", "2026-01-01T12:01:40"):
            b["timestamp"] = timestamp
            self.assertEqual(compare_observations(a, b, cfg)[0], 1.0)

    def test_two_decoded_barcodes_decide_match_or_rejection(self):
        a = parcel([label(0, 0, texts=["PKG-A"])])
        same = parcel([label(0, 0, texts=["PKG-A"])], length=250)
        different = parcel([label(0, 0, texts=["PKG-B"])])
        missing = parcel([])
        self.assertEqual(compare_observations(a, same)[0], 1.0)
        self.assertEqual(compare_observations(a, different)[0], 0.0)
        for b in (same, different):
            self.assertEqual(compare_observations(a, b)[1]["stage"], "barcode")
        self.assertEqual(compare_observations(a, missing)[1]["stage"], "features")

    def test_upright_parcel_matches_it_lying_down_and_hidden_labels_do_not_count(self):
        lying = parcel([label(80, 40), label(-100, 0)], length=400, width=250, height=60)
        upright = parcel([], length=250, width=60, height=400)  # stood on its end, labels out of sight
        confidence, details = compare_observations(lying, upright)
        self.assertGreater(confidence, 0.95)
        self.assertEqual(details["stage"], "features")
        self.assertNotIn("labels", details["features"])
        self.assertLess(compare_observations(lying, parcel([], length=400, width=250, height=150))[0], 0.5)

    def test_labels_raise_but_never_lower_the_physical_score(self):
        a = parcel([label(80, 40)], length=400, width=250, height=60)
        same_label = parcel([label(80, 40)], length=403, width=248, height=60)
        other_label = parcel([label(-60, 90, 45, (40, 30), (200, 120, 190))],
                             length=403, width=248, height=60)
        boosted, details = compare_observations(a, same_label)
        unboosted, other = compare_observations(a, other_label)
        self.assertGreater(boosted, details["physical"])
        self.assertAlmostEqual(unboosted, other["physical"], places=2)

    def test_physical_gate_controls_when_identical_labels_can_boost_color(self):
        black = parcel([label(0, 0)], lab=(35, 128, 128))  # L* 14
        dark_grey = parcel([label(0, 0)], lab=(69, 127, 125))  # L* 27, delta-E 13.7
        confidence, details = compare_observations(black, dark_grey)
        self.assertTrue(0.30 < details["physical"] < 0.50)
        self.assertEqual(confidence, 1.0)
        # With the stricter legacy gate, the same pair is rejected before label matching.
        cfg = CompareConfig(universal_threshold=0.50)
        confidence, details = compare_observations(black, dark_grey, cfg)
        self.assertLess(confidence, 0.5)
        self.assertEqual(details["rule"], "universal confidence below threshold")
        self.assertIsNone(details["identity"])
        self.assertGreater(compare_observations(black, parcel([label(0, 0)], lab=(30, 128, 128)))[0], 0.95)

    def test_breakdown_steps_add_up_to_the_confidence(self):
        a = parcel([label(80, 40)])
        cases = [parcel([label(-80, -40)], length=403),  # universal losses + sticker boost
                 parcel([label(0, 0)], lab=(60, 128, 128)),  # universal rejection
                 parcel([], length=300, width=200, height=30)]  # no labels on one side
        for b in cases:
            confidence, details = compare_observations(a, b)
            steps = details["breakdown"]["steps"]
            self.assertAlmostEqual(sum(step["change"] for step in steps), confidence, delta=0.01)
            self.assertAlmostEqual(details["breakdown"]["confidence"], confidence, delta=0.001)

    def test_top_view_area_and_circumference_do_not_affect_comparison(self):
        a = parcel([])
        bulged = parcel([])
        bulged.update(area_mm2=a["area_mm2"] * 1.4, circumference_mm=a["circumference_mm"] * 1.3)
        confidence, details = compare_observations(a, bulged)
        self.assertNotIn("area", details["features"])
        self.assertNotIn("circumference", details["features"])
        self.assertEqual(confidence, compare_observations(a, parcel([]))[0])
        upright = parcel([], length=250, width=60, height=400)
        self.assertNotIn("area", compare_observations(a, upright)[1]["features"])
        old = {k: v for k, v in a.items() if k not in ("area_mm2", "circumference_mm")}  # older catalog entry
        self.assertGreater(compare_observations(old, a)[0], 0.95)

    def test_zero_weight_does_not_score_the_only_available_measurement(self):
        observed = {"circumference_mm": 800, "max_height_mm": 60}
        confidence, details = compare_observations(observed, observed)
        self.assertEqual(confidence, 0)
        self.assertEqual(details["features"], {})

    def test_legacy_pose_without_fractions_skips_position_but_keeps_angle(self):
        a = label(80, 40)
        b = copy.deepcopy(a)
        a["on_parcel"] = {"offset_along_mm": 80, "offset_across_mm": 40, "angle_deg": 0}
        b["on_parcel"] = {"offset_along_mm": 30, "offset_across_mm": 20, "angle_deg": 13}
        _, parts = label_similarity(a, b)
        self.assertNotIn("position", parts)
        self.assertAlmostEqual(parts["angle"], np.exp(-0.5 * (13 / 9.48) ** 2))

    def test_normalized_position_and_shortest_angle_tolerances(self):
        self.assertEqual(CompareConfig().label_position_tolerance, 0.0972)
        a = label(0, 0, angle=39)
        b = label(0, 0, angle=41)
        a["on_parcel"]["center_uv"] = [0.30, 0.70]
        b["on_parcel"]["center_uv"] = [0.36, 0.62]
        _, parts = label_similarity(a, b)
        distance = np.hypot(0.30 - 0.36, 0.70 - 0.62) / np.sqrt(2)
        self.assertAlmostEqual(parts["position"], np.exp(-0.5 * (distance / 0.0972) ** 2))
        self.assertAlmostEqual(parts["angle"], np.exp(-0.5 * (2 / 9.48) ** 2))

        cfg = CompareConfig(label_angle_tolerance_deg=1.0)
        _, parts = label_similarity(label(0, 0, angle=89), label(0, 0, angle=-89), config=cfg)
        self.assertAlmostEqual(parts["angle"], np.exp(-2))

    def test_label_color_and_barcode_geometry_are_scored_in_their_own_pairs(self):
        first = label(0, 0)
        first.update(ink_ratio=0.1, area_mm2=7000, barcodes=[
            {"text": None, "length_mm": 60, "height_mm": 20, "on_parcel": first["on_parcel"]}])
        other = copy.deepcopy(first)
        other.update(ink_ratio=0.2, area_mm2=3000)
        self.assertEqual(label_similarity(first, other)[0], 1.0)
        other["paper_lab"] = [180.0, 128.0, 128.0]
        other["barcodes"][0].update(length_mm=20, height_mm=60)
        cfg = CompareConfig()
        _, details = compare_observations(parcel([first]), parcel([other]), config=cfg)
        self.assertAlmostEqual(details["features"]["barcodes"], 1.0)
        color_distance = (first["paper_lab"][0] - other["paper_lab"][0]) * 100.0 / 255.0
        expected = np.exp(-0.5 * (color_distance / cfg.label_color_tolerance) ** 2)
        self.assertAlmostEqual(details["features"]["labels"], round(expected, 3))
        score, parts = label_similarity(first, other, config=cfg)
        self.assertNotIn("area", parts)
        self.assertNotIn("ink_ratio", parts)
        cfg.label_weights["color"] = 2.0
        self.assertAlmostEqual(label_similarity(first, other, config=cfg)[0], score ** 2)
        self.assertEqual(len(details["label_pairs"]), 1)
        self.assertEqual(len(details["barcode_pairs"]), 1)

    def test_archived_squareness_does_not_change_the_score(self):
        a = dict(parcel([]), squareness=0.2)
        b = dict(parcel([]), squareness=0.9)
        confidence, details = compare_observations(a, b)
        self.assertEqual(confidence, 1.0)
        self.assertNotIn("squareness", details["features"])


class CommandHelpTest(unittest.TestCase):
    def test_help_examples_parse_and_explain_dataset_cleanup(self):
            output = io.StringIO()
            with redirect_stdout(output), self.assertRaises(SystemExit) as exit_code:
                parse_arguments(["--help"])
            self.assertEqual(exit_code.exception.code, 0)
            help_text = output.getvalue()
            self.assertIn("Dataset runs delete and rebuild", help_text)
            self.assertIn("--features reuses existing analysis and does not require an empty-belt capture", help_text)
            commands = [line.strip() for line in help_text.splitlines() if line.strip().startswith("python parcel_catalog.py ")]
            self.assertGreaterEqual(len(commands), 2)
            for command in commands:
                with self.subTest(command=command):
                    parse_arguments(shlex.split(command, posix=False)[2:])


class CatalogTest(unittest.TestCase):
    def test_streamed_comparisons_keep_every_row_in_order(self):
        catalog = ParcelCatalog()
        catalog.add_frame("a.zdf", [parcel([]), parcel([], length=200)])
        catalog.add_frame("b.zdf", [parcel([])])
        rows = catalog.comparison_rows()
        self.assertEqual(len(rows), 3)
        expected = io.StringIO(newline="")
        writer = csv.DictWriter(expected, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(catalog, "comparison_rows", side_effect=AssertionError("Must stream")):
            path = Path(folder) / "comparisons.csv"
            catalog.write_comparisons(path)
            self.assertEqual(path.read_bytes(), expected.getvalue().encode("utf-8"))

    def test_overview_reuses_source_image_and_preserves_crops(self):
        image = np.random.default_rng(2).integers(0, 256, (50, 80, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            frame = Path(folder) / "frame.zdf"
            cv2.imwrite(str(frame.with_suffix(".png")), image)
            observations = [parcel([]), parcel([], length=200)]
            observations[0]["image_bbox_px"] = [-2, 4, 20, 18]
            observations[1]["image_bbox_px"] = [30, 8, 24, 20]
            catalog = ParcelCatalog()
            catalog.add_frame(frame, observations)
            with patch("cv2.imread", wraps=cv2.imread) as read:
                overview = next(catalog.draw_overview(tile=16))
            self.assertEqual(read.call_count, 1)
            for index, obs in enumerate(observations):
                x, y, w, h = obs["image_bbox_px"]
                crop = image[max(y, 0):y + h, max(x, 0):x + w]
                scale = 16 / max(crop.shape[:2])
                expected = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                top = index * 46 + 5
                np.testing.assert_array_equal(overview[top:top + expected.shape[0], 230:230 + expected.shape[1]],
                                              expected)

    def test_long_runs_get_overview_pages_with_capped_crops(self):
        catalog = ParcelCatalog()
        for k in range(15):
            catalog.add_frame(f"f{k:02d}.zdf", [parcel([])] + ([parcel([], length=100 + 60 * k)] if k < 4 else []))
        self.assertEqual([len(p.sightings) for p in catalog.parcels], [15, 1, 1, 1, 1])
        pages = list(catalog.draw_overview(tile=16, rows_per_page=2, max_crops=4))
        self.assertEqual([page.shape[0] for page in pages], [92, 92, 46])
        self.assertEqual(pages[0].shape[1], 230 + 4 * 26)
        with tempfile.TemporaryDirectory() as folder, patch("parcel_catalog.OVERVIEW_ROWS_PER_PAGE", 2):
            out = Path(folder)
            (out / "catalog_overview.jpg").touch()  # stale single page of an earlier run
            written = catalog.write_outputs(out, comparisons=False)
            self.assertEqual([p.name for p in written], [f"catalog_overview_0{n}.jpg" for n in (1, 2, 3)])
            self.assertEqual(sorted(p.name for p in out.iterdir()), [p.name for p in written])
            with patch("cv2.imwrite", return_value=False), self.assertRaisesRegex(RuntimeError, "Could not write"):
                catalog.write_outputs(out, comparisons=False)

    def test_repeated_package_is_stored_once_with_every_sighting(self):
        box = parcel([label(80, 40)])
        bag = parcel([label(0, 0, size=(60, 60), lab=(200, 120, 190))], length=300, width=200, height=30, lab=(60, 128, 128))
        catalog = ParcelCatalog()
        catalog.add_frame("a.zdf", [box, bag])
        result = catalog.add_frame("b.zdf", [turned_180(bag), turned_180(box)])
        self.assertEqual([r[0] for r in result], ["PKG-002", "PKG-001"])
        self.assertEqual(catalog.add_frame("b.zdf", [box])[0][2], "already in catalog")
        self.assertEqual([[(s.file, s.parcel_index) for s in p.sightings] for p in catalog.parcels],
                         [[("a.zdf", 0), ("b.zdf", 1)], [("a.zdf", 1), ("b.zdf", 0)]])
        with tempfile.TemporaryDirectory() as folder:
            catalog.save(Path(folder) / "catalog.json")
            loaded = ParcelCatalog.load(Path(folder) / "catalog.json")
            self.assertEqual(loaded.add_frame("c.zdf", [box])[0][0], "PKG-001")
            self.assertEqual(loaded.add_frame("d.zdf", [parcel([], length=600, width=500, height=300)])[0][0], "PKG-003")

    def test_identical_parcels_in_one_frame_are_two_packages(self):
        box = parcel([label(80, 40)])
        catalog = ParcelCatalog()
        self.assertEqual([r[0] for r in catalog.add_frame("a.zdf", [box, copy.deepcopy(box)])], ["PKG-001", "PKG-002"])


class DatasetTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        for name in ("Captures-A", "Captures-B", "Captures-C"):
            (self.root / name).mkdir()
            (self.root / name / "frame1.zdf").touch()
        (self.root / "Empty").mkdir()
        (self.root / "Empty-B").mkdir()
        (self.root / "V2.yml").touch()
        (self.root / "Old.yml").touch()
        self.manifest = self.root / "datasets.json"
        self.manifest.write_text(json.dumps({
            "defaults": {"empty_conveyor": "Empty", "conveyor_transform": "V2.yml", "results_root": "Results"},
            "datasets": {"A": {"input": "Captures-A", "speed_mm_s": 0},
                         "B": {"input": "Captures-B", "speed_mm_s": 200, "conveyor_transform": "Old.yml",
                               "empty_conveyor": "Empty-B"},
                         "C": {"input": "Captures-C", "speed_mm_s": 0, "empty_conveyor": None}}}))

    def tearDown(self):
        self.folder.cleanup()

    def test_manifest_lookup_defaults_and_overrides(self):
        datasets = load_datasets(self.manifest)
        a, b = find_dataset(datasets, "a"), find_dataset(datasets, "Captures-B")
        self.assertEqual((a.empty_conveyor, a.conveyor_transform), (self.root / "Empty", self.root / "V2.yml"))
        self.assertEqual((b.empty_conveyor, b.conveyor_transform, b.speed_mm_s),
                         (self.root / "Empty-B", self.root / "Old.yml", 200))
        self.assertEqual(b.output_dir, self.root / "Results" / "B")
        with self.assertRaisesRegex(ValueError, "Valid names: A, B, C"):
            find_dataset(datasets, "D")

    def test_repository_manifest_keeps_assets_local_and_transforms_loadable(self):
        import zivid

        root = Path(__file__).resolve().parents[2]
        datasets = load_datasets()
        with zivid.Application():
            for dataset in datasets.values():
                with self.subTest(dataset=dataset.name):
                    self.assertTrue(dataset.input.resolve().is_relative_to(root / "data" / "zivid" / "raw"))
                    self.assertTrue(dataset.results_root.resolve().is_relative_to(root / "data" / "zivid" / "results"))
                    self.assertTrue(dataset.empty_conveyor.resolve().is_relative_to(root / "data" / "zivid" / "raw"))
                    zivid.Matrix4x4(dataset.conveyor_transform)

    def test_clean_guard_protects_root_outside_folders_and_recordings(self):
        results = self.root / "Results"
        for folder in (results, self.root / "Captures-A"):
            with self.assertRaisesRegex(ValueError, "not inside"):
                clean_output_dir(folder, results)
        (results / "X").mkdir(parents=True)
        (results / "X" / "keep.zdf").touch()
        with self.assertRaisesRegex(ValueError, "contains .zdf"):
            clean_output_dir(results / "X", results)
        self.assertTrue((results / "X" / "keep.zdf").exists())

    def test_rerun_is_clean_fresh_and_isolated(self):
        calls = []

        def fake_pipeline(args):
            calls.append(args)
            results = Path(args[args.index("--results") + 1])
            frame = Path(args[args.index("--input") + 1]) / f"frame{len(calls)}.zdf"
            results.write_text(json.dumps({"file": str(frame), "parcels": [parcel([])]}) + "\n")
            return 0

        datasets = load_datasets(self.manifest)
        with patch("parcel_pipeline.main", side_effect=fake_pipeline), redirect_stdout(io.StringIO()):
            run_dataset(datasets["A"])
            stale = datasets["A"].output_dir / "old_features.jpg"
            stale.touch()
            info = run_dataset(datasets["A"])
            self.assertEqual(run_datasets([datasets["B"]], image_every=4, comparisons=False), 0)
        self.assertFalse(stale.exists())
        stored = json.loads((datasets["A"].output_dir / "parcel_catalog.json").read_text())
        files = [s["file"] for p in stored["parcels"] for s in p["sightings"]]
        self.assertEqual([Path(f).name for f in files], ["frame2.zdf"])  # not extended from the first run
        self.assertEqual(info["packages"], 1)
        self.assertEqual(json.loads((datasets["A"].output_dir / "run_info.json").read_text())["frames"], 1)
        self.assertIn("--empty-conveyor", calls[0])
        self.assertNotIn("--speed", calls[0])
        self.assertNotIn("--image-every", calls[0])
        self.assertEqual(calls[2][calls[2].index("--image-every") + 1], "4")
        self.assertEqual(json.loads((datasets["B"].output_dir / "run_info.json").read_text())["image_every"], 4)
        self.assertTrue((datasets["A"].output_dir / "catalog_overview.jpg").exists())
        self.assertFalse((datasets["B"].output_dir / "comparisons.csv").exists())
        self.assertEqual(calls[2][calls[2].index("--empty-conveyor") + 1], str(self.root / "Empty-B"))
        self.assertEqual(calls[2][calls[2].index("--conveyor-transform") + 1], str(self.root / "Old.yml"))

    def test_failed_dataset_does_not_stop_the_next_one(self):
        datasets = load_datasets(self.manifest)
        with patch("parcel_pipeline.main", return_value=1) as pipeline, redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()):
            self.assertEqual(run_datasets([datasets["A"], datasets["B"]]), 1)
        self.assertEqual(pipeline.call_count, 2)

    def test_missing_empty_belt_fails_before_cleaning(self):
        datasets = load_datasets(self.manifest)
        kept = datasets["C"].output_dir / "previous.jpg"
        kept.parent.mkdir(parents=True)
        kept.touch()
        with patch("parcel_pipeline.main", return_value=0) as pipeline, redirect_stdout(io.StringIO()) as out, \
                redirect_stderr(io.StringIO()) as err:
            self.assertEqual(run_datasets([datasets["C"]]), 1)
            list_datasets(datasets)
        pipeline.assert_not_called()
        self.assertTrue(kept.exists())
        self.assertIn("has no empty_conveyor", err.getvalue())
        listed = {line.split()[0]: line for line in out.getvalue().splitlines() if line[:1] in "ABC" and line.strip()}
        self.assertIn("EMPTY BELT MISSING", listed["C"])
        self.assertNotIn("EMPTY BELT MISSING", listed["A"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_arguments(["--input", str(self.root / "Captures-A")])

    def test_live_flow_tracks_motion_with_test12_settings(self):
        live = load_datasets()["Live-Flow"]
        dataset = load_datasets(self.manifest)["B"]
        dataset.compare, dataset.temporal = live.compare, live.temporal

        def fake_pipeline(args):
            self.assertIn("--track-positions", args)
            rows = []
            for i, length in enumerate([400, 250]):
                obs = parcel([], length=length)
                obs.update(timestamp=f"2026-11-27T14:34:0{i}", center_plane_mm=[0, -196 * i])
                rows.append(json.dumps({"file": f"frame{i}.zdf", "parcels": [obs]}))
            (dataset.output_dir / "features.jsonl").write_text("\n".join(rows))
            return 0

        with patch("parcel_pipeline.main", side_effect=fake_pipeline), redirect_stdout(io.StringIO()):
            info = run_dataset(dataset, comparisons=False)
        catalog = json.loads((dataset.output_dir / "parcel_catalog.json").read_text())
        self.assertEqual(info["packages"], 1)
        self.assertEqual(catalog["parcels"][0]["passages"][0]["sighting_count"], 2)
        self.assertEqual(catalog["parcels"][0]["sightings"][1]["reason"], "new package (no earlier passage matched)")
        self.assertEqual(catalog["temporal"], info["temporal"])
        self.assertEqual(live.compare, CompareConfig(match_threshold=0.89, universal_threshold=0.30,
                                                    dimension_tolerance_fraction=0.10, volume_tolerance=0.12))

    def test_dataset_forwards_analysis_options(self):
        dataset = load_datasets(self.manifest)["B"]
        calls = []

        def fake_pipeline(args):
            calls.append(args)
            (dataset.output_dir / "features.jsonl").write_text("")
            (dataset.output_dir / "pipeline_timings.json").write_text("{}")
            return 0

        with patch("parcel_pipeline.main", side_effect=fake_pipeline), redirect_stdout(io.StringIO()):
            run_dataset(dataset, timings=True, workers=2, image_every=3, comparisons=False)
        self.assertEqual(calls, [[
            "--input", str(dataset.input), "--output-dir", str(dataset.output_dir),
            "--results", str(dataset.output_dir / "features.jsonl"),
            "--timings", str(dataset.output_dir / "pipeline_timings.json"),
            "--workers", "2", "--image-every", "3", "--empty-conveyor", str(dataset.empty_conveyor),
            "--speed", "200.0", "--conveyor-transform", str(dataset.conveyor_transform),
        ]])

    def test_input_forwards_analysis_options_and_replaces_old_features(self):
        output = self.root / "Output"
        output.mkdir()
        results = output / "features.jsonl"
        results.write_text("stale")
        inputs = [self.root / "Captures-A", self.root / "Captures-B"]
        empty = self.root / "Empty"
        calls = []

        def fake_pipeline(args):
            self.assertFalse(results.exists())
            calls.append(args)
            results.write_text("")
            (output / "pipeline_timings.json").write_text("{}")
            return 0

        with patch("parcel_pipeline.main", side_effect=fake_pipeline), redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--input", *map(str, inputs), "--empty-conveyor", str(empty),
                                   "--output-dir", str(output), "--timings", "--workers", "2",
                                   "--image-every", "3", "--no-comparisons"]), 0)
        self.assertEqual(calls, [[
            "--input", *map(str, inputs), "--output-dir", str(output), "--results", str(results),
            "--timings", str(output / "pipeline_timings.json"), "--workers", "2", "--image-every", "3",
            "--empty-conveyor", str(empty),
        ]])


if __name__ == "__main__":
    unittest.main()
