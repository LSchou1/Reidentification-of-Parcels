r"""Parcel storage and re-identification (the teammate's Parcel/ParcelManager draft, made concrete).

Every parcel seen in a frame (one ``ParcelObservation.to_dict()`` from parcel_pipeline.py) is compared with
every parcel already in the catalog. If the best confidence reaches ``match_threshold`` it is the same
package: the catalog does not get a duplicate, it only notes the new sighting (file, time, parcel index).
Otherwise a new package is added. Two parcels in the same frame are never the same package.

The comparison follows the report's cascade: timestamp, decoded barcode, universal features and stickers.
The three parcel dimensions are compared in descending order. Labels and barcodes are paired separately,
trying a 180 degree turn of the whole sticker layout and quarter turns for nearly square parcels.
Stickers can only raise the confidence.

    All saved captures:  python parcel_catalog.py --input ..\data\zivid\raw\Test-Captures1 --empty-conveyor ..\data\zivid\raw\Empty-Conveyor
    Re-use an analysis:  python parcel_catalog.py --features ..\data\zivid\results\Results\features.jsonl
    Live capture:        python parcel_pipeline.py --count 1 --settings configs\Fast-Optimized-Defaults.yml --empty-conveyor ..\data\zivid\raw\Empty-Conveyor --catalog ..\data\zivid\results\parcel_catalog.json

Outputs (in --output-dir): parcel_catalog.json (the storage), comparisons.csv (every sighting against every
other one, per feature; skip it with --no-comparisons), catalog_overview.jpg (one row of crops per package, at
most 12 evenly spaced sightings each; runs with more than 40 packages get catalog_overview_01.jpg, _02, ...)
and a printed summary. Parcels cut off by the edge of the camera's view (entering/leaving) are not
catalogued; parcel_pipeline.py records them as partial_parcels and draws them grey.

Frame analysis needs an empty-belt capture from the same camera placement (--empty-conveyor, or the dataset's
empty_conveyor): it gives the belt plane and masks the side guards. Re-using features does not require one.

Test datasets (datasets.json beside this script lists each dataset's folder, belt speed, empty belt and
conveyor transform; a dataset's entries override the manifest defaults):
    List them:           python parcel_catalog.py --list-datasets
    One dataset:         python parcel_catalog.py --dataset Overlap      (or its folder name, Test-Captures-Overlap)
    Several, in turn:    python parcel_catalog.py --dataset Standstill SpeedTest-01ms
    Every dataset:       python parcel_catalog.py --all
    Faster FastSpeed:    python parcel_catalog.py --dataset FastSpeed --workers 2 --image-every 10 --no-comparisons
Each dataset is written to ../data/zivid/results/Results-Catalog/<name>/ with its own fresh catalog plus features.jsonl, annotated
images and run_info.json. That folder is deleted before the dataset runs, so a re-run never mixes with an
earlier one; other datasets' folders are left alone, and a folder holding .zdf files is never deleted.
Datasets run one after another; a failing dataset is reported and the rest still run (exit code 1).
Moving datasets (speed_mm_s > 0) use the report's motion-aligned image for sticker and parcel analysis.

Performance options:
    --workers N          Saved-frame processes per dataset (default 1). Start with 2 if memory permits;
                         datasets still run sequentially, and feature/catalog order is unchanged.
    --timings            Write per-stage statistics in run_info.json for datasets (and pipeline_timings.json);
                         --input/--features write timings.json in --output-dir.
    --image-every N      Save the annotated *_features.jpg only for the 1st frame and every Nth frame after it
                         (default 1 = all). Every frame is still analysed, catalogued and in features.jsonl;
                         the catalog overview is unaffected. Example: --dataset FastSpeed --image-every 10
    --no-comparisons     Skip comparisons.csv. It has S*(S-1)/2 rows for S sightings (2.4 million, 364 MB for
                         FastSpeed), so long runs are otherwise report-bound.
CSV rows are streamed and only the shown overview crops are loaded. Nested/parallel timing totals are not
additive.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
import json
from pathlib import Path, PureWindowsPath
import sys
from math import exp, sqrt

import numpy as np
from scipy.optimize import linear_sum_assignment

from passage_tracking import PassageTracker, TemporalConfig

from yolo_detector import add_detector_arguments, detector_arguments, detector_options
OVERVIEW_ROWS_PER_PAGE = 40  # packages per overview image (JPEG allows at most 65535 px per side)
OVERVIEW_MAX_CROPS = 12  # sightings shown per package (evenly spaced, first and last included)


@dataclass
class CompareConfig:
    match_threshold: float = 0.89
    ambiguity_margin: float = 0.05
    universal_threshold: float = 0.30
    timestamp_gate: bool = False
    weights: dict = field(default_factory=lambda: {
        "dimension1": 1.0,
        "dimension2": 1.0,
        "dimension3": 0.025,
        "volume": 0.10,
        "color": 1.0,
    })
    dimension_tolerance_fraction: float = 0.10
    volume_tolerance: float = 0.12
    color_tolerance: float = 10.0  # CIE76 distance in CIELAB giving a color similarity of about 0.61.
    label_weights: dict = field(default_factory=lambda: {
        "dimension1": 1.0,
        "dimension2": 1.0,
        "position": 1.0,
        "angle": 1.0,
        "color": 1.0,
    })
    label_size_tolerance: float = 0.1 # percentage
    label_position_tolerance: float = 0.0972 # normalized
    label_angle_tolerance_deg: float = 9.48
    label_color_tolerance: float = 10.0  # CIE76 distance in CIELAB giving a color similarity of about 0.61.


LABEL_UP_NAME = "FastSpeed-MainDataV2"
LABEL_UP_FOLDER = f"Test-Captures-{LABEL_UP_NAME}"
LABEL_UP_TRACKING = TemporalConfig(
    min_lap_s=0.0,
    max_gap_s=4.0,
    position_tolerance_mm=90.0,
    velocity_plane_mm_s=(-1.9801009679225972, 199.9901977601823),
    frame_interval_s=0.23601776745498587,
    image_mm_per_px=0.46733900978454795,
)


def _gauss(difference, tolerance):
    return exp(-0.5 * (difference / tolerance) ** 2)


def _delta_e(lab_a, lab_b):
    """CIE76 distance between two OpenCV Lab8 colours."""
    scale = np.array([100.0 / 255.0, 1.0, 1.0])
    return float(np.linalg.norm((np.asarray(lab_a) - np.asarray(lab_b)) * scale))


def _codes(observation):
    return [b for label in observation.get("labels", []) for b in label.get("barcodes", [])]


def _values(observation):
    values = observation.get("barcodes") or []
    decoded = {code.get("text") for code in _codes(observation)}
    return (set(values) | decoded) - {None, "", "blank"}


def _relative_deviation(a, b):
    mean = (abs(a) + abs(b)) / 2
    return abs(a - b) / mean if mean else 0.0


def _dimension_similarities(a, b, tolerance):
    if a is None or b is None:
        return {}
    return {f"dimension{index}": _gauss(_relative_deviation(first, second), tolerance)
            for index, (first, second) in enumerate(zip(a, b), start=1)}


def _weighted_score(similarities, weights):
    """Multiply the available similarities raised to their weights (report equation 21)."""
    confidence = 1.0
    active = {}
    for name, similarity in similarities.items():
        weight = weights[name]
        if weight > 0:
            confidence *= similarity ** weight
            active[name] = similarity
    return confidence if active else 0.0, active


def _size(record, width_key):
    length, width = record.get("length_mm"), record.get(width_key)
    return None if length is None or width is None else sorted((length, width), reverse=True)


def _nearly_square(sides):
    return sides is not None and min(sides) > 0.85 * max(sides)


def _label_sides(label, measured_size):
    corners = np.asarray(label.get("corners_px"))
    if corners.shape != (4, 2):
        return measured_size
    return np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)


def label_similarity(a: dict, b: dict, quarter_turns=0, config: CompareConfig | None = None, *, barcode=False):
    """Compare one label pair or one barcode pair using report sections 7.0.7, 7.0.8 and 8.4."""
    cfg = config or CompareConfig()
    width_key = "height_mm" if barcode else "width_mm"
    size_a, size_b = _size(a, width_key), _size(b, width_key)
    parts = _dimension_similarities(size_a, size_b, cfg.label_size_tolerance)
    if not barcode and a.get("paper_lab") is not None and b.get("paper_lab") is not None:
        parts["color"] = _gauss(_delta_e(a["paper_lab"], b["paper_lab"]), cfg.label_color_tolerance)
    pose_a, pose_b = a.get("on_parcel") or {}, b.get("on_parcel") or {}
    center_a, center_b = pose_a.get("center_uv"), pose_b.get("center_uv")
    if center_a is not None and center_b is not None:
        center_b = np.asarray(center_b)
        for _ in range(quarter_turns % 4):
            center_b = np.array([1.0 - center_b[1], center_b[0]])
        distance = np.linalg.norm(np.asarray(center_a) - center_b) / sqrt(2)
        parts["position"] = _gauss(distance, cfg.label_position_tolerance)
    angle_a, angle_b = pose_a.get("angle_deg"), pose_b.get("angle_deg")
    if angle_a is not None and angle_b is not None:
        angle_delta = angle_a - (angle_b + 90 * quarter_turns)
        angle_gap_deg = abs((angle_delta + 90) % 180 - 90)
        if not barcode and _nearly_square(_label_sides(a, size_a)) and _nearly_square(_label_sides(b, size_b)):
            # Either edge can be the longest without changing the label's position.
            angle_gap_deg = min(angle_gap_deg, 90 - angle_gap_deg)
        parts["angle"] = _gauss(angle_gap_deg, cfg.label_angle_tolerance_deg)
    return _weighted_score(parts, cfg.label_weights)


def _match_stickers(a, b, turns, cfg, *, barcode=False):
    if not a or not b:
        return []
    scores = np.array([[label_similarity(x, y, turns, cfg, barcode=barcode)[0] for y in b] for x in a])
    rows, cols = linear_sum_assignment(-scores)
    return [(int(i), int(j), float(scores[i, j])) for i, j in zip(rows, cols)]


def dimensions(observation):
    """Three dimensions in descending order, regardless of which face is up."""
    values = observation.get("dimensions_mm")
    if values is None:
        values = [observation.get("length_mm"), observation.get("width_mm"),
                  observation.get("height_mm", observation.get("max_height_mm"))]
    return None if len(values) != 3 or any(not v for v in values) else sorted(values, reverse=True)


def _parcel_sides(observation):
    size = _size(observation, "width_mm")
    if size is not None:
        return size
    dims = dimensions(observation)
    return dims[:2] if dims is not None else None


def compare_identity(a: dict, b: dict, config: CompareConfig | None = None, *, all_turns=False):
    """Compare sticker geometry and appearance after the universal gate."""
    cfg = config or CompareConfig()
    labels_a, labels_b = [[item for item in p.get("labels", []) if item.get("boundary") != "barcode_only"]
                          for p in (a, b)]
    codes_a, codes_b = _codes(a), _codes(b)
    result = {"score": None, "features": {}, "label_pairs": [], "barcode_pairs": [], "turn_deg": 0}
    sticker_count = min(len(labels_a), len(labels_b)) + min(len(codes_a), len(codes_b))
    if not sticker_count:
        return result
    # Passages of one near-square parcel can swap measured length/width, so temporal matching tries every turn.
    square = all_turns or (_nearly_square(_parcel_sides(a)) and _nearly_square(_parcel_sides(b)))
    for turns in ((0, 1, 2, 3) if square else (0, 2)):
        labels = _match_stickers(labels_a, labels_b, turns, cfg)
        codes = _match_stickers(codes_a, codes_b, turns, cfg, barcode=True)
        features = {kind: sum(pair[2] for pair in pairs) / len(pairs)
                    for kind, pairs in (("labels", labels), ("barcodes", codes)) if pairs}
        score = sum(pair[2] for pair in labels + codes) / sticker_count
        if result["score"] is None or score > result["score"]:
            result.update(score=score, features=features, label_pairs=labels, barcode_pairs=codes, turn_deg=turns * 90)
    return result


def compare_physical(a: dict, b: dict, config: CompareConfig | None = None):
    """Section 8.3, the product of the available weighted Gaussian similarities."""
    cfg = config or CompareConfig()
    features = {}
    volume_a, volume_b = a.get("volume_cm3"), b.get("volume_cm3")
    if volume_a is not None and volume_b is not None:
        features["volume"] = _gauss(_relative_deviation(volume_a, volume_b), cfg.volume_tolerance)
    features.update(_dimension_similarities(dimensions(a), dimensions(b), cfg.dimension_tolerance_fraction))
    color_delta_e = None
    if a.get("color_lab") is not None and b.get("color_lab") is not None:
        color_delta_e = _delta_e(a["color_lab"], b["color_lab"])
        features["color"] = _gauss(color_delta_e, cfg.color_tolerance)
    score, active = _weighted_score(features, cfg.weights)
    return score, active, color_delta_e


def compare_observations(a: dict, b: dict, config: CompareConfig | None = None, *, all_turns=False):
    """Run the report's timestamp, decoded barcode, universal and sticker cascade."""
    cfg = config or CompareConfig()
    details = {"stage": "features", "physical": None, "identity": None, "features": {},
               "rule": None, "label_pairs": [], "barcode_pairs": [], "turn_deg": 0}
    confidence = 0.0
    if cfg.timestamp_gate and a.get("timestamp") and b.get("timestamp"):
        first, second = (datetime.fromisoformat(p["timestamp"]) for p in (a, b))
        if (first.utcoffset() is None) == (second.utcoffset() is None):
            elapsed = abs((first - second).total_seconds())
            if 8 < elapsed < 100:
                details.update(stage="timestamp", rule="timestamp before minimum cycle time")
    if details["rule"] is None:
        values_a, values_b = _values(a), _values(b)
        if values_a and values_b:
            confidence = float(bool(values_a & values_b))
            details.update(stage="barcode", rule="same decoded barcode" if confidence else "different decoded barcodes")
    if details["rule"] is not None:
        details["breakdown"] = {"stage": details["stage"], "confidence": confidence,
                                "steps": [{"step": details["rule"], "change": confidence}]}
        return confidence, details

    physical, features, color_delta_e = compare_physical(a, b, cfg)
    identity = None
    boost = 0.0
    if physical < cfg.universal_threshold or not features:
        confidence = 0.0
        details["rule"] = "universal confidence below threshold"
    else:
        identity = compare_identity(a, b, cfg, all_turns=all_turns)
        sticker_score = identity["score"] or 0.0
        boost = (1.0 - physical) * sticker_score
        confidence = physical + boost

    # Record the calculation in the catalog.
    details["physical"] = round(physical, 3)
    steps = [{"step": "start", "change": 1.0}]
    remaining = 1.0
    parts = {}
    for name, value in features.items():
        weight = cfg.weights[name]
        factor = value ** weight
        loss = remaining * (1.0 - factor)
        remaining *= factor
        parts[name] = {"similarity": round(value, 3), "weight": weight,
                       "factor": round(factor, 3), "points_lost": round(loss, 3)}
        steps.append({"step": f"{name} similarity {value:.2f}", "change": -loss})
    if "color" in parts:
        parts["color"]["delta_e"] = round(color_delta_e, 1)

    if identity is None:
        steps.append({"step": details["rule"], "change": -remaining})
    else:
        if identity["score"] is not None:
            details.update(identity=round(identity["score"], 3), label_pairs=identity["label_pairs"],
                           barcode_pairs=identity["barcode_pairs"], turn_deg=identity["turn_deg"])
            steps.append({"step": "sticker boost", "change": boost})
        features.update(identity["features"])
    details["features"] = {name: round(value, 3) for name, value in features.items()}
    details["breakdown"] = {"stage": "universal and sticker features", "confidence": round(confidence, 3),
                            "physical_score": round(physical, 3), "features": parts,
                            "identity": identity, "steps": steps}
    return confidence, details


# ---------------------------------------------------------------------------------------- storage
def _same_file_key(file):
    """Relative and absolute paths of one capture compare equal."""
    return str(Path(file).resolve()).lower()


def short_name(file):
    """Readable sighting name: capture time, plus the frame number for a capture_sequence series."""
    stem = Path(file).stem
    return stem[:22] + (f"#{int(stem[-6:])}" if stem[-6:].isdigit() and len(stem) > 30 else "")


def _dims_text(summary):
    dims = summary["dimensions_mm"]
    return "? mm" if dims is None else " x ".join(f"{v:.0f}" for v in dims) + " mm"


def _config_from_dict(data):
    """CompareConfig from a saved catalog, ignoring settings that no longer exist (older catalog files)."""
    from dataclasses import fields

    defaults = CompareConfig()
    values = {}
    for f in fields(CompareConfig):
        if f.name not in data:
            continue
        value = data[f.name]
        if isinstance(value, dict):  # weights: keep current feature names, take over the saved values
            value = {**getattr(defaults, f.name), **{k: v for k, v in value.items() if k in getattr(defaults, f.name)}}
        values[f.name] = value
    return CompareConfig(**values)


@dataclass
class Sighting:
    file: str
    parcel_index: int  # P<index> in the annotated image of that file
    timestamp: str | None
    confidence: float | None  # confidence of the match that put it here (None = first sighting)
    reason: str  # why it was matched/added, readable
    observation: dict = field(repr=False)
    # How the confidence was built up (see compare_observations); for a new package: its best candidate
    breakdown: dict | None = None


@dataclass
class StoredParcel:
    id: str
    sightings: list = field(default_factory=list)
    passages: list = field(default_factory=list)

    @property
    def barcodes(self):
        return sorted(set().union(*(_values(s.observation) for s in self.sightings)))

    def summary(self):
        def median(key):
            values = [s.observation.get(key) for s in self.sightings if s.observation.get(key) is not None]
            return round(float(np.median(values)), 1) if values else None

        dims = [d for d in (dimensions(s.observation) for s in self.sightings) if d]
        return {"dimensions_mm": [round(float(v), 1) for v in np.median(dims, axis=0)] if dims else None,
                "volume_cm3": median("volume_cm3"),
                "labels": int(np.median([len(s.observation.get("labels", [])) for s in self.sightings])),
                "barcodes": self.barcodes}

    def to_dict(self):
        sightings = []
        for s in self.sightings:  # the long observation last, so the breakdown is easy to read
            item = asdict(s)
            observation = item.pop("observation")
            sightings.append({**item, "observation": observation})
        result = {"id": self.id, "seen": len(self.sightings), "summary": self.summary(), "sightings": sightings}
        if self.passages:
            result["passages"] = self.passages
        return result


def _median_available(records, key):
    values = [record[key] for record in records
              if record.get(key) is not None and np.isfinite(record[key]).all()]
    return np.median(values, axis=0).tolist() if values else None


def _circular_median(angles, period):
    values = np.asarray(angles, dtype=float) % period
    candidates = sorted(set(values.tolist()))
    return min(candidates, key=lambda value: (
        float(np.abs((values - value + period / 2) % period - period / 2).sum()), value))


def _aggregate_stickers(observations, cfg, *, barcode=False):
    frames = []
    anchor = None
    for observation in observations:
        items = (_codes(observation) if barcode else
                 [item for item in observation.get("labels", []) if item.get("boundary") != "barcode_only"])
        if not items:
            continue
        turns = 0 if anchor is None else compare_identity(anchor, observation, cfg, all_turns=True)["turn_deg"] // 90
        if anchor is None:
            anchor = observation
        aligned = deepcopy(items)
        for item in aligned:
            pose = item.get("on_parcel") or {}
            if pose.get("center_uv") is not None:
                center = np.asarray(pose["center_uv"])
                for _ in range(turns):
                    center = np.array([1 - center[1], center[0]])
                pose["center_uv"] = center.tolist()
            if pose.get("angle_deg") is not None:
                pose["angle_deg"] = (pose["angle_deg"] + turns * 90) % 180
        frames.append(aligned)
    if not frames:
        return []
    # The tracker already proved one parcel, so its stickers are trusted to recur in every frame:
    # one group per sticker (most common count, ties keep more), every detection assigned without a threshold.
    counts = {}
    for items in frames:
        counts[len(items)] = counts.get(len(items), 0) + 1
    count = max(counts, key=lambda n: (counts[n], n))
    seed = next(i for i, items in enumerate(frames) if len(items) == count)
    groups = [[item] for item in frames[seed]]
    for i, items in enumerate(frames):
        if i == seed:
            continue
        medians = [_group_median(group, barcode) for group in groups]
        for g, j, _ in _match_stickers(medians, items, 0, cfg, barcode=barcode):
            groups[g].append(items[j])
    return [_group_median(group, barcode) for group in groups]


def _group_median(group, barcode):
    item = {}
    width_key = "height_mm" if barcode else "width_mm"
    sizes = [_size(record, width_key) for record in group]
    sizes = [size for size in sizes if size is not None and np.isfinite(size).all()]
    if sizes:
        item["length_mm"], item[width_key] = np.median(sizes, axis=0).tolist()
    lab = _median_available(group, "paper_lab")
    if lab is not None and not barcode:
        item["paper_lab"] = lab
    poses = [record.get("on_parcel") or {} for record in group]
    pose = {}
    center = _median_available(poses, "center_uv")
    if center is not None:
        pose["center_uv"] = center
    angles = [record["angle_deg"] for record in poses
              if record.get("angle_deg") is not None and np.isfinite(record["angle_deg"])]
    if angles:
        square = not barcode and all(
            _nearly_square(_label_sides(record, _size(record, width_key))) for record in group)
        period = 90 if square else 180
        pose["angle_deg"] = _circular_median(angles, period)
    if pose:
        item["on_parcel"] = pose
    if barcode:
        item["text"] = next((record["text"] for record in group if record.get("text")), None)
    else:
        item["barcodes"] = []
    return item


def aggregate_passage(observations, config=None):
    """Available measurements only; each recurring sticker gets one group, assigned geometrically, never by list index."""
    cfg = config or CompareConfig()
    result = {"barcodes": sorted(set().union(*(_values(record) for record in observations)))}
    dims = [dimensions(record) for record in observations]
    dims = [value for value in dims if value is not None and np.isfinite(value).all()]
    if dims:
        result["dimensions_mm"] = np.median(dims, axis=0).tolist()
    for key in ("volume_cm3", "color_lab"):
        value = _median_available(observations, key)
        if value is not None:
            result[key] = value
    result["labels"] = _aggregate_stickers(observations, cfg)
    codes = _aggregate_stickers(observations, cfg, barcode=True)
    if codes:
        result["labels"].append({"boundary": "barcode_only", "barcodes": codes})
    return result


class ParcelCatalog:
    """Stores each package once; every new sighting is matched against all stored sightings."""

    def __init__(self, config: CompareConfig | None = None, max_age_s: float | None = None,
                 temporal: TemporalConfig | None = None):
        self.config = config or CompareConfig()
        if temporal is not None:
            self.config = replace(self.config, timestamp_gate=False)
        self.max_age_s = max_age_s  # teammate's parcelMaxAge; None keeps everything
        self.parcels: list[StoredParcel] = []
        self._next_id = 1
        self.temporal = temporal
        self.passage_tracker = PassageTracker(temporal) if temporal is not None else None
        self.passage_packages = {}
        self.last_temporal_exclusions = []

    @property
    def files(self):
        return {_same_file_key(s.file) for p in self.parcels for s in p.sightings}

    def compare(self, observation, stored: StoredParcel):
        """Best match against any earlier sighting of the package (each sighting may show another side/turn)."""
        best = None
        for s in stored.sightings:
            confidence, details = compare_observations(observation, s.observation, self.config)
            if best is None or confidence > best[0]:
                details["breakdown"] = {"package": stored.id, "compared_with": f"{short_name(s.file)} P{s.parcel_index}",
                                        **details["breakdown"]}
                best = (confidence, details)
        return best

    def replay_temporal(self, records):
        """Track the entire ordered input, then match each completed passage to all earlier passages."""
        if self.temporal is None:
            raise ValueError("Completed-passage replay requires temporal settings")
        if self.parcels:
            raise ValueError("Temporal replay requires a fresh catalog")
        records = list(records)
        passages = {}
        seen = set()
        frames = []
        recording = None
        for ordinal, record in enumerate(records):
            file = str(record["file"])
            if _same_file_key(file) in seen:
                continue
            seen.add(_same_file_key(file))
            if self.temporal.frame_interval_s is None:
                current = record.get("run_id")
                if current is None:
                    series, _, number = PureWindowsPath(file).stem.rpartition("_")
                    current = series if series and number.isdigit() else None
                if recording is not None and current != recording:
                    self.passage_tracker.finish()
                    self.passage_tracker.last_timestamp = None
                recording = current
            tracked = self.passage_tracker.assign(record["parcels"], file, record.get("timestamp"))
            frames.append((file, []))
            for index, (observation, track) in enumerate(zip(record["parcels"], tracked)):
                now = self.passage_tracker.last_timestamp
                seconds = now.timestamp() if isinstance(now, datetime) else now.total_seconds()
                passage = passages.setdefault(track["id"], {
                    "id": track["id"], "recording": recording if recording is not None else self.passage_tracker.recording,
                    "start": seconds, "end": seconds, "first_frame": ordinal, "last_frame": ordinal,
                    "sightings": []})
                passage.update(end=seconds, last_frame=ordinal)
                sighting = Sighting(file, index, observation.get("timestamp"), None, "",
                                    {**deepcopy(observation), "passage": track})
                passage["sightings"].append(sighting)
                frames[-1][1].append((passage["id"], sighting))
        self.passage_tracker.finish()
        ordered = list(passages.values())
        for passage in ordered:
            passage["aggregate"] = aggregate_passage(
                [s.observation for s in passage["sightings"]], self.config)
        assignments = {}
        evidence = {}
        exclusions = {i: [] for i in range(len(ordered))}
        members = []  # passage indices per package, in assignment order

        def conflict(a, b):
            if self.temporal.frame_interval_s is None:
                overlap = max(a["start"], b["start"]) <= min(a["end"], b["end"])
            else:
                overlap = (a["recording"] == b["recording"]
                           and max(a["first_frame"], b["first_frame"]) <= min(a["last_frame"], b["last_frame"]))
            if overlap:
                return "overlapping passages"
            if self.temporal.min_lap_s and abs(a["start"] - b["start"]) < self.temporal.min_lap_s:
                return "temporal exclusion: passage before minimum lap time"
            return None

        while len(assignments) < len(ordered):
            # A batch is every waiting passage on the belt when the next one completes; all
            # passages that ended before a batch member started are already assigned.
            end = min(p["last_frame"] for i, p in enumerate(ordered) if i not in assignments)
            batch = [i for i, p in enumerate(ordered) if i not in assignments and p["first_frame"] <= end]
            scores = np.zeros((len(batch), len(members)))
            eligible = np.zeros(scores.shape, dtype=bool)
            for row, i in enumerate(batch):
                passage = ordered[i]
                for j, owned in enumerate(members):
                    blocked = next(((k, rule) for k in owned if (rule := conflict(passage, ordered[k]))), None)
                    if blocked is not None:
                        exclusions[i].append({"package": f"PKG-{j + 1:03d}", "rule": blocked[1],
                                              "elapsed_s": passage["start"] - ordered[blocked[0]]["start"]})
                        continue
                    best = None
                    for k in owned:
                        if ordered[k]["last_frame"] >= passage["first_frame"]:
                            continue
                        score, details = compare_observations(passage["aggregate"], ordered[k]["aggregate"],
                                                              self.config, all_turns=True)
                        if best is None or score > best[0]:
                            best = (score, details, k)
                    if best is None:
                        continue
                    evidence[i, j] = best
                    scores[row, j] = best[0]
                    eligible[row, j] = best[0] >= self.config.match_threshold
            if members:
                for row, j in zip(*linear_sum_assignment(np.where(eligible, scores, 0), maximize=True)):
                    if eligible[row, j]:
                        assignments[batch[row]] = j
            for i in batch:
                if i not in assignments:
                    assignments[i] = len(members)
                    members.append([])
                members[assignments[i]].append(i)
        self.parcels = [StoredParcel(f"PKG-{j + 1:03d}") for j in range(len(members))]
        self._next_id = len(self.parcels) + 1
        for i, passage in enumerate(ordered):
            j = assignments[i]
            stored = self.parcels[j]
            description = {key: value for key, value in passage.items() if key != "sightings"}
            description["sighting_count"] = len(passage["sightings"])
            stored.passages.append(deepcopy(description))
            if i == members[j][0]:
                compared = None
                confidence, reason, details = None, "new package (no earlier passage matched)", {}
            else:
                confidence, details, k = evidence[i, j]
                compared = ordered[k]
                reason = details["rule"] or self._strongest(details)
                alternatives = [(score, other) for (index, other), (score, _, _) in evidence.items()
                                if index == i and other != j]
                if alternatives and confidence - max(alternatives)[0] < self.config.ambiguity_margin:
                    reason += f" (ambiguous: PKG-{max(alternatives)[1] + 1:03d} scored {max(alternatives)[0]:.2f})"
            rejected = list(exclusions[i])
            for other, owner in assignments.items():
                if other != i and owner == j and conflict(passage, ordered[other]):
                    raise RuntimeError("Conflicting passages assigned the same package")
            # Include exclusions against later returns too, without changing the recorded evidence.
            for (index, owner), (score, _, _) in evidence.items():
                if index != i or score < self.config.match_threshold:
                    continue
                for other, assigned in assignments.items():
                    rule = conflict(passage, ordered[other]) if other != i and assigned == owner else None
                    if rule and not any(item["package"] == self.parcels[owner].id for item in rejected):
                        rejected.append({"package": self.parcels[owner].id, "rule": rule,
                                         "elapsed_s": abs(passage["start"] - ordered[other]["start"])})
            breakdown = {"package": stored.id,
                         "compared_with_passage": None if compared is None else compared["id"],
                         "passage": deepcopy(description),
                         "compared_aggregate": None if compared is None else deepcopy(compared["aggregate"]),
                         "appearance": details.get("breakdown"), "temporal_exclusions": rejected,
                         "assignment": "new package" if compared is None else "best earlier passage match",
                         "candidates": [{"package": self.parcels[owner].id, "confidence": score,
                                         "compared_with_passage": ordered[k]["id"],
                                         "breakdown": candidate["breakdown"]}
                                        for (index, owner), (score, candidate, k) in evidence.items() if index == i]}
            for sighting in passage["sightings"]:
                sighting.confidence = None if confidence is None else round(confidence, 3)
                sighting.reason = reason
                sighting.breakdown = deepcopy(breakdown)
                stored.sightings.append(sighting)
            self.passage_packages[passage["id"]] = stored.id
        return [(file, [(self.passage_packages[key], sighting) for key, sighting in sightings])
                for file, sightings in frames]

    def add_frame(self, file, observations: list[dict], diagnostics=None):
        """Add all parcels of one frame. Returns [(package id, confidence or None, reason)] per parcel."""
        from scipy.optimize import linear_sum_assignment

        if self.temporal is not None:
            raise ValueError("Temporal matching is deferred; use replay_temporal with the complete ordered input")

        file = str(file)
        if _same_file_key(file) in self.files:  # re-running on the same captures must not create duplicates
            results = [(p.id, None, "already in catalog") for p in self.parcels for s in p.sightings
                       if _same_file_key(s.file) == _same_file_key(file)]
            if diagnostics is not None and diagnostics.wants("matching"):
                diagnostics.record("matching", "catalog_replay", status="not applicable",
                                   explanation="This frame is already present in the in-memory replay history.",
                                   frame=file)
            return results
        self.last_temporal_exclusions = []
        scores = np.zeros((len(observations), len(self.parcels)))
        details = {}
        for i, observation in enumerate(observations):
            for j, stored in enumerate(self.parcels):
                scores[i, j], details[i, j] = self.compare(observation, stored)
        matched = {}
        if scores.size:
            # Only scores above the threshold take part, so a sub-threshold pairing never costs a real match.
            eligible = np.where(scores >= self.config.match_threshold, scores, 0.0)
            for i, j in zip(*linear_sum_assignment(-eligible)):  # one package per parcel in the frame
                if scores[i, j] >= self.config.match_threshold:
                    matched[i] = j
        results = []
        for i, observation in enumerate(observations):
            breakdown = None
            if i in matched:
                j = matched[i]
                stored, confidence = self.parcels[j], float(scores[i, j])
                breakdown = details[i, j]["breakdown"]
                reason = details[i, j]["rule"] or self._strongest(details[i, j])
                others = scores[i].copy()
                others[j] = -1.0
                if len(others) > 1 and confidence - others.max() < self.config.ambiguity_margin:
                    reason += f" (ambiguous: {self.parcels[int(np.argmax(others))].id} scored {others.max():.2f})"
            else:
                stored, confidence = StoredParcel(f"PKG-{self._next_id:03d}"), None
                self._next_id += 1
                best = scores[i].max() if scores.shape[1] else None
                if best is not None:
                    breakdown = {"best_candidate_not_matched": details[i, int(np.argmax(scores[i]))]["breakdown"]}
                if best is None:
                    reason = "new package"
                elif best >= self.config.match_threshold:  # its best package went to another parcel here
                    taken = int(np.argmax(scores[i]))
                    holder = next((k for k, j in matched.items() if j == taken), None)
                    reason = (f"new package (best match {self.parcels[taken].id} {best:.2f} "
                              f"fits {'another parcel' if holder is None else f'P{holder}'} of this frame better)")
                else:
                    reason = f"new package (best match {best:.2f} < {self.config.match_threshold})"
                self.parcels.append(stored)
            stored.sightings.append(Sighting(file, i, observation.get("timestamp"),
                                             None if confidence is None else round(confidence, 3), reason, observation,
                                             breakdown))
            results.append((stored.id, confidence, reason))
        self.remove_old_parcels()
        if diagnostics is not None and diagnostics.wants("matching"):
            diagnostics.record("matching", "score_matrix", status="completed",
                               explanation="Scores and one-to-one assignment from the replayed in-memory catalog.",
                               parcels=len(observations), packages=len(self.parcels),
                               threshold=self.config.match_threshold, scores=scores,
                               selected={f"P{index}": {"package": package, "confidence": confidence,
                                                       "reason": reason, "breakdown":
                                                           self.parcels[int(package.split("-")[-1]) - 1]
                                                           .sightings[-1].breakdown}
                                         for index, (package, confidence, reason) in enumerate(results)})
        return results

    @staticmethod
    def _strongest(details):
        top = sorted(details["features"].items(), key=lambda item: -item[1])[:4]
        return "matched on " + ", ".join(f"{name} {value:.2f}" for name, value in top)

    def remove_old_parcels(self, now: datetime | None = None):
        if self.max_age_s is None:
            return []
        stamps = [datetime.fromisoformat(s.timestamp) for p in self.parcels for s in p.sightings if s.timestamp]
        now = now or (max(stamps) if stamps else None)
        removed = []
        for parcel in list(self.parcels):
            last = max((datetime.fromisoformat(s.timestamp) for s in parcel.sightings if s.timestamp), default=None)
            if now is not None and last is not None and (now - last).total_seconds() > self.max_age_s:
                self.parcels.remove(parcel)
                removed.append(parcel.id)
                print(f"{parcel.id} removed from the catalog (not seen for {self.max_age_s:.0f} s)")
        return removed

    # ---- persistence
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"config": asdict(self.config), "max_age_s": self.max_age_s, "next_id": self._next_id,
                "parcels": [p.to_dict() for p in self.parcels]}
        if self.temporal is not None:
            data["temporal"] = self.temporal.to_dict()
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path, config: CompareConfig | None = None):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("temporal") is not None:
            raise ValueError("Temporal catalogs are replay outputs; replay ordered features into a fresh catalog "
                             "rather than extending without reconstructed passage state")
        catalog = cls(config or _config_from_dict(data.get("config", {})), data.get("max_age_s"))
        catalog._next_id = data.get("next_id", 1)
        for item in data["parcels"]:
            catalog.parcels.append(StoredParcel(item["id"], [Sighting(**s) for s in item["sightings"]]))
        return catalog

    # ---- reporting
    def describe(self):
        sightings = sum(len(p.sightings) for p in self.parcels)
        lines = [f"{len(self.parcels)} unique package(s) from {sightings} sighting(s)"]
        for parcel in self.parcels:
            s = parcel.summary()
            lines.append(f"  {parcel.id}: {_dims_text(s)}, "
                         f"{s['labels']} label(s), barcodes {s['barcodes'] or '-'}")
            for sighting in parcel.sightings:
                lines.append(f"      seen in {short_name(sighting.file)} as P{sighting.parcel_index}: {sighting.reason}"
                             + ("" if sighting.confidence is None else f" [confidence {sighting.confidence:.2f}]"))
        return "\n".join(lines)

    def iter_comparison_rows(self):
        """Yield every sighting pair in report order without retaining the quadratic report."""
        items = [(p.id, s) for p in self.parcels for s in p.sightings]
        names = list(self.config.weights) + ["labels", "barcodes"]
        for x in range(len(items)):
            for y in range(x + 1, len(items)):
                (id_a, a), (id_b, b) = items[x], items[y]
                confidence, details = compare_observations(a.observation, b.observation, self.config)
                yield {
                    "sighting_a": f"{short_name(a.file)}/P{a.parcel_index}", "package_a": id_a,
                    "sighting_b": f"{short_name(b.file)}/P{b.parcel_index}", "package_b": id_b,
                    "same_package": id_a == id_b, "same_frame": a.file == b.file,
                    "confidence": round(confidence, 3), "stage": details["stage"], "physical": details["physical"] if details["physical"] is not None else "",
                    "identity": "" if details["identity"] is None else details["identity"],
                    "rule": details["rule"] or "",
                    **{name: details["features"].get(name, "") for name in names},
                }

    def comparison_rows(self):
        """Every sighting pair as a list, for callers that need materialised rows."""
        return list(self.iter_comparison_rows())

    def write_comparisons(self, path):
        rows = self.iter_comparison_rows()
        first = next(rows, None)
        if first is None:
            return
        with Path(path).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(first))
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)

    def draw_overview(self, tile=260, rows_per_page=None, max_crops=None, images=None):
        """Overview pages: one row per package with crops of its sightings (from the PNG beside each .zdf).

        Yields one image per ``rows_per_page`` packages; each row shows at most ``max_crops`` evenly spaced
        sightings (always the first and last). Only the shown crops are read and kept. ``images`` maps
        ``(file, parcel_index)`` to a ready ``overview_crop``; those sightings need no PNG on disk.
        """
        import cv2

        rows_per_page = rows_per_page or OVERVIEW_ROWS_PER_PAGE
        max_crops = max_crops or OVERVIEW_MAX_CROPS
        images = images or {}
        shown = {parcel.id: _evenly_spaced(parcel.sightings, max_crops) for parcel in self.parcels}
        width = max((len(sightings) for sightings in shown.values()), default=1)
        row_width = 230 + width * (tile + 10)
        for start in range(0, max(len(self.parcels), 1), rows_per_page):
            page = self.parcels[start:start + rows_per_page]
            sources, crops, rows = {}, {}, []
            for parcel in page:
                for sighting in shown[parcel.id]:
                    key = sighting.file, sighting.parcel_index
                    if key in images:
                        crops[key] = images[key]
                    else:
                        sources.setdefault(Path(sighting.file).with_suffix(".png"), []).append(sighting)
            for png, sightings in sources.items():
                image = cv2.imread(str(png)) if png.exists() else None
                if image is None:
                    continue
                for sighting in sightings:
                    crop = overview_crop(image, sighting.observation.get("image_bbox_px"), tile)
                    if crop is not None:
                        crops[sighting.file, sighting.parcel_index] = crop
            image = None
            for parcel in page:
                row = np.full((tile + 30, row_width, 3), 40, np.uint8)
                s = parcel.summary()
                cv2.putText(row, parcel.id, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                cv2.putText(row, _dims_text(s).replace(" ", ""), (8, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                for k, text in enumerate(s["barcodes"][:4]):
                    cv2.putText(row, text[:22], (8, 110 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
                hidden = len(parcel.sightings) - len(shown[parcel.id])
                if hidden:
                    cv2.putText(row, f"{len(parcel.sightings)} sightings, +{hidden} not shown", (8, tile + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
                for k, sighting in enumerate(shown[parcel.id]):
                    x0 = 230 + k * (tile + 10)
                    crop = crops.pop((sighting.file, sighting.parcel_index), None)
                    if crop is not None:
                        row[5:5 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
                    name = short_name(sighting.file)
                    caption = f"{name[9:15]}{name[22:]} P{sighting.parcel_index}"
                    if sighting.confidence is not None:
                        caption += f" {sighting.confidence:.2f}"
                    cv2.putText(row, caption, (x0, tile + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                rows.append(row)
            yield np.vstack(rows) if rows else np.zeros((10, 10, 3), np.uint8)

    def write_outputs(self, output_dir, timings=None, comparisons=True):
        """Write comparisons.csv (unless ``comparisons`` is False) and the overview page(s); returns their paths.

        One page is ``catalog_overview.jpg``; more are ``catalog_overview_01.jpg``, ``_02`` ... (JPEG images
        are limited to 65535 px per side, so one image cannot hold a long run).
        """
        import cv2

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if comparisons:
            with timings.measure("comparison_export") if timings is not None else nullcontext():
                self.write_comparisons(output_dir / "comparisons.csv")
        for old in [output_dir / "catalog_overview.jpg", *output_dir.glob("catalog_overview_[0-9]*.jpg")]:
            old.unlink(missing_ok=True)
        written = []
        rows_per_page = OVERVIEW_ROWS_PER_PAGE
        page_count = max(1, -(-len(self.parcels) // rows_per_page))
        with timings.measure("overview_export") if timings is not None else nullcontext():
            for number, page in enumerate(self.draw_overview(rows_per_page=rows_per_page), 1):
                path = output_dir / ("catalog_overview.jpg" if page_count == 1 else f"catalog_overview_{number:02d}.jpg")
                if not cv2.imwrite(str(path), page):
                    raise RuntimeError(f"Could not write {path} ({page.shape[1]} x {page.shape[0]} px)")
                written.append(path)
        return written


def overview_crop(image, box, tile=260):
    """The parcel's ``image_bbox_px`` region of a BGR image, scaled to fit an overview tile (None if empty)."""
    import cv2

    if not box:
        return None
    x, y, w, h = box
    crop = image[max(y, 0):y + h, max(x, 0):x + w]
    if not crop.size:
        return None
    scale = tile / max(crop.shape[:2])
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _evenly_spaced(items, limit):
    if len(items) <= limit:
        return list(items)
    return [items[round(k * (len(items) - 1) / (limit - 1))] for k in range(limit)]


# -------------------------------------------------------------------------------------------- CLI
def frames_from_features(path):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            yield record["file"], record["parcels"]


DEFAULT_MANIFEST = Path(__file__).resolve().parent / "datasets.json"


@dataclass
class Dataset:
    """One test dataset from datasets.json, with every path resolved against the manifest's folder."""
    name: str
    input: Path
    speed_mm_s: float | None
    empty_conveyor: Path | None  # required to run; None only so --list-datasets can show what is missing
    conveyor_transform: Path | None
    output_dir: Path
    results_root: Path
    compare: CompareConfig = field(default_factory=CompareConfig)
    temporal: TemporalConfig | None = None


def load_datasets(manifest=DEFAULT_MANIFEST):
    """Read the dataset manifest; each dataset's entries override the manifest ``defaults``."""
    manifest = Path(manifest)
    if not manifest.is_file():
        raise ValueError(f"Dataset manifest not found: {manifest}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    base, defaults = manifest.resolve().parent, data.get("defaults", {})

    def path(value):
        return None if value is None else base / value

    datasets = {}
    for name, entry in data.get("datasets", {}).items():
        merged = {**defaults, **entry}
        if "input" not in merged:
            raise ValueError(f"Dataset {name!r} in {manifest} has no 'input' folder")
        root = path(merged.get("results_root", "Results-Catalog"))
        speed = merged.get("speed_mm_s", 0)
        temporal = TemporalConfig(**merged["temporal"]) if merged.get("temporal") else None
        if temporal is None and manifest.resolve() == DEFAULT_MANIFEST and name == LABEL_UP_NAME:
            temporal = LABEL_UP_TRACKING
        datasets[name] = Dataset(name, path(merged["input"]), None if speed is None else float(speed),
                                 path(merged.get("empty_conveyor")), path(merged.get("conveyor_transform")),
                                 root / name, root, CompareConfig(**merged.get("compare", {})),
                                 temporal)
    return datasets


def find_dataset(datasets, name):
    """Look a dataset up by its manifest name or its input folder name (case-insensitive)."""
    key = Path(name).name.lower()
    for dataset in datasets.values():
        if key in (dataset.name.lower(), dataset.input.name.lower()):
            return dataset
    raise ValueError(f"Unknown dataset {name!r}. Valid names: {', '.join(datasets)}")


def clean_output_dir(output_dir, results_root):
    """Delete and recreate a dataset's result folder.

    Refuses anything that is not strictly inside ``results_root`` or that holds .zdf recordings.
    """
    import shutil

    output_dir, results_root = Path(output_dir).resolve(), Path(results_root).resolve()
    if output_dir == results_root or results_root not in output_dir.parents:
        raise ValueError(f"Refusing to clean {output_dir}: not inside the results folder {results_root}")
    if output_dir.exists():
        if any(output_dir.rglob("*.zdf")):
            raise ValueError(f"Refusing to clean {output_dir}: it contains .zdf recordings")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)


def _check_dataset(dataset):
    if dataset.speed_mm_s is None:
        raise ValueError(f"Dataset {dataset.name!r} requires a measured speed_mm_s in datasets.json "
                         "or an explicit calibrated override in final_system_test.py")
    if not dataset.input.is_dir():
        raise ValueError(f"Input folder not found: {dataset.input}")
    record = ("record one with the same camera placement: python capture_sequence.py --count 1 --output-dir <folder>, "
              "then set the dataset's empty_conveyor in datasets.json")
    if dataset.empty_conveyor is None:
        raise ValueError(f"Dataset {dataset.name!r} has no empty_conveyor; {record}")
    if not dataset.empty_conveyor.exists():
        raise ValueError(f"Empty-conveyor capture not found: {dataset.empty_conveyor}; {record}")
    if dataset.speed_mm_s and dataset.conveyor_transform is None:
        raise ValueError(f"Dataset {dataset.name!r} needs a conveyor transform for motion correction")
    if dataset.conveyor_transform is not None and not dataset.conveyor_transform.is_file():
        raise ValueError(f"Conveyor transform not found: {dataset.conveyor_transform}")
    frames = sorted(dataset.input.glob("*.zdf"))
    if not frames:
        raise ValueError(f"No .zdf files in {dataset.input}")
    return frames


def _pipeline_arguments(inputs, output_dir, empty_conveyor, timings, workers, image_every, extra=()):
    args = ["--input", *map(str, inputs), "--output-dir", str(output_dir),
            "--results", str(output_dir / "features.jsonl")]
    if timings:
        args += ["--timings", str(output_dir / "pipeline_timings.json")]
    if workers != 1:
        args += ["--workers", str(workers)]
    if image_every != 1:
        args += ["--image-every", str(image_every)]
    args += ["--empty-conveyor", str(empty_conveyor)]
    return args + list(extra)


def _forwarded_arguments(args):
    """Detector and report-figure options that the catalog passes on to parcel_pipeline.py."""
    extra = detector_arguments(args.detectors)
    if args.report_figures is not None:
        extra += ["--report-figures", str(args.report_figures), "--report-every", str(args.report_every)]
    return extra


def run_dataset(dataset, config: CompareConfig | None = None, max_age_s: float | None = None,
                timings=False, workers=1, image_every=1, comparisons=True, extra=()):
    """Clean the dataset's result folder, analyse every frame into a fresh catalog and write run_info.json."""
    from parcel_pipeline import StageTimings, main as pipeline_main

    frames = _check_dataset(dataset)
    if dataset.temporal is not None:
        if not np.isclose(np.linalg.norm(dataset.temporal.velocity_plane_mm_s), dataset.speed_mm_s, rtol=0.05):
            raise ValueError("Tracking calibration must agree with belt speed within 5%")
        if max_age_s is not None:
            raise ValueError("Passage tracking requires the full catalog. Omit --max-age.")
    out = dataset.output_dir
    clean_output_dir(out, dataset.results_root)
    started = datetime.now()
    print(f"\n=== {dataset.name}: {len(frames)} frame(s) from {dataset.input} -> {out}", flush=True)
    results = out / "features.jsonl"
    measured = StageTimings(timings)
    pipeline_args = _pipeline_arguments([dataset.input], out, dataset.empty_conveyor, timings, workers, image_every,
                                        extra)
    if dataset.speed_mm_s:
        pipeline_args += ["--speed", str(dataset.speed_mm_s)]
    if dataset.conveyor_transform is not None:
        pipeline_args += ["--conveyor-transform", str(dataset.conveyor_transform)]
    if dataset.temporal is not None and dataset.temporal.frame_interval_s is None:
        pipeline_args.append("--track-positions")
    code = pipeline_main(pipeline_args)
    if code:
        raise RuntimeError(f"parcel_pipeline exited with code {code}")

    catalog = ParcelCatalog(config or dataset.compare, max_age_s, temporal=dataset.temporal)
    print("\nMatching against the catalog:")
    with measured.measure("catalog_matching"):
        frames = list(frames_from_features(results))
        if catalog.temporal is not None:
            catalog.replay_temporal({"file": file, "parcels": parcels} for file, parcels in frames)
        else:
            for file, parcels in frames:
                catalog.add_frame(file, parcels)
    with measured.measure("save_catalog"):
        catalog.save(out / "parcel_catalog.json")
    overview = catalog.write_outputs(out, timings=measured, comparisons=comparisons)
    print(catalog.describe())
    info = {
        "dataset": dataset.name,
        "input": str(dataset.input),
        "frames": len(frames),
        "speed_mm_s": dataset.speed_mm_s,
        "workers": workers,
        "image_every": image_every,
        "comparisons": comparisons,
        "overview_pages": [path.name for path in overview],
        "color_correction": bool(dataset.speed_mm_s),
        "conveyor_transform": str(dataset.conveyor_transform) if dataset.conveyor_transform is not None else None,
        "empty_conveyor": str(dataset.empty_conveyor),
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "packages": len(catalog.parcels),
        "barcodes": len({code for parcel in catalog.parcels for code in parcel.barcodes}),
    }
    if dataset.temporal is not None:
        info["temporal"] = dataset.temporal.to_dict()
    if extra:
        info["pipeline_options"] = list(extra)
    if timings:
        info["timings"] = {
            "pipeline": json.loads((out / "pipeline_timings.json").read_text(encoding="utf-8")),
            "catalog": measured.summary(),
        }
    (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Results: {out.resolve()}", flush=True)
    return info


def run_datasets(datasets, config: CompareConfig | None = None, max_age_s: float | None = None,
                 timings=False, workers=1, image_every=1, comparisons=True, extra=()):
    """Run datasets strictly one after another; a failure is reported and the next dataset still runs."""
    rows = []
    for dataset in datasets:
        try:
            info = run_dataset(dataset, config, max_age_s, timings=timings, workers=workers, image_every=image_every,
                               comparisons=comparisons, extra=extra)
            rows.append((dataset.name, info["frames"], info["packages"], info["barcodes"], "ok"))
        except Exception as error:
            print(f"\n{dataset.name} FAILED: {error}", file=sys.stderr, flush=True)
            rows.append((dataset.name, "-", "-", "-", f"FAILED: {error}"))
    header = ("dataset", "frames", "packages", "barcodes", "status")
    widths = [max(len(str(row[k])) for row in [header, *rows]) for k in range(4)]
    print("\nSummary:")
    for row in [header, *rows]:
        print("  " + "  ".join(str(value).ljust(width) for value, width in zip(row, widths)) + "  " + str(row[4]))
    return 1 if any(row[4] != "ok" for row in rows) else 0


def list_datasets(datasets):
    for dataset in datasets.values():
        extras = []
        if dataset.empty_conveyor is None or not dataset.empty_conveyor.exists():
            extras.append("EMPTY BELT MISSING")
        if dataset.conveyor_transform is not None:
            extras.append(dataset.conveyor_transform.name)
        frames = len(list(dataset.input.glob("*.zdf"))) if dataset.input.is_dir() else "missing"
        speed = "UNKNOWN" if dataset.speed_mm_s is None else f"{dataset.speed_mm_s:g}"
        print(f"{dataset.name:<16} {dataset.input.name:<36} {speed:>5} mm/s  {frames:>4} frame(s)"
              + (f"  ({', '.join(extras)})" if extras else ""))


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Analyse saved captures or re-use features to identify and catalog parcels.",
        epilog=r"""Examples (run from zivid_detection):
  python parcel_catalog.py --list-datasets
  python parcel_catalog.py --dataset SpeedTest-01ms
  python parcel_catalog.py --dataset Overlap --workers 2 --image-every 10 --no-comparisons
  python parcel_catalog.py --input ..\data\zivid\raw\Test-Captures-Overlap --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --output-dir ..\data\zivid\results\Results-Overlap
  python parcel_catalog.py --features ..\data\zivid\results\Results-Overlap\features.jsonl --output-dir ..\data\zivid\results\Results-Rematch --reset

Dataset runs delete and rebuild each selected dataset's results folder. They use the manifest's empty-belt
capture and conveyor settings, and always start a fresh catalog. For --input, the empty-belt capture must
match the camera placement; moving-belt colour correction is only applied when using a dataset.
--features reuses existing analysis and does not require an empty-belt capture.
See README.md for workflows and PIPELINE_README.md for detection details.""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", nargs="+", type=Path, help="Analyse these .zdf files/folders")
    source.add_argument("--features", nargs="+", type=Path, help="Re-use features.jsonl from parcel_pipeline.py")
    source.add_argument("--dataset", nargs="+", metavar="NAME",
                        help="Run manifest datasets sequentially (name or folder name); "
                             "delete and rebuild each dataset's results folder")
    source.add_argument("--all", action="store_true", help="Run every dataset in the manifest, one after another")
    source.add_argument("--list-datasets", action="store_true", help="Show the datasets in the manifest")
    parser.add_argument("--preset", metavar="NAME",
                        help="Use a manifest dataset's matching and tracking settings with --features")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="Dataset manifest (default: datasets.json beside this script)")
    parser.add_argument("--empty-conveyor", type=Path,
                        help="Empty-belt .zdf or folder (newest .zdf); required with --input")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data" / "zivid" / "results" / "Results-Catalog",
                        help="Output folder for --input/--features (datasets use the manifest's results_root)")
    parser.add_argument("--catalog", type=Path,
                        help="Catalog JSON for --input/--features (default: parcel_catalog.json in --output-dir)")
    parser.add_argument("--reset", action="store_true",
                        help="Start a fresh catalog for --input/--features instead of extending an existing one")
    parser.add_argument("--threshold", type=float,
                        help=f"Match confidence threshold (default: {CompareConfig.match_threshold})")
    parser.add_argument("--max-age", type=float, help="Forget packages not seen for this many seconds")
    parser.add_argument("--timings", action="store_true",
                        help="Save stage statistics (dataset run_info.json, otherwise timings.json in --output-dir)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Saved-frame processes for --input or each dataset (default: 1); try 2 if memory permits")
    parser.add_argument("--image-every", type=int, default=1, metavar="N",
                        help="Save the annotated *_features.jpg of the 1st frame and then every Nth frame "
                             "(default: 1, every frame); all frames are still analysed and catalogued")
    parser.add_argument("--no-comparisons", action="store_true",
                        help="Do not write comparisons.csv (every sighting pair; very large for long runs)")
    parser.add_argument("--report-figures", type=Path, metavar="DIR",
                        help="Passed to parcel_pipeline.py: save every pipeline step per frame in DIR (needs matplotlib)")
    parser.add_argument("--report-every", type=int, default=1, metavar="N",
                        help="With --report-figures: the 1st frame and then every Nth frame (default: 1, all)")
    add_detector_arguments(parser)
    args = parser.parse_args(argv)
    args.detectors = detector_options(parser, args)
    if args.report_every < 1:
        parser.error("--report-every must be at least 1")
    if args.report_figures is not None:
        import importlib.util

        if importlib.util.find_spec("matplotlib") is None:
            parser.error("--report-figures needs matplotlib: pip install -r requirements-yolo.txt")
    if args.features and (args.detectors.uses_yolo or args.report_figures is not None):
        parser.error("detector and --report-figures options need --input, --dataset or --all (they change analysis)")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.image_every < 1:
        parser.error("--image-every must be at least 1")
    if args.input and args.empty_conveyor is None:
        parser.error("--input requires --empty-conveyor (an empty-belt capture from the same camera placement)")
    if args.workers != 1 and (args.features or args.list_datasets):
        parser.error("--workers requires --input, --dataset or --all")
    if args.preset and (not args.features or args.max_age is not None):
        parser.error("--preset requires --features and a full catalog without --max-age")
    if args.catalog is None:
        args.catalog = args.output_dir / "parcel_catalog.json"
    return args


def _label_up_features(path):
    """Recognise the original camera setup even if features.jsonl was copied elsewhere."""
    with path.open(encoding="utf-8") as stream:
        first = next((json.loads(line) for line in stream if line.strip()), None)
    if first is None:
        return False
    # Saved capture paths may use Windows separators on a different replay host.
    folder = PureWindowsPath(first["file"]).parent.name
    return folder.casefold() == LABEL_UP_FOLDER.casefold() or (
        not folder and path.parent.name.casefold() == LABEL_UP_NAME.casefold())


def main(argv=None):
    args = parse_arguments(argv)
    label_up_preset = args.manifest == DEFAULT_MANIFEST and (args.preset or "").casefold() in (
        LABEL_UP_NAME.casefold(), LABEL_UP_FOLDER.casefold())
    preset = find_dataset(load_datasets(args.manifest), args.preset) if args.preset and not label_up_preset else None
    config = preset.compare if preset else CompareConfig()
    if args.threshold is not None:
        config.match_threshold = args.threshold
    if args.dataset or args.all or args.list_datasets:
        try:
            datasets = load_datasets(args.manifest)
            if args.list_datasets:
                list_datasets(datasets)
                return 0
            selected = list(datasets.values()) if args.all else [find_dataset(datasets, n) for n in args.dataset]
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2
        unique = list({dataset.name: dataset for dataset in selected}.values())
        if args.threshold is not None:
            for dataset in unique:
                dataset.compare.match_threshold = args.threshold
        return run_datasets(unique, max_age_s=args.max_age, timings=args.timings, workers=args.workers,
                            image_every=args.image_every, comparisons=not args.no_comparisons,
                            extra=_forwarded_arguments(args))
    from parcel_pipeline import StageTimings

    temporal = preset.temporal if preset else None
    if label_up_preset or (args.features and not args.preset and args.manifest == DEFAULT_MANIFEST
                           and args.max_age is None and all(_label_up_features(path) for path in args.features)):
        temporal = LABEL_UP_TRACKING
        print("Label Up test 2: tracking by frame number and image centre")
    measured = StageTimings(args.timings)
    if args.catalog.exists() and not args.reset:
        if preset or temporal:
            raise ValueError("Replay tracked features or a preset into a fresh output directory or use --reset")
        catalog = ParcelCatalog.load(args.catalog, config)
        print(f"Extending {args.catalog} ({len(catalog.parcels)} package(s))")
    else:
        catalog = ParcelCatalog(config, temporal=temporal)
    if args.max_age is not None:
        catalog.max_age_s = args.max_age

    def add(file, parcels):
        with measured.measure("catalog_matching"):
            matches = catalog.add_frame(file, parcels)
        for index, (package, confidence, reason) in enumerate(matches):
            print(f"  P{index} -> {package}: {reason}" + ("" if confidence is None else f" [{confidence:.2f}]"))

    if args.features:
        feature_files = args.features
    else:
        from parcel_pipeline import main as pipeline_main

        results = args.output_dir / "features.jsonl"
        results.unlink(missing_ok=True)  # the pipeline appends; this run re-analyses every input
        pipeline_args = _pipeline_arguments(args.input, args.output_dir, args.empty_conveyor, args.timings,
                                            args.workers, args.image_every, _forwarded_arguments(args))
        if temporal is not None and temporal.frame_interval_s is None:
            pipeline_args.append("--track-positions")
        code = pipeline_main(pipeline_args)
        if code:
            return code
        feature_files = [results]
    print("\nMatching against the catalog:")
    frames = [(file, parcels) for path in feature_files for file, parcels in frames_from_features(path)]
    if temporal is not None:
        with measured.measure("catalog_matching"):
            catalog.replay_temporal({"file": file, "parcels": parcels} for file, parcels in frames)
    else:
        for file, parcels in frames:
            print(Path(file).name)
            add(file, parcels)
    with measured.measure("save_catalog"):
        catalog.save(args.catalog)
    overview = catalog.write_outputs(args.output_dir, timings=measured, comparisons=not args.no_comparisons)
    if args.timings:
        info = {"catalog": measured.summary()}
        if args.input:
            info["pipeline"] = json.loads(
                (args.output_dir / "pipeline_timings.json").read_text(encoding="utf-8"))
        (args.output_dir / "timings.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(catalog.describe())
    print(f"Catalog: {args.catalog.resolve()}")
    print("Overview: " + ", ".join(str(path.resolve()) for path in overview))
    return 0


if __name__ == "__main__":
    sys.exit(main())
