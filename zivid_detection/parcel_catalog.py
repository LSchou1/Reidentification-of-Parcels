r"""Parcel storage and re-identification (the teammate's Parcel/ParcelManager draft, made concrete).

Every parcel seen in a frame (one ``ParcelObservation.to_dict()`` from parcel_pipeline.py) is compared with
every parcel already in the catalog. If the best confidence reaches ``match_threshold`` it is the same
package: the catalog does not get a duplicate, it only notes the new sighting (file, time, parcel index).
Otherwise a new package is added. Two parcels in the same frame are never the same package.

The comparison has two stages: a tracking number found on both sightings matches them at once; otherwise the
physical features decide. It is rotation- and flip-invariant: the three dimensions are compared sorted (so a
parcel standing upright matches it lying down), label positions and angles are measured in the parcel's own
frame trying the 180 deg turn (and 90 deg for square-ish parcels), and labels only count when both sightings
show labels on the same face up.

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
Moving datasets (speed_mm_s > 0) get moving-belt color correction (see conveyor_color.py); label and barcode
sizes/poses in mm are not corrected for the motion.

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
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
from passage_tracking import PassageTracker, TemporalConfig

from yolo_detector import add_detector_arguments, detector_arguments, detector_options
LONG_BARCODE = 8  # decoded values at least this long are treated as unique tracking numbers
OVERVIEW_ROWS_PER_PAGE = 40  # packages per overview image (JPEG allows at most 65535 px per side)
OVERVIEW_MAX_CROPS = 12  # sightings shown per package (evenly spaced, first and last included)


@dataclass
class CompareConfig:
    """Weights and tolerances of the comparison (calibrated on the test captures; adjust with more data).

    The comparison has two separate stages:
      1. Identity marks (barcodes and labels, which disappear when a parcel is flipped):
         - a tracking number (decoded value of >= LONG_BARCODE characters) on both sightings decides at once
           (confidence ``barcode_match_confidence``). Without a shared tracking number stage 2 decides, also
           when both show different ones (``conflicting_barcode_factor`` = 1.0; lower it to penalise that);
         - matching labels and shared short codes give an identity score that can only *raise* the result
           (``label_boost``). Missing, hidden or differently detected labels never lower it.
      2. Physical features (always visible): colour, the three dimensions and the volume. Each gives a
         similarity in [0, 1]; a feature with tolerance ``t`` gives exp(-0.5 * (difference / t)^2), so 0.61 at
         one tolerance and 0.14 at two. They are combined with a weighted *geometric* mean: the same package
         must agree on every physical feature, so one clearly wrong feature pulls the score down.
    Result without a tracking number: physical + label_boost * identity * (1 - physical), then the colour veto.
    """

    match_threshold: float = 0.90  # same package at or above this
    ambiguity_margin: float = 0.05  # flag a match if the second-best package is this close
    # ---- stage 1: identity marks
    barcode_match_confidence: float = 1.0  # confidence of a shared tracking number
    # Confidence is multiplied by this if both show tracking numbers and none is shared. 1.0 = the physical
    # features decide alone (a parcel may carry several labels, and only one may be readable per capture).
    conflicting_barcode_factor: float = 1.0
    label_boost: float = 0.5  # share of the remaining gap to 1.0 closed by a perfect label match
    identity_weights: dict = field(default_factory=lambda: {
        "labels": 3.0,  # one-to-one label matching (size, colour, print, position, angle), same face up only
        "barcode_values": 1.0,  # shared short (non-unique) values such as sort codes ("BG1"), if both have some
    })
    # ---- stage 2: physical features
    weights: dict = field(default_factory=lambda: {
        "color": 1.0,  # colour of the parcel material (labels masked out), CIE-LAB
        "dimensions": 3.0,  # the three box dimensions, compared sorted so any side may face up
        "volume": 6.0,
    })
    color_tolerance: float = 10.0  # CIE76 delta-E; shiny bags change with their angle to the light
    # A clearly different colour vetoes the match, also after a label boost.
    # Repeats of one package measure delta-E 0-3; black vs dark-grey bag measures 13.7.
    color_veto_delta_e: float = 8.0  # delta-E above which the colours count as different
    color_veto_factor: float = 0.5  # confidence is multiplied by this when they do (1.0 = no veto)
    # Each sighting gives three unordered dimensions (top-view length and width, and height). Both triples are
    # sorted and compared largest-to-largest etc., so an upright parcel matches the same parcel lying down.
    dimension_tolerance_mm: float = 12.0  # per dimension, plus dimension_tolerance_fraction of that dimension
    dimension_tolerance_fraction: float = 0.08  # bags sag and bulge differently on each side
    volume_tolerance: float = 0.2  # on |log(volume ratio)|: 0.2 ~ 20 %
    square_ratio: float = 0.85  # width/length above this: the long axis may swap, so also try 90 deg turns
    # labels
    label_weights: dict = field(default_factory=lambda: {
        "size": 1.0, "area": 1.0, "color": 1.0, "print": 1.0, "position": 1.0, "angle": 0.5, "barcode": 2.0,
        "barcode_size": 1.0})
    label_size_tolerance_mm: float = 8.0  # plus 5 % of the label length
    label_area_tolerance: float = 0.15  # on |log(label area ratio)|
    barcode_size_tolerance_mm: float = 5.0  # on the length/height difference of the closest barcode
    label_color_tolerance: float = 12.0  # delta-E of the label paper
    label_position_tolerance: float = 0.0972  # 3 x 0.0324 standard deviation of normalized placement distances
    label_angle_tolerance_deg: float = 13.0
    print_same_bits: int = 8  # dHash distance (of 64 bits) still counted as an identical print
    print_different_bits: int = 26  # distance from which the prints are unrelated
    min_label_pair: float = 0.35  # weaker label pairs are left unmatched


# ------------------------------------------------------------------------------------- comparison
def _gauss(difference, tolerance):
    return float(np.exp(-0.5 * (difference / tolerance) ** 2))


def _delta_e(lab_a, lab_b):
    """CIE76 distance between two OpenCV 8-bit LAB colours (L*255/100, a+128, b+128)."""
    scale = np.array([100.0 / 255.0, 1.0, 1.0])
    return float(np.linalg.norm((np.asarray(lab_a) - np.asarray(lab_b)) * scale))


def _log_ratio(a, b):
    return abs(float(np.log(max(a, 1e-6) / max(b, 1e-6))))


def _hamming(a_hex, b_hex):
    return bin(int(a_hex, 16) ^ int(b_hex, 16)).count("1")


def _codes(observation):
    return [b for label in observation.get("labels", []) for b in label.get("barcodes", [])]


def _values(observation):
    return {b["text"] for b in _codes(observation) if b.get("text")}


def _barcode_sizes(label):
    """(short, long) side in mm of every measured barcode in a label, decoded or not."""
    return [sorted((c["length_mm"], c["height_mm"])) for c in label.get("barcodes", [])
            if c.get("length_mm") is not None and c.get("height_mm") is not None]


def _rotate_pose(pose, quarter_turns):
    if pose is None:
        return None
    center_uv = pose.get("center_uv")
    if center_uv is not None:
        x, y = center_uv
        for _ in range(quarter_turns % 4):
            x, y = 1.0 - y, x
        center_uv = [x, y]
    angle = pose.get("angle_deg")
    if angle is not None:
        angle = (angle + 90.0 * quarter_turns + 90.0) % 180.0 - 90.0
    return {"center_uv": center_uv, "angle_deg": angle}


def label_similarity(a: dict, b: dict, quarter_turns=0, config: CompareConfig | None = None):
    """Similarity in [0, 1] of two label dicts, with ``b``'s parcel turned by ``quarter_turns`` x 90 deg."""
    cfg = config or CompareConfig()
    parts = {}
    if a.get("length_mm") is not None and b.get("length_mm") is not None:
        difference = np.hypot(a["length_mm"] - b["length_mm"], a["width_mm"] - b["width_mm"])
        parts["size"] = _gauss(difference, cfg.label_size_tolerance_mm + 0.05 * max(a["length_mm"], b["length_mm"]))
    if a.get("area_mm2") and b.get("area_mm2"):
        parts["area"] = _gauss(_log_ratio(a["area_mm2"], b["area_mm2"]), cfg.label_area_tolerance)
    sizes_a, sizes_b = _barcode_sizes(a), _barcode_sizes(b)
    if sizes_a and sizes_b:
        few, many = sorted((sizes_a, sizes_b), key=len)
        parts["barcode_size"] = float(np.mean([max(_gauss(np.hypot(*np.subtract(s, t)), cfg.barcode_size_tolerance_mm)
                                                   for t in many) for s in few]))
    if a.get("paper_lab") is not None and b.get("paper_lab") is not None:
        parts["color"] = _gauss(_delta_e(a["paper_lab"], b["paper_lab"]), cfg.label_color_tolerance)
    if a.get("dhash") and b.get("dhash"):
        distance = min(_hamming(a["dhash"], b["dhash"]),
                       _hamming(a["dhash"], b["dhash_180"]) if b.get("dhash_180") else 64)
        parts["print"] = float(np.clip((cfg.print_different_bits - distance)
                                       / (cfg.print_different_bits - cfg.print_same_bits), 0.0, 1.0))
    pose_a, pose_b = a.get("on_parcel"), _rotate_pose(b.get("on_parcel"), quarter_turns)
    if pose_a is not None and pose_b is not None:
        center_a, center_b = pose_a.get("center_uv"), pose_b.get("center_uv")
        if center_a is not None and center_b is not None:
            difference = np.linalg.norm(np.asarray(center_a) - np.asarray(center_b)) / np.sqrt(2)
            parts["position"] = _gauss(difference, cfg.label_position_tolerance)
        if pose_a.get("angle_deg") is not None and pose_b.get("angle_deg") is not None:
            difference = abs((pose_a["angle_deg"] - pose_b["angle_deg"] + 90.0) % 180.0 - 90.0)
            parts["angle"] = _gauss(difference, cfg.label_angle_tolerance_deg)
    texts_a, texts_b = set(a.get("texts") or []), set(b.get("texts") or [])
    if texts_a and texts_b:
        parts["barcode"] = 1.0 if texts_a & texts_b else 0.0
    parts = {name: score for name, score in parts.items() if cfg.label_weights[name] > 0}
    if not parts:
        return 0.0, parts
    weights = [cfg.label_weights[name] for name in parts]
    return float(np.average(list(parts.values()), weights=weights)), parts


def _match_labels(a, b, quarter_turns, cfg):
    from scipy.optimize import linear_sum_assignment

    labels_a, labels_b = a.get("labels", []), b.get("labels", [])
    if not labels_a or not labels_b:
        return 0.0, []
    scores = np.array([[label_similarity(la, lb, quarter_turns, cfg)[0] for lb in labels_b] for la in labels_a])
    rows, cols = linear_sum_assignment(-scores)
    pairs = [(int(i), int(j), float(scores[i, j])) for i, j in zip(rows, cols) if scores[i, j] >= cfg.min_label_pair]
    # Divided by the smaller label count: extra labels found on only one sighting (glare, another face
    # partly visible) do not lower the score. Labels only boost the confidence, never lower it.
    return sum(score for _, _, score in pairs) / min(len(labels_a), len(labels_b)), pairs


def dimensions(observation):
    """The three dimensions of a sighting, largest first (which one is the height depends on how it lies)."""
    values = [observation.get(key) for key in ("length_mm", "width_mm", "max_height_mm")]
    return None if any(not v for v in values) else sorted(values, reverse=True)


def _dimension_tolerance(value, cfg):
    return cfg.dimension_tolerance_mm + cfg.dimension_tolerance_fraction * value


def _same_face_up(a, b, cfg):
    height_a, height_b = a.get("max_height_mm"), b.get("max_height_mm")
    return bool(height_a and height_b and abs(height_a - height_b) <= _dimension_tolerance(max(height_a, height_b), cfg))


def compare_identity(a: dict, b: dict, config: CompareConfig | None = None):
    """Stage 1: barcodes and labels. Returns a dict with

    ``decisive`` (confidence of a shared tracking number, else None), ``rule`` (tracking-number rule or None),
    ``score`` (label/short-code identity score in [0, 1], or None if there is nothing to compare),
    ``features``, ``same_face_up``, ``label_pairs`` and ``turn_deg``.
    """
    cfg = config or CompareConfig()
    values_a, values_b = _values(a), _values(b)
    long_a = {v for v in values_a if len(v) >= LONG_BARCODE}
    long_b = {v for v in values_b if len(v) >= LONG_BARCODE}
    result = {"decisive": None, "rule": None, "score": None, "features": {}, "same_face_up": False,
              "label_pairs": [], "turn_deg": 0}
    if long_a & long_b:
        result.update(decisive=cfg.barcode_match_confidence, rule=f"same tracking number {sorted(long_a & long_b)[0]}")
        return result
    if long_a and long_b and cfg.conflicting_barcode_factor < 1.0:
        result["rule"] = "different tracking numbers"

    # Labels describe one face. As they can only raise the confidence, they are compared whenever both
    # sightings show some: labels on different faces simply do not pair up and give no boost.
    result["same_face_up"] = _same_face_up(a, b, cfg)
    if not (a.get("labels") and b.get("labels")):
        return result
    features = result["features"]
    short_a, short_b = values_a - long_a, values_b - long_b
    if short_a and short_b:
        features["barcode_values"] = len(short_a & short_b) / len(short_a | short_b)
    best = (-1.0, [], 0)
    square = all(p.get("length_mm") and p["width_mm"] / p["length_mm"] > cfg.square_ratio for p in (a, b))
    for quarter_turns in ((0, 1, 2, 3) if square else (0, 2)):
        score, pairs = _match_labels(a, b, quarter_turns, cfg)
        if score > best[0]:
            best = (score, pairs, quarter_turns)
    features["labels"] = best[0]
    active = {name: score for name, score in features.items() if cfg.identity_weights[name] > 0}
    if active:
        result.update(score=float(np.average(list(active.values()),
                                             weights=[cfg.identity_weights[name] for name in active])),
                      label_pairs=[(i, j, round(s, 3)) for i, j, s in best[1]], turn_deg=90 * best[2])
    return result


def compare_physical(a: dict, b: dict, config: CompareConfig | None = None):
    """Stage 2: colour, the three dimensions and volume.

    Returns (score, features, colour delta-E or None).
    """
    cfg = config or CompareConfig()
    features = {}
    color_delta_e = None
    if a.get("color_lab") is not None and b.get("color_lab") is not None:
        color_delta_e = _delta_e(a["color_lab"], b["color_lab"])
        features["color"] = _gauss(color_delta_e, cfg.color_tolerance)
    dims_a, dims_b = dimensions(a), dimensions(b)
    if dims_a and dims_b:
        errors = [(x - y) / _dimension_tolerance(max(x, y), cfg) for x, y in zip(dims_a, dims_b)]
        features["dimensions"] = _gauss(float(np.sqrt(np.mean(np.square(errors)))), 1.0)
    if a.get("volume_cm3") and b.get("volume_cm3"):
        features["volume"] = _gauss(_log_ratio(a["volume_cm3"], b["volume_cm3"]), cfg.volume_tolerance)
    features = {name: score for name, score in features.items() if cfg.weights[name] > 0}
    if not features:
        return 0.0, features, color_delta_e
    weights = np.array([cfg.weights[name] for name in features])
    logs = np.log(np.maximum(list(features.values()), 1e-6))
    return float(np.exp(np.sum(weights * logs) / weights.sum())), features, color_delta_e


def compare_observations(a: dict, b: dict, config: CompareConfig | None = None):
    """Confidence in [0, 1] that two parcel sightings are the same package, plus the breakdown.

    Stage 1 (compare_identity): a shared tracking number decides at once. Otherwise stage 2
    (compare_physical) gives the confidence, raised by matching labels and lowered by the colour veto (and
    by different tracking numbers if ``conflicting_barcode_factor`` < 1). ``details`` holds ``stage`` ("barcode"/"features"), ``physical``,
    ``identity`` (the two stage scores), ``features`` (similarity per feature), ``rule`` (the barcode or
    colour rule that applied, if any), ``same_face_up``, ``label_pairs`` [(label in a, label in b,
    similarity)] and ``turn_deg`` (the turn of b that fits the labels best).
    """
    cfg = config or CompareConfig()
    identity = compare_identity(a, b, cfg)
    physical, features, color_delta_e = compare_physical(a, b, cfg)  # also for a barcode match (comparisons.csv)
    details = {"stage": "features", "physical": round(physical, 3),
               "identity": None if identity["score"] is None else round(identity["score"], 3),
               "features": {k: round(v, 3) for k, v in {**features, **identity["features"]}.items()},
               "rule": identity["rule"], "same_face_up": identity["same_face_up"],
               "label_pairs": identity["label_pairs"], "turn_deg": identity["turn_deg"]}
    physical_parts = _physical_contributions(features, physical, cfg, color_delta_e)
    if identity["decisive"] is not None:
        details["breakdown"] = {
            "stage": "1 - barcode", "confidence": round(identity["decisive"], 3),
            "steps": [{"step": identity["rule"], "change": round(identity["decisive"], 3)}],
            "physical_features_not_used": {"score": round(physical, 3), "features": physical_parts}}
        return identity["decisive"], {**details, "stage": "barcode"}
    steps = [{"step": "start", "change": 1.0}]
    steps += [{"step": f"{name} similarity {part['similarity']:.2f}", "change": -part["points_lost"]}
              for name, part in physical_parts.items()]
    confidence = physical
    if identity["score"] is not None:
        boost = cfg.label_boost * identity["score"] * (1.0 - physical)
        confidence += boost
        steps.append({"step": f"label boost (identity score {identity['score']:.2f}, "
                              f"{len(identity['label_pairs'])} label pair(s))", "change": round(boost, 3)})
    rules = [identity["rule"]]
    if color_delta_e is not None and color_delta_e > cfg.color_veto_delta_e:
        before = confidence
        confidence *= cfg.color_veto_factor
        rules.append(f"different colour (delta-E {color_delta_e:.1f})")
        steps.append({"step": f"colour veto x{cfg.color_veto_factor} (delta-E {color_delta_e:.1f} > "
                              f"{cfg.color_veto_delta_e})", "change": round(confidence - before, 3)})
    if identity["rule"]:  # different tracking numbers
        before = confidence
        confidence *= cfg.conflicting_barcode_factor
        steps.append({"step": f"different tracking numbers x{cfg.conflicting_barcode_factor}",
                      "change": round(confidence - before, 3)})
    details["rule"] = "; ".join(filter(None, rules)) or None
    details["breakdown"] = {
        "stage": "2 - physical features", "confidence": round(confidence, 3),
        "physical_score": round(physical, 3), "features": physical_parts,
        "identity": None if identity["score"] is None else {
            "score": round(identity["score"], 3), "features": {k: round(v, 3) for k, v in identity["features"].items()},
            "label_pairs": identity["label_pairs"], "turn_deg": identity["turn_deg"]},
        "steps": steps}
    return confidence, details


def _physical_contributions(features, physical, cfg, color_delta_e):
    """How much each physical feature contributes to the physical score.

    The score is a weighted geometric mean, i.e. a product of one factor per feature:
    ``factor = similarity ** (weight / total weight)``. ``points_lost`` splits the gap (1 - score) over the
    features in proportion to log(factor), so 1 - sum(points_lost) equals the physical score.
    """
    if not features:
        return {}
    total = sum(cfg.weights[name] for name in features)
    logs = {name: cfg.weights[name] / total * np.log(max(value, 1e-6)) for name, value in features.items()}
    log_sum = sum(logs.values())
    parts = {}
    for name, value in features.items():
        part = {"similarity": round(value, 3), "weight": cfg.weights[name],
                "weight_share": round(cfg.weights[name] / total, 3), "factor": round(float(np.exp(logs[name])), 3),
                "points_lost": round((1.0 - physical) * logs[name] / log_sum, 3) if log_sum < 0 else 0.0}
        if name == "color" and color_delta_e is not None:
            part["delta_e"] = round(color_delta_e, 1)
        parts[name] = part
    return parts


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
        return {"id": self.id, "seen": len(self.sightings), "summary": self.summary(), "sightings": sightings}


class ParcelCatalog:
    """Stores each package once; every new sighting is matched against all stored sightings."""

    def __init__(self, config: CompareConfig | None = None, max_age_s: float | None = None,
                 temporal: TemporalConfig | None = None):
        self.config = config or CompareConfig()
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

    def add_frame(self, file, observations: list[dict], diagnostics=None):
        """Add all parcels of one frame. Returns [(package id, confidence or None, reason)] per parcel."""
        from scipy.optimize import linear_sum_assignment

        file = str(file)
        if _same_file_key(file) in self.files:  # re-running on the same captures must not create duplicates
            results = [(p.id, None, "already in catalog") for p in self.parcels for s in p.sightings
                       if _same_file_key(s.file) == _same_file_key(file)]
            if diagnostics is not None and diagnostics.wants("matching"):
                diagnostics.record("matching", "catalog_replay", status="not applicable",
                                   explanation="This frame is already present in the in-memory replay history.",
                                   frame=file)
            return results
        if self.passage_tracker is not None:
            passages = self.passage_tracker.assign(observations)
            observations = [{**observation, "passage": passage}
                            for observation, passage in zip(observations, passages)]
        self.last_temporal_exclusions = []
        continuing_owners = {self.passage_packages[observation["passage"]["id"]]: i
                             for i, observation in enumerate(observations)
                             if self.temporal is not None
                             and observation["passage"]["id"] in self.passage_packages}
        scores = np.zeros((len(observations), len(self.parcels)))
        details = {}
        for i, observation in enumerate(observations):
            for j, stored in enumerate(self.parcels):
                scores[i, j], details[i, j] = self.compare(observation, stored)
                if self.temporal is not None:
                    passage = observation["passage"]
                    continuing = self.passage_packages.get(passage["id"])
                    starts = [s.observation.get("passage", {}).get("started") for s in stored.sightings]
                    starts = [datetime.fromisoformat(stamp) for stamp in starts if stamp]
                    if not starts:
                        raise ValueError("Temporal matching cannot extend a catalog without passage history")
                    elapsed = (datetime.fromisoformat(passage["started"]) - max(starts)).total_seconds()
                    rule = None
                    holder = continuing_owners.get(stored.id)
                    if holder is not None and holder != i:
                        scores[i, j] = 0.0
                        rule = "different active passage"
                    elif continuing is not None:
                        scores[i, j] = 1.0 if continuing == stored.id else 0.0
                        rule = "continuous passage" if continuing == stored.id else "different active passage"
                    elif elapsed < self.temporal.min_lap_s:
                        scores[i, j] = 0.0
                        rule = "temporal exclusion: passage before minimum lap time"
                        self.last_temporal_exclusions.append({"parcel_index": i, "package": stored.id,
                                                              "elapsed_s": elapsed})
                    if rule is not None:
                        details[i, j]["rule"] = rule
                        details[i, j]["temporal"] = {"elapsed_s": elapsed, **passage}
                        details[i, j]["breakdown"] = {"package": stored.id, "rule": rule,
                                                     "confidence": float(scores[i, j]),
                                                     "appearance": details[i, j]["breakdown"]}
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
            if self.temporal is not None:
                self.passage_packages[observation["passage"]["id"]] = stored.id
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
        names = list(self.config.weights) + list(self.config.identity_weights)
        for x in range(len(items)):
            for y in range(x + 1, len(items)):
                (id_a, a), (id_b, b) = items[x], items[y]
                confidence, details = compare_observations(a.observation, b.observation, self.config)
                yield {
                    "sighting_a": f"{short_name(a.file)}/P{a.parcel_index}", "package_a": id_a,
                    "sighting_b": f"{short_name(b.file)}/P{b.parcel_index}", "package_b": id_b,
                    "same_package": id_a == id_b, "same_frame": a.file == b.file,
                    "confidence": round(confidence, 3), "stage": details["stage"], "physical": details["physical"],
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
        datasets[name] = Dataset(name, path(merged["input"]), None if speed is None else float(speed),
                                 path(merged.get("empty_conveyor")), path(merged.get("conveyor_transform")),
                                 root / name, root)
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
    if dataset.speed_mm_s and (dataset.conveyor_transform is None or not dataset.conveyor_transform.is_file()):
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
    out = dataset.output_dir
    clean_output_dir(out, dataset.results_root)
    started = datetime.now()
    print(f"\n=== {dataset.name}: {len(frames)} frame(s) from {dataset.input} -> {out}", flush=True)
    results = out / "features.jsonl"
    measured = StageTimings(timings)
    pipeline_args = _pipeline_arguments([dataset.input], out, dataset.empty_conveyor, timings, workers, image_every,
                                        extra)
    if dataset.speed_mm_s:
        pipeline_args += ["--speed", str(dataset.speed_mm_s), "--conveyor-transform", str(dataset.conveyor_transform)]
    code = pipeline_main(pipeline_args)
    if code:
        raise RuntimeError(f"parcel_pipeline exited with code {code}")

    catalog = ParcelCatalog(config, max_age_s)  # never extends an earlier run
    print("\nMatching against the catalog:")
    with measured.measure("catalog_matching"):
        for file, parcels in frames_from_features(results):
            print(Path(file).name)
            for index, (package, confidence, reason) in enumerate(catalog.add_frame(file, parcels)):
                print(f"  P{index} -> {package}: {reason}" + ("" if confidence is None else f" [{confidence:.2f}]"))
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
        "conveyor_transform": str(dataset.conveyor_transform) if dataset.speed_mm_s else None,
        "empty_conveyor": str(dataset.empty_conveyor),
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "packages": len(catalog.parcels),
        "barcodes": len({code for parcel in catalog.parcels for code in parcel.barcodes}),
    }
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
        if dataset.speed_mm_s and dataset.conveyor_transform is not None:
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
    parser.add_argument("--threshold", type=float, help="Match confidence threshold (default: 0.90)")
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
    if args.catalog is None:
        args.catalog = args.output_dir / "parcel_catalog.json"
    return args


def main(argv=None):
    args = parse_arguments(argv)
    config = CompareConfig()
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
        return run_datasets(unique, config, args.max_age, timings=args.timings, workers=args.workers,
                            image_every=args.image_every, comparisons=not args.no_comparisons,
                            extra=_forwarded_arguments(args))
    from parcel_pipeline import StageTimings

    measured = StageTimings(args.timings)
    if args.catalog.exists() and not args.reset:
        catalog = ParcelCatalog.load(args.catalog, config)
        print(f"Extending {args.catalog} ({len(catalog.parcels)} package(s))")
    else:
        catalog = ParcelCatalog(config)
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
        code = pipeline_main(pipeline_args)
        if code:
            return code
        feature_files = [results]
    print("\nMatching against the catalog:")
    for path in feature_files:
        for file, parcels in frames_from_features(path):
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
