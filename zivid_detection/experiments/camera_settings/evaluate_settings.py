"""Evaluate the camera-settings captures: timing, exposure, sharpness, motion blur and barcode reads per case.

Reads the saved PNG+ZDF pairs from ``captures/<case>/<standstill|moving>/`` and writes, to ``--output``:

* ``per_frame.csv``: SDK timings, barcode reads and YOLO counts for every frame.
* ``per_roi.csv``:   image metrics for every YOLO label/barcode box that is used.
* ``summary.csv``:   one row per case and condition, with bootstrap 95 % intervals and the baseline/repeat drift.
* the ``results.csv`` worksheet next to ``captures`` is filled in (measurement columns only).

YOLO is only used to find where the labels, barcodes and parcels are; the quality numbers come from the pixels
inside those boxes and from the Zivid barcode API on the ZDF. Standstill frames are pixel-aligned across cases,
so the boxes found on the first baseline frame are reused for all standstill frames and every label is compared
with itself in the baseline (paired). Moving frames are detected one by one and only boxes inside the central band
``MOVING_BAND_Y`` are compared. Parcels are re-laid between moving cases, so moving sharpness is divided by the
baseline median of the same image quadrant before cases are compared. Motion is measured as the offset between the
red and blue channels along the belt.

``--rating-sheets`` also writes blind contact sheets for a human side-grade, ``--figures DIR`` writes report figures.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DETECTION_DIR = PROJECT_ROOT / "zivid_detection"
DEFAULT_ROOT = PROJECT_ROOT / "data" / "zivid" / "experiments" / "camera_settings"
CONDITIONS = ("standstill", "moving")
BASELINE, REPEAT = "00-baseline", "07-baseline-repeat"

SATURATED = 250        # 8-bit level treated as clipped highlight (any RGB channel)
DARK = 5               # luminance treated as crushed shadow
OVEREXPOSED_PCT = 1.0  # a label with more saturated pixels than this has lost highlight detail
MIN_RELEVANT_PCT = 5.0  # smaller paired sharpness changes count as a tie, even when they are measurable
FALSE_CANDIDATE_FACTOR = 2.0  # more undecodable barcode candidates than this times baseline counts as worse
MOVING_BAND_Y = (450, 1600)  # moving boxes must lie completely inside this image band (y, px)
BOX_PAD_PX = 4
BOOTSTRAP_SAMPLES = 2000
LUMA = np.array([0.299, 0.587, 0.114], np.float32)  # RGB -> luminance


# ----------------------------------------------------------------------------- metrics on one crop

def luminance(rgb):
    return rgb.astype(np.float32) @ LUMA


def exposure_metrics(rgb):
    """Clipping and brightness of an RGB crop (uint8, HxWx3)."""
    lum = luminance(rgb)
    channel_max = rgb.max(axis=2)
    p5, p95 = np.percentile(lum, [5, 95])
    return {
        "saturated_pct": 100.0 * float(np.mean(channel_max >= SATURATED)),
        "clipped_pct": 100.0 * float(np.mean(channel_max == 255)),
        "dark_pct": 100.0 * float(np.mean(lum <= DARK)),
        "median_luminance": float(np.median(lum)),
        "p99_5_luminance": float(np.percentile(lum, 99.5)),
        "contrast": float(p95 - p5),
    }


def _gradients(gray):
    gray = gray.astype(np.float32)
    p5, p95 = np.percentile(gray, [5, 95])
    gray = ((gray - p5) / max(float(p95 - p5), 1.0)).astype(np.float32)  # brightness/contrast independent
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return gx[1:-1, 1:-1], gy[1:-1, 1:-1]


def sharpness(gray):
    """Tenengrad (mean squared Sobel gradient) of the contrast-normalised crop; higher is sharper."""
    gx, gy = _gradients(gray)
    return float(np.mean(gx * gx + gy * gy))


def _edge_map(channel):
    channel = cv2.GaussianBlur(channel.astype(np.float32), (0, 0), 1.0)
    gx = cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def channel_shift(rgb):
    """Sub-pixel (dx, dy) offset of the blue channel relative to the red channel, from their edge maps.

    The colour channels of a moving parcel do not line up: the offset along the belt (dy) is a direct pixel
    measure of how far the parcel moved during the colour acquisition. A static scene gives about 0 px.
    """
    red, blue = _edge_map(rgb[..., 0]), _edge_map(rgb[..., 2])
    window = cv2.createHanningWindow(red.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(red, blue, window)
    return float(dx), float(dy)


def yellow_fraction(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return float(np.mean((hsv[..., 0] >= 18) & (hsv[..., 0] <= 35) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 90)))


def temporal_snr(gray_stack):
    """Signal-to-noise of pixel-aligned repeated crops (N x H x W), measured on bright, unclipped paper."""
    stack = np.asarray(gray_stack, np.float32)
    mean, variance = stack.mean(axis=0), stack.var(axis=0, ddof=1)
    paper = (mean >= np.percentile(mean, 75)) & (stack.max(axis=0) < SATURATED)
    if paper.sum() < 20:
        return float("nan")
    # pooled variance: the median of 3-frame standard deviations would underestimate the noise
    return float(np.median(mean[paper]) / max(float(np.sqrt(np.mean(variance[paper]))), 1e-6))


def bootstrap_mean_ci(values, seed=0):
    values = np.asarray(values, np.float64)
    if values.size < 2:
        return float(np.mean(values)), float(np.mean(values))
    means = np.random.default_rng(seed).choice(values, size=(BOOTSTRAP_SAMPLES, values.size)).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_median_ci(values, seed=0):
    values = np.asarray([v for v in values if np.isfinite(v)], np.float64)
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    if values.size == 1:
        return float(values[0]), float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    medians = np.median(rng.choice(values, size=(BOOTSTRAP_SAMPLES, values.size)), axis=1)
    low, high = np.percentile(medians, [2.5, 97.5])
    return float(np.median(values)), float(low), float(high)


# ----------------------------------------------------------------------------- inputs

def find_frames(captures):
    """{(case, condition): [png paths]} for every complete PNG+ZDF pair."""
    frames = {}
    for case_dir in sorted(p for p in captures.iterdir() if p.is_dir()):
        for condition in CONDITIONS:
            folder = case_dir / condition
            pngs = sorted(p for p in folder.glob("*.png") if p.with_suffix(".zdf").exists())
            if pngs:
                frames[(case_dir.name, condition)] = pngs
    if not frames:
        raise SystemExit(f"No PNG+ZDF pairs found under {captures}")
    return frames


def crop_box(image, corners, pad=BOX_PAD_PX):
    corners = np.asarray(corners, np.float32)
    h, w = image.shape[:2]
    x0, y0 = np.floor(corners.min(axis=0)).astype(int) - pad
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int) + pad
    return image[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]


def quadrant(center, shape):
    h, w = shape[:2]
    return ("T" if center[1] < h / 2 else "B") + ("L" if center[0] < w / 2 else "R")


def in_band(corners):
    ys = np.asarray(corners)[:, 1]
    return ys.min() >= MOVING_BAND_Y[0] and ys.max() <= MOVING_BAND_Y[1]


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"Could not read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------- passes

def zdf_pass(frames):
    """SDK timings and Zivid barcode reads for every frame: {png path: row}."""
    import zivid

    sys.path.insert(0, str(DETECTION_DIR))
    from barcode_scanner import BarcodeScanner

    rows = {}
    total = sum(len(v) for v in frames.values())
    with zivid.Application(), BarcodeScanner() as scanner:
        for (case, condition), pngs in frames.items():
            for index, png in enumerate(pngs, 1):
                with zivid.Frame(png.with_suffix(".zdf")) as frame:
                    metrics = frame.info.metrics
                    observations = scanner.scan(frame)
                    stamp = frame.info.time_stamp
                decoded = sorted(o.text for o in observations if o.decoded)
                rows[png] = {
                    "case": case, "condition": condition, "frame": index, "file": png.name,
                    "time_stamp": stamp.isoformat(),
                    "acquisition_ms": metrics.acquisition_time.total_seconds() * 1000,
                    "capture_ms": metrics.capture_time.total_seconds() * 1000,
                    "throttling_ms": metrics.throttling_time.total_seconds() * 1000,
                    "barcodes_decoded": len(decoded),
                    "barcode_candidates_undecoded": sum(not o.decoded for o in observations),
                    "decoded_texts": ";".join(decoded),
                }
                if len(rows) % 20 == 0 or len(rows) == total:
                    print(f"  ZDF {len(rows)}/{total}", flush=True)
    return rows


def image_pass(frames, frame_rows, detector):
    """Label/barcode/parcel ROI metrics. Adds YOLO counts to ``frame_rows`` and returns the ROI rows.

    Parcel boxes are only used for clipping; in moving frames a parcel only needs its centre inside the band.
    """
    roi_rows = []
    standstill_boxes = None
    total = sum(len(v) for v in frames.values())
    done = 0
    for condition in CONDITIONS:
        for (case, cond), pngs in frames.items():
            if cond != condition:
                continue
            standstill_grays = defaultdict(list)
            for index, png in enumerate(pngs, 1):
                rgb = read_rgb(png)
                yolo = detector.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                if condition == "standstill":
                    if standstill_boxes is None:
                        baseline_png = frames[(BASELINE, "standstill")][0]
                        standstill_boxes = detector.detect(cv2.cvtColor(read_rgb(baseline_png), cv2.COLOR_RGB2BGR))
                    detections = standstill_boxes
                else:
                    detections = [d for d in yolo if in_band(d.corners_px)
                                  or (d.cls == "parcel" and MOVING_BAND_Y[0] <= d.center_px[1] <= MOVING_BAND_Y[1])]
                row = frame_rows[png]
                for cls in ("parcel", "label", "barcode"):
                    found = [d for d in yolo if d.cls == cls]
                    row[f"yolo_{cls}s"] = len(found)
                    row[f"yolo_{cls}_conf"] = float(np.mean([d.confidence for d in found])) if found else float("nan")
                for number, det in enumerate(sorted(detections, key=lambda d: (d.cls, *d.center_px))):
                    crop = crop_box(rgb, det.corners_px)
                    center = det.center_px
                    roi = {
                        "case": case, "condition": condition, "frame": index, "roi_kind": det.cls,
                        "roi_id": f"{det.cls}-{quadrant(center, rgb.shape)}-{number}" if condition == "standstill" else "",
                        "position": quadrant(center, rgb.shape),
                        "center_x": round(float(center[0]), 1), "center_y": round(float(center[1]), 1),
                        "width_px": crop.shape[1], "height_px": crop.shape[0], **exposure_metrics(crop),
                    }
                    if det.cls != "parcel":
                        gray = luminance(crop)
                        roi["sharpness"] = sharpness(gray)
                        roi["rb_shift_x_px"], roi["rb_shift_y_px"] = channel_shift(crop)
                        roi["yellow_fraction"] = yellow_fraction(crop)
                        roi["temporal_snr"] = float("nan")
                        if condition == "standstill":
                            standstill_grays[roi["roi_id"]].append(gray)
                    roi_rows.append(roi)
                done += 1
                if done % 20 == 0 or done == total:
                    print(f"  images {done}/{total}", flush=True)
            for roi_id, grays in standstill_grays.items():
                snr = temporal_snr(grays) if len(grays) >= 2 else float("nan")
                for roi in roi_rows:
                    if roi["case"] == case and roi["condition"] == "standstill" and roi["roi_id"] == roi_id:
                        roi["temporal_snr"] = snr
    return roi_rows


# ----------------------------------------------------------------------------- summary

def paired_ratios(roi_rows, case, reference=BASELINE, metric="sharpness"):
    """Standstill only: metric of every label view divided by the same label, same frame number, in ``reference``."""
    def views(name):
        return {(r["roi_id"], r["frame"]): r[metric] for r in roi_rows
                if r["case"] == name and r["condition"] == "standstill" and r["roi_kind"] == "label"}
    ref, own = views(reference), views(case)
    return [own[k] / ref[k] for k in own if k in ref and ref[k]]


def position_ratios(roi_rows, case, reference=BASELINE, metric="sharpness"):
    """Moving only: metric of every label view divided by the reference median in the same image quadrant.

    Parcels are re-laid between moving cases, so each case sees a different mix of labels per quadrant;
    pooling would mix that up with the setting being tested.
    """
    def views(name):
        return [r for r in roi_rows if r["case"] == name and r["condition"] == "moving" and r["roi_kind"] == "label"]
    by_position = defaultdict(list)
    for r in views(reference):
        by_position[r["position"]].append(r[metric])
    medians = {position: float(np.median(values)) for position, values in by_position.items()}
    return [r[metric] / medians[r["position"]] for r in views(case) if medians.get(r["position"])]


def summarise(frames, frame_rows, roi_rows):
    summary = []
    for (case, condition), pngs in frames.items():
        rows = [frame_rows[p] for p in pngs]
        mine = [r for r in roi_rows if r["case"] == case and r["condition"] == condition]
        labels = [r for r in mine if r["roi_kind"] == "label"]
        parcels = [r for r in mine if r["roi_kind"] == "parcel"]
        acquisition = [r["acquisition_ms"] for r in rows]
        out = {"case": case, "condition": condition, "frames": len(rows),
               "first_time_stamp": min(r["time_stamp"] for r in rows),
               "usable_frames": len({r["frame"] for r in labels}), "label_rois": len(labels)}
        for name, values in (("acquisition_ms", acquisition), ("capture_ms", [r["capture_ms"] for r in rows]),
                             ("label_sharpness", [r["sharpness"] for r in labels]),
                             ("label_rb_shift_y_px", [abs(r["rb_shift_y_px"]) for r in labels]),
                             ("label_saturated_pct", [r["saturated_pct"] for r in labels]),
                             ("label_median_luminance", [r["median_luminance"] for r in labels]),
                             ("label_contrast", [r["contrast"] for r in labels]),
                             ("paired_sharpness_ratio", paired_ratios(roi_rows, case) if condition == "standstill" else []),
                             ("position_sharpness_ratio", position_ratios(roi_rows, case) if condition == "moving" else [])):
            out[name], out[f"{name}_ci_low"], out[f"{name}_ci_high"] = bootstrap_median_ci(values)
        out["acquisition_p95_ms"] = float(np.percentile(acquisition, 95))
        out["acquisition_max_ms"] = max(acquisition)
        out["throttling_max_ms"] = max(r["throttling_ms"] for r in rows)
        out["label_saturated_max_pct"] = max((r["saturated_pct"] for r in labels), default=float("nan"))
        out["labels_overexposed"] = sum(r["saturated_pct"] > OVEREXPOSED_PCT for r in labels)
        out["label_p99_5_luminance"] = float(np.median([r["p99_5_luminance"] for r in labels])) if labels else float("nan")
        out["label_dark_pct"] = float(np.median([r["dark_pct"] for r in labels])) if labels else float("nan")
        out["parcel_saturated_pct"] = float(np.median([r["saturated_pct"] for r in parcels])) if parcels else float("nan")
        out["parcel_saturated_max_pct"] = max((r["saturated_pct"] for r in parcels), default=float("nan"))
        snr = [r["temporal_snr"] for r in labels if np.isfinite(r["temporal_snr"])]
        out["label_temporal_snr"] = float(np.median(snr)) if snr else float("nan")
        decoded = [r["barcodes_decoded"] for r in rows]
        out["barcodes_decoded_per_frame"] = float(np.mean(decoded))
        out["barcodes_decoded_ci_low"], out["barcodes_decoded_ci_high"] = bootstrap_mean_ci(decoded)
        out["barcode_false_candidates_per_frame"] = float(np.mean([r["barcode_candidates_undecoded"] for r in rows]))
        out["unique_codes_decoded"] = len({t for r in rows for t in str(r["decoded_texts"]).split(";") if t})
        out["yolo_label_conf"] = float(np.nanmean([r["yolo_label_conf"] for r in rows]))
        summary.append(out)

    order = {}
    for condition in CONDITIONS:
        ranked = sorted((s for s in summary if s["condition"] == condition), key=lambda s: s["first_time_stamp"])
        for rank, s in enumerate(ranked, 1):
            order[(s["case"], condition)] = rank
    by_key = {(s["case"], s["condition"]): s for s in summary}
    for s in summary:
        s["run_order"] = order[(s["case"], s["condition"])]
        base, repeat = by_key.get((BASELINE, s["condition"])), by_key.get((REPEAT, s["condition"]))
        for metric in ("acquisition_ms", "label_sharpness", "label_rb_shift_y_px"):
            if base:
                s[f"{metric}_vs_baseline_pct"] = 100.0 * (s[metric] / base[metric] - 1) if base[metric] else float("nan")
            if base and repeat:
                s[f"{metric}_drift_pct"] = 100.0 * abs(repeat[metric] / base[metric] - 1) if base[metric] else float("nan")
        s["verdict"] = verdict(s, base, repeat)
    return summary


def verdict(s, base, repeat):
    """Pass/fail against the baseline of the same condition; baseline vs repeat sets the noise floor.

    A variant is only called worse when its 95 % interval clears the baseline (plus drift), so a small
    difference inside the measurement spread does not count.
    """
    if s["case"] in (BASELINE, REPEAT) or base is None:
        return "reference"
    reasons = []
    if s["labels_overexposed"]:
        reasons.append(f"{s['labels_overexposed']}/{s['label_rois']} label views over-exposed "
                       f"(>{OVEREXPOSED_PCT:g} % saturated)")
    ratio, kind = (("paired_sharpness_ratio", "paired") if s["condition"] == "standstill"
                   else ("position_sharpness_ratio", "same quadrant"))
    floor = max(abs(1 - repeat[ratio]) if repeat else 0.0, MIN_RELEVANT_PCT / 100)
    if s[f"{ratio}_ci_high"] < 1 - floor:
        reasons.append(f"label sharpness {100 * (s[ratio] - 1):+.1f} % ({kind})")
    if s["condition"] == "moving":
        if s["label_rb_shift_y_px_ci_low"] > base["label_rb_shift_y_px_ci_high"]:
            reasons.append(f"colour-channel shift {s['label_rb_shift_y_px']:.2f} px vs {base['label_rb_shift_y_px']:.2f} px")
    if s["barcodes_decoded_ci_high"] < base["barcodes_decoded_per_frame"]:
        reasons.append(f"fewer barcode reads ({s['barcodes_decoded_per_frame']:.2f} vs "
                       f"{base['barcodes_decoded_per_frame']:.2f} per frame)")
    if s["barcode_false_candidates_per_frame"] > FALSE_CANDIDATE_FACTOR * base["barcode_false_candidates_per_frame"]:
        reasons.append(f"{s['barcode_false_candidates_per_frame']:.1f} false barcode candidates per frame vs "
                       f"{base['barcode_false_candidates_per_frame']:.1f}")
    change = s["acquisition_ms_vs_baseline_pct"]
    floor = max(s.get("acquisition_ms_drift_pct", 0.0), 1.0)
    speed = "faster" if change < -floor else "slower" if change > floor else "same time"
    return f"worse ({speed}): " + "; ".join(reasons) if reasons else f"not worse, {speed}"


# ----------------------------------------------------------------------------- outputs

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\r\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})


def fill_worksheet(path, summary):
    if not path.exists():
        print(f"Worksheet {path} not found; skipped")
        return
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    by_key = {(s["case"], s["condition"]): s for s in summary}
    for row in rows:
        s = by_key.get((row["case"], row["condition"]))
        if s is None:
            continue
        row.update({
            "run_order": s["run_order"], "usable_frames": s["usable_frames"],
            "target_roi": f"{s['label_rois']} YOLO label boxes" + (" (central band)" if s["condition"] == "moving" else ""),
            "brightness_clipping": f"labels median {s['label_saturated_pct']:.2f} % / max {s['label_saturated_max_pct']:.2f} % "
                                   f"saturated, parcels max {s['parcel_saturated_max_pct']:.2f} %; "
                                   f"label median luminance {s['label_median_luminance']:.0f}",
            "visible_noise": f"SNR {s['label_temporal_snr']:.1f}" if np.isfinite(s["label_temporal_snr"]) else "N/A (moving)",
            "edge_label_sharpness": f"{s['label_sharpness']:.4g} [{s['label_sharpness_ci_low']:.4g}, {s['label_sharpness_ci_high']:.4g}]",
            "barcode_readability": f"{s['barcodes_decoded_per_frame']:.2f} decoded/frame, {s['unique_codes_decoded']} unique",
            "blur_px": f"{s['label_rb_shift_y_px']:.2f}",
            "acquisition_median_ms": f"{s['acquisition_ms']:.1f}", "acquisition_max_ms": f"{s['acquisition_max_ms']:.1f}",
            "capture_median_ms": f"{s['capture_ms']:.1f}", "throttling_max_ms": f"{s['throttling_max_ms']:.1f}",
            "notes": "blur_px = median red-blue channel shift along the belt on labels; evaluate_settings.py",
            "verdict": s["verdict"],
        })
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(rows)


def label_tile(rgb, roi, size=260):
    crop = crop_box(rgb, [[roi["center_x"] - roi["width_px"] / 2, roi["center_y"] - roi["height_px"] / 2],
                          [roi["center_x"] + roi["width_px"] / 2, roi["center_y"] + roi["height_px"] / 2]], pad=0)
    scale = size / max(crop.shape[:2])
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def pad_tile(tile, size, text):
    canvas = np.full((size + 30, size, 3), 255, np.uint8)
    canvas[:tile.shape[0], :tile.shape[1]] = tile
    cv2.putText(canvas, text, (6, size + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return canvas


def representative_moving_roi(roi_rows, case):
    """The same physical label in every moving case: the square yellow form label, its view nearest the centre."""
    labels = [r for r in roi_rows if r["case"] == case and r["condition"] == "moving" and r["roi_kind"] == "label"
              and r["yellow_fraction"] >= 0.3 and r["width_px"] / r["height_px"] <= 1.35]
    return min(labels, key=lambda r: abs(r["center_y"] - 1024) + abs(r["center_x"] - 1224), default=None)


def write_rating_sheets(frames, roi_rows, output, seed=1, size=260):
    """Blind contact sheets: the same label in every case, in a shuffled order with letter codes."""
    folder = output / "rating"
    folder.mkdir(parents=True, exist_ok=True)
    cases = sorted({case for case, _ in frames})
    rng = random.Random(seed)
    sheets, key = [], []
    standstill_ids = sorted({r["roi_id"] for r in roi_rows if r["condition"] == "standstill" and r["roi_kind"] == "label"})
    targets = [("standstill", roi_id) for roi_id in standstill_ids] + [("moving", "centre label")]
    for number, (condition, target) in enumerate(targets, 1):
        order = cases[:]
        rng.shuffle(order)
        tiles = []
        for code_index, case in enumerate(order):
            code = chr(ord("A") + code_index)
            if condition == "standstill":
                roi = next(r for r in roi_rows if r["case"] == case and r["condition"] == condition
                           and r["roi_id"] == target and r["frame"] == 1)
            else:
                roi = representative_moving_roi(roi_rows, case)
            if roi is None:
                continue
            rgb = read_rgb(frames[(case, condition)][roi["frame"] - 1])
            tiles.append(pad_tile(label_tile(rgb, roi, size), size, code))
            key.append({"sheet": number, "code": code, "case": case, "condition": condition,
                        "target": target, "frame": roi["frame"]})
            sheets.append({"sheet": number, "condition": condition, "target": target, "code": code,
                           "exposure_1to5": "", "sharpness_1to5": "", "readability_1to5": "", "notes": ""})
        columns = 4
        while len(tiles) % columns:
            tiles.append(np.full_like(tiles[0], 255))
        grid = np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])
        cv2.imwrite(str(folder / f"sheet_{number:02d}.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    write_csv(folder / "rating_sheet.csv", sheets)
    write_csv(folder / "rating_key_DO_NOT_OPEN_BEFORE_RATING.csv", key)
    print(f"Rating sheets: {folder}")


def write_figures(frames, summary, roi_rows, folder):
    """Report figures; their text is Danish because the report is."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    cases = sorted({case for case, _ in frames})
    names = [c.split("-", 1)[1] for c in cases]
    by_key = {(s["case"], s["condition"]): s for s in summary}
    danish = {"standstill": "Stillestående", "moving": "Bevægelse (200 mm/s)"}

    fig, ax = plt.subplots(figsize=(8, 3.6))
    width = 0.38
    for offset, condition in ((-width / 2, "standstill"), (width / 2, "moving")):
        values = [by_key[(c, condition)]["acquisition_ms"] for c in cases]
        errors = [[v - by_key[(c, condition)]["acquisition_ms_ci_low"] for c, v in zip(cases, values)],
                  [by_key[(c, condition)]["acquisition_ms_ci_high"] - v for c, v in zip(cases, values)]]
        ax.bar(np.arange(len(cases)) + offset, values, width, yerr=errors, capsize=3, label=danish[condition])
    ax.set_xticks(np.arange(len(cases)), names, rotation=25, ha="right")
    ax.set_ylabel("Median acquisition time [ms]")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "acquisition_time.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    panels = (("standstill", "paired_sharpness_ratio", "Labelskarphed relativt til baseline"),
              ("moving", "label_rb_shift_y_px", "Rød-blå forskydning langs båndet [px]"))
    # baseline, repeat and the gain cases sit on top of each other; spread their labels out
    offsets = {"standstill": {"baseline": (-48, 6), "baseline-repeat": (6, 6), "gain-down": (6, -12),
                              "gain-up": (-44, -12)},
               "moving": {"baseline": (-48, 8), "baseline-repeat": (6, 8), "gain-down": (6, -12),
                          "gain-up": (-44, -6), "exposure-down": (6, -12)}}
    for ax, (condition, metric, label) in zip(axes, panels):
        for case, name in zip(cases, names):
            s = by_key[(case, condition)]
            colour = ("tab:blue" if s["verdict"] == "reference" else
                      "tab:red" if s["verdict"].startswith("worse") else "tab:green")
            ax.errorbar(s["acquisition_ms"], s[metric],
                        yerr=[[s[metric] - s[f"{metric}_ci_low"]], [s[f"{metric}_ci_high"] - s[metric]]],
                        fmt="o", color=colour, capsize=3)
            ax.annotate(name, (s["acquisition_ms"], s[metric]), textcoords="offset points",
                        xytext=offsets[condition].get(name, (4, 4)), fontsize=7)
        ax.set_title(danish[condition])
        ax.set_xlabel("Median acquisition time [ms]")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "quality_vs_time.pdf")
    plt.close(fig)

    size = 300
    rows = []
    for condition in CONDITIONS:
        tiles = []
        for case, name in zip(cases, names):
            if condition == "standstill":
                labels = [r for r in roi_rows if r["case"] == case and r["condition"] == condition
                          and r["roi_kind"] == "label" and r["frame"] == 1]
                roi = max(labels, key=lambda r: r["width_px"] * r["height_px"], default=None)
            else:
                roi = representative_moving_roi(roi_rows, case)
            if roi is None:
                continue
            rgb = read_rgb(frames[(case, condition)][roi["frame"] - 1])
            tiles.append(pad_tile(label_tile(rgb, roi, size), size, name))
        rows.append(np.hstack(tiles))
    width = max(r.shape[1] for r in rows)
    montage = np.vstack([np.pad(r, ((0, 10), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows])
    cv2.imwrite(str(folder / "label_montage.png"), cv2.cvtColor(montage, cv2.COLOR_RGB2BGR))
    print(f"Figures: {folder}")


def read_csv(path, text_fields=("case", "condition", "file", "time_stamp", "decoded_texts")):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if key in text_fields:
                continue
            try:
                row[key] = int(value) if value.lstrip("-").isdigit() else float(value)
            except ValueError:
                pass
    return rows


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="Experiment folder with captures/ and results.csv (default: %(default)s)")
    parser.add_argument("--output", type=Path, help="Output folder (default: ROOT/evaluation)")
    parser.add_argument("--reuse-zdf-results", action="store_true",
                        help="Reuse timings/barcode reads from an earlier per_frame.csv instead of loading every ZDF")
    parser.add_argument("--rating-sheets", action="store_true", help="Also write blind contact sheets for rating")
    parser.add_argument("--figures", type=Path, help="Also write report figures into this folder")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_arguments(argv)
    output = args.output or args.root / "evaluation"
    frames = find_frames(args.root / "captures")
    print(f"{sum(len(v) for v in frames.values())} frames in {len(frames)} case/condition folders")

    cached = output / "per_frame.csv"
    if args.reuse_zdf_results and cached.exists():
        by_name = {(r["case"], r["condition"], r["file"]): r for r in read_csv(cached)}
        frame_rows = {p: {k: v for k, v in by_name[(case, cond, p.name)].items() if not k.startswith("yolo_")}
                      for (case, cond), pngs in frames.items() for p in pngs}
    else:
        frame_rows = zdf_pass(frames)
        write_csv(cached, list(frame_rows.values()))

    sys.path.insert(0, str(DETECTION_DIR))
    from yolo_detector import YoloDetector

    roi_rows = image_pass(frames, frame_rows, YoloDetector())
    summary = summarise(frames, frame_rows, roi_rows)
    write_csv(output / "per_frame.csv", list(frame_rows.values()))
    write_csv(output / "per_roi.csv", roi_rows)
    write_csv(output / "summary.csv", summary)
    fill_worksheet(args.root / "results.csv", summary)
    if args.rating_sheets:
        write_rating_sheets(frames, roi_rows, output)
    if args.figures:
        write_figures(frames, summary, roi_rows, args.figures)

    for s in summary:
        print(f"{s['case']:<20} {s['condition']:<10} acq {s['acquisition_ms']:6.1f} ms  "
              f"sharp {s['label_sharpness']:.3g}  shift {s['label_rb_shift_y_px']:.2f} px  "
              f"sat {s['label_saturated_pct']:.2f}/{s['label_saturated_max_pct']:.2f} %  "
              f"codes {s['barcodes_decoded_per_frame']:.2f}  -> {s['verdict']}")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
