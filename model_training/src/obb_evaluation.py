"""Simple exact-polygon IoU and per-image HTML for oriented box predictions."""
import csv
import html
import json
from pathlib import Path

import cv2
import numpy as np
import yaml


PREDICTION_FLOOR = 0.001
CONFIDENCE_CANDIDATES = (0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
                         0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
IOU_CANDIDATES = (0.50, 0.75, 0.95)


def polygon_iou(a, b):
    """Intersection over union of convex four-corner polygons in image pixels."""
    a = np.asarray(a, dtype=np.float32).reshape(4, 2)
    b = np.asarray(b, dtype=np.float32).reshape(4, 2)
    area_a, area_b = cv2.contourArea(a), cv2.contourArea(b)
    intersection, _ = cv2.intersectConvexConvex(a, b)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def match(predictions, references, threshold=.5, require_same=True):
    """Pair predictions with annotated boxes, visiting highest confidence first.

    Each annotation can be used once. Return (prediction index, reference index,
    IoU) tuples. Class matching is disabled only for confusion-matrix analysis.
    """
    matches = []
    used_reference_indices = set()
    prediction_order = sorted(
        range(len(predictions)),
        key=lambda index: -predictions[index]["confidence"],
    )
    for prediction_index in prediction_order:
        prediction = predictions[prediction_index]
        candidates = []
        for reference_index, reference in enumerate(references):
            if reference_index in used_reference_indices:
                continue
            if require_same and prediction["class"] != reference["class"]:
                continue
            overlap = polygon_iou(prediction["points"], reference["points"])
            candidates.append((overlap, reference_index))

        if not candidates:
            continue
        # Keep the existing tie-break: equal IoU selects the larger reference index.
        overlap, reference_index = max(candidates)
        if overlap >= threshold:
            used_reference_indices.add(reference_index)
            matches.append((prediction_index, reference_index, overlap))
    return matches

def read_pixels(image):
    pixels = cv2.imdecode(np.frombuffer(Path(image).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        raise ValueError(f"Cannot read evaluation image: {image}")
    return pixels


def evaluation_samples(model, dataset, split, names, confidence, imgsz, device):
    for image in sorted((dataset / "images" / split).iterdir()):
        pixels = read_pixels(image)
        height, width = pixels.shape[:2]
        references = []
        label_file = dataset / "labels" / split / (image.stem + ".txt")
        for line in label_file.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            # Convert YOLO's normalized x/y coordinates back to image pixels.
            corners = []
            for coordinate_index, value in enumerate(fields[1:]):
                scale = width if coordinate_index % 2 == 0 else height
                corners.append(float(value) * scale)
            references.append({"class": names[int(fields[0])], "points": corners})
        result = model.predict(source=str(image), conf=confidence, imgsz=imgsz, device=device, verbose=False)[0]
        predictions = []
        if result.obb is not None:
            for corners, cls, score in zip(result.obb.xyxyxyxy.cpu().tolist(), result.obb.cls.cpu().tolist(),
                                           result.obb.conf.cpu().tolist()):
                predictions.append({"class": result.names[int(cls)], "points": [v for point in corners for v in point],
                                    "confidence": float(score)})
        yield image, pixels, references, predictions


def scores(tp, fp, fn):
    """Compute detection scores from counts, returning zero for empty denominators.

    tp: correctly matched detections (true positives).
    fp: unmatched predictions (false positives).
    fn: annotations without a match (false negatives).
    """
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def confidence_scores(samples, candidates, iou):
    """Compute pooled scores at every confidence for one IoU threshold."""
    scored_boxes = []
    reference_count = 0
    for _, references, predictions in samples:
        reference_count += len(references)
        correct = {pi for pi, _, _ in match(predictions, references, iou)}
        # Matching visits high-confidence boxes first. Removing low scores keeps those matches.
        scored_boxes.extend((box["confidence"], pi in correct) for pi, box in enumerate(predictions))

    rows = []
    for threshold in candidates:
        kept = [correct for confidence, correct in scored_boxes if confidence > threshold]
        # True counts as 1, so summing the flags counts the correct detections.
        true_positives = sum(kept)
        false_positives = len(kept) - true_positives
        false_negatives = reference_count - true_positives
        metrics = scores(true_positives, false_positives, false_negatives)
        rows.append({"confidence": threshold, **metrics})
    return rows


def threshold_grid(samples, preferred):
    """Score every IoU and confidence pair, with an optimum for each fixed IoU."""
    candidates = sorted({*CONFIDENCE_CANDIDATES, preferred})
    grid, best_by_iou = [], []
    for iou in IOU_CANDIDATES:
        rows = [{"iou": iou, **row} for row in confidence_scores(samples, candidates, iou)]
        grid.extend(rows)
        best_by_iou.append(max(rows, key=lambda row: (row["f1"], -abs(row["confidence"] - preferred))))
    return grid, best_by_iou


def iou_sensitivity(details):
    """Change the matching rule while keeping the selected model boxes fixed."""
    prediction_count = sum(len(image["predictions"]) for image in details)
    reference_count = sum(len(image["references"]) for image in details)
    rows = []
    for threshold in IOU_CANDIDATES:
        tp = sum(len(match(image["predictions"], image["references"], threshold)) for image in details)
        rows.append({"iou": threshold, **scores(tp, prediction_count - tp, reference_count - tp)})
    return rows


def threshold_table(rows, key, label):
    body = "".join(f'<tr><th>{row[key]:g}</th><td>{row["tp"]}</td><td>{row["fp"]}</td><td>{row["fn"]}</td>'
                   f'<td>{row["precision"]:.3f}</td><td>{row["recall"]:.3f}</td><td>{row["f1"]:.3f}</td></tr>'
                   for row in rows)
    return (f'<table><tr><th>{label}</th><th>Correct</th><th>False</th><th>Missed</th><th>Precision</th>'
            f'<th>Recall</th><th>F1</th></tr>{body}</table>')


def threshold_figure(output, rows, key, selected, axis_label, heading, description):
    """Export the plotted scores and embed the figure and raw counts in the report."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    figure = Figure(figsize=(8, 4.4), layout="constrained")
    axis = figure.subplots()
    thresholds = [row[key] for row in rows]
    for name, label, color in (("precision", "Precision", "#366aa4"), ("recall", "Recall", "#b76b19"),
                               ("f1", "F1", "#17644d")):
        axis.plot(thresholds, [row[name] for row in rows], marker=".", label=label, color=color)
    axis.axvline(selected, color="#53636b", linestyle="--", label=f"Valgt {selected:g}".replace(".", ","))
    axis.set(title=heading, xlabel=axis_label, ylabel="Score", ylim=(0, 1.04), xlim=(0, 1))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(alpha=.2)
    axis.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=4, frameon=False)
    filename = f"{key}_curve"
    figure.savefig(output / f"{filename}.png", dpi=150)
    figure.savefig(output / f"{filename}.pdf")
    return (f'<figure style="flex:1 1 460px;min-width:0;margin:0"><figcaption>{description} '
            f'<a href="{filename}.pdf">PDF</a></figcaption>'
            f'<img src="{filename}.png" alt="{heading}">'
            f'<details><summary>Scores by threshold</summary>{threshold_table(rows, key, axis_label)}</details></figure>')


def write_score_csv(path, rows):
    fields = ["iou", "confidence", "tp", "fp", "fn", "precision", "recall", "f1"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_threshold_csvs(output, grid):
    """Save the full grid and the two slices used in the MATLAB analysis."""
    # Like the Live Script, break equal-F1 ties by highest IoU, then lowest confidence.
    peak = max(grid, key=lambda row: (row["f1"], row["iou"], -row["confidence"]))
    confidence_slice = [row for row in grid if row["iou"] == peak["iou"]]
    iou_slice = [row for row in grid if row["confidence"] == peak["confidence"]]
    for filename, rows in (("threshold_grid.csv", grid),
                           ("matlab_confidence_curve.csv", confidence_slice),
                           ("matlab_iou_curve.csv", iou_slice)):
        write_score_csv(output / filename, rows)


def grid_figure(output, report):
    """Show the full F1 grid, with a separate optimum for each row."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    grid = report["threshold_grid"]
    best = report["best_confidence_by_iou"]
    pairs = {(row["iou"], row["confidence"]): row for row in grid}
    ious = sorted({row["iou"] for row in grid})
    confidences = sorted({row["confidence"] for row in grid})
    figure = Figure(figsize=(10.8, 6.2), layout="constrained")
    axis = figure.subplots()
    values = [[pairs[iou, confidence]["f1"] for confidence in confidences] for iou in ious]
    heatmap = axis.imshow(values, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1)
    axis.set(xticks=range(len(confidences)), xticklabels=[f"{c:g}".replace(".", ",") for c in confidences],
             yticks=range(len(ious)), yticklabels=[f"{iou:.2f}".replace(".", ",") for iou in ious],
             xlabel="Afprøvede confidence-grænser", ylabel="Roteret IoU-grænse",
             title="F1 ved forskellige IoU- og confidence-grænser · valideringssættet")
    axis.tick_params(axis="x", labelrotation=45)
    axis.scatter([confidences.index(row["confidence"]) for row in best], [ious.index(row["iou"]) for row in best],
                 color="white", edgecolor="#253649", linewidth=.7, s=23, label="Højeste F1 ved hver IoU")
    axis.scatter(confidences.index(report["confidence"]), ious.index(report["iou"]),
                 facecolors="none", edgecolors="#ff8d6b", linewidth=1.7, s=135, marker="s", label="Valgt par til test")
    axis.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=2, frameon=False)
    figure.colorbar(heatmap, ax=axis, label="Samlet F1", format=PercentFormatter(1))
    figure.savefig(output / "threshold_grid.png", dpi=160)
    figure.savefig(output / "threshold_grid.pdf")
    export_threshold_csvs(output, grid)

    best_rows = "".join(f'<tr><th>{row["iou"]:.2f}</th><td>{row["confidence"]:g}</td>'
                        f'<td>{row["precision"]:.2%}</td><td>{row["recall"]:.2%}</td><td>{row["f1"]:.2%}</td></tr>'
                        for row in best)
    grid_head = "".join(f'<th scope="col">{c:g}</th>' for c in confidences)
    grid_rows = []
    for iou in ious:
        cells = []
        for confidence in confidences:
            row = pairs[iou, confidence]
            tooltip = (f'Precision {row["precision"]:.2%} · Recall {row["recall"]:.2%} · '
                       f'TP {row["tp"]} · FP {row["fp"]} · FN {row["fn"]}')
            cells.append(f'<td title="{tooltip}">{row["f1"]:.2%}</td>')
        grid_rows.append(f'<tr><th scope="row">{iou:.2f}</th>{"".join(cells)}</tr>')
    return (f'<section id="threshold-grid"><h2>IoU × confidence</h2><p>{len(grid)} validation combinations. '
            'Each row uses the same IoU criterion for all confidence values. White dots mark the highest F1 for each row. '
            f'The outlined square marks confidence {report["confidence"]:g} at the configured IoU {report["iou"]:g}.</p>'
            '<p><a href="threshold_grid.pdf">Heatmap PDF</a> · '
            '<a href="threshold_grid.csv">Full grid CSV</a> · '
            '<a href="matlab_confidence_curve.csv">MATLAB confidence CSV at grid peak</a> · '
            '<a href="matlab_iou_curve.csv">MATLAB IoU CSV at grid peak</a></p>'
            '<img src="threshold_grid.png" alt="Validation F1 heatmap over confidence and rotated IoU">'
            '<h3>Best confidence per fixed IoU</h3><table><thead><tr><th>IoU</th><th>Confidence</th>'
            f'<th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>{best_rows}</tbody></table>'
            '<details><summary>Show all F1 scores</summary><div style="overflow-x:auto"><table><thead>'
            f'<tr><th>IoU / confidence</th>{grid_head}</tr></thead><tbody>{"".join(grid_rows)}</tbody></table></div></details></section>')


def validation_thresholds(output, report):
    """Build both validation curves from the predictions and scores stored in the report."""
    confidence, iou = report["confidence"], report["iou"]
    figures = []
    if report.get("confidence_sweep"):
        figures.append(threshold_figure(output, report["confidence_sweep"], "confidence", confidence,
                                        "Confidence-grænse", f"Confidence på valideringssættet · IoU {iou:g}".replace(".", ","),
                                        f"Selected confidence {confidence:g} by pooled validation F1 at fixed polygon IoU {iou:g}."))
    if report.get("threshold_grid"):
        rows = [{key: value for key, value in row.items() if key != "confidence"}
                for row in report["threshold_grid"] if row["confidence"] == confidence]
    else:
        rows = report["iou_sensitivity"]
    figures.append(threshold_figure(output, rows, "iou", iou, "Roteret IoU-grænse",
                                    f"IoU på valideringssættet · confidence {confidence:g}".replace(".", ","),
                                    f"Fixed confidence {confidence:g}. Higher IoU requires closer overlap with the manual box. "
                                    f"The dashed line marks the primary evaluation criterion of {iou:g}."))
    grid = grid_figure(output, report) if report.get("threshold_grid") else ""
    return ('<section id="threshold-analysis"><h2>Validation thresholds</h2>'
            '<div style="display:flex;flex-wrap:wrap;gap:16px">' + ''.join(figures) + '</div></section>' + grid)


def make_report(model, dataset, split, output, confidence=.25, iou=.5, imgsz=1280, device="cpu", provenance=None, *,
                select_confidence=False):
    """Score split images with exact rotated-polygon IoU, optionally choosing confidence on validation."""
    if iou not in IOU_CANDIDATES:
        raise ValueError("The primary IoU must be 0.50, 0.75 or 0.95.")
    if select_confidence and split != "val":
        raise ValueError("Select confidence on the validation split.")
    if select_confidence and not PREDICTION_FLOOR <= confidence <= 1:
        raise ValueError(f"The preferred confidence must be between {PREDICTION_FLOOR:g} and 1.")
    dataset, output = Path(dataset), Path(output)
    config = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8"))
    names = list(config["names"].values()) if isinstance(config["names"], dict) else config["names"]
    predictions_dir = output / "pictures"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    totals = {name: {"tp": 0, "fp": 0, "fn": 0} for name in names}
    split_file = dataset / "split.json"
    split_images = json.loads(split_file.read_text(encoding="utf-8"))["images"] if split_file.is_file() else {}
    batch_by_file = {entry["file"]: entry.get("batch") for entry in split_images.values()}
    batch_totals = {}
    matrix_names = [*names, "background"]
    confusion = {reference: dict.fromkeys(matrix_names, 0) for reference in matrix_names}
    matched_ious = []
    details = []
    grid, best_by_iou = [], []
    if select_confidence:
        # Keep the boxes in memory. Read pixels again for the gallery to avoid caching full images.
        cached = [(image, references, predictions) for image, _, references, predictions in
                  evaluation_samples(model, dataset, split, names, PREDICTION_FLOOR, imgsz, device)]
        grid, best_by_iou = threshold_grid(cached, confidence)
        confidence = next(row["confidence"] for row in best_by_iou if row["iou"] == iou)
        samples = ((image, read_pixels(image), references,
                    [box for box in predictions if box["confidence"] > confidence])
                   for image, references, predictions in cached)
    else:
        samples = evaluation_samples(model, dataset, split, names, confidence, imgsz, device)

    for index, (image, pixels, references, predictions) in enumerate(samples):
        height, width = pixels.shape[:2]
        matches = match(predictions, references, iou)
        matched_ious.extend(m[2] for m in matches)
        correct_p, correct_r = {m[0] for m in matches}, {m[1] for m in matches}
        # Allow wrong-class matches in the matrix so they show up off the diagonal.
        matrix_matches = match(predictions, references, iou, require_same=False)
        for pi, ri, _ in matrix_matches:
            confusion[references[ri]["class"]][predictions[pi]["class"]] += 1
        paired_p = {m[0] for m in matrix_matches}
        paired_r = {m[1] for m in matrix_matches}
        for pi, pred in enumerate(predictions):
            if pi not in paired_p:
                confusion["background"][pred["class"]] += 1
        for ri, ref in enumerate(references):
            if ri not in paired_r:
                confusion[ref["class"]]["background"] += 1
        reference_pixels = pixels.copy()
        for ref in references:
            cv2.polylines(reference_pixels, [np.asarray(ref["points"], dtype=np.int32).reshape(4, 2)], True, (255, 140, 0), 3)
        for pi, pred in enumerate(predictions):
            points = np.asarray(pred["points"], dtype=np.int32).reshape(4, 2)
            color = (0, 180, 0) if pi in correct_p else (0, 0, 255)
            cv2.polylines(pixels, [points], True, color, 3)
            cv2.putText(pixels, f'{pred["class"]} {pred["confidence"]:.2f}', tuple(points[0]), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
        scale = min(1, 1600 / max(height, width))
        if scale < 1:
            reference_pixels = cv2.resize(reference_pixels, None, fx=scale, fy=scale)
            pixels = cv2.resize(pixels, None, fx=scale, fy=scale)
        picture = f"{index:04d}.jpg"
        written, encoded = cv2.imencode(".jpg", np.hstack((reference_pixels, pixels)))
        if not written:
            raise ValueError(f"Cannot save review image: {image}")
        (predictions_dir / picture).write_bytes(encoded.tobytes())
        class_counts = {}
        batch = batch_by_file.get(image.name)
        if batch and batch not in batch_totals:
            batch_totals[batch] = {name: {"tp": 0, "fp": 0, "fn": 0} for name in names}
        for name in names:
            tp = sum(predictions[pi]['class'] == name for pi in correct_p)
            total_ref = sum(r['class'] == name for r in references)
            total_pred = sum(p['class'] == name for p in predictions)
            class_counts[name] = {'correct': tp, 'references': total_ref, 'false': total_pred - tp, 'missed': total_ref - tp}
            for metric, count in (("tp", tp), ("fp", total_pred - tp), ("fn", total_ref - tp)):
                totals[name][metric] += count
                if batch:
                    batch_totals[batch][name][metric] += count
        details.append({"image": image.name, "batch": batch, "picture": picture, "predictions": predictions, "references": references, "class_counts": class_counts,
                        "matches": matches, "false": len(predictions) - len(correct_p), "missed": len(references) - len(correct_r)})
    rows = []
    for group, counts in [("All images", totals), *sorted(batch_totals.items())]:
        for name, item in counts.items():
            tp, fp, fn = item["tp"], item["fp"], item["fn"]
            metrics = scores(tp, fp, fn)
            values = ''.join(f'<td>{metrics[key]:.3f}</td>' for key in ('precision', 'recall', 'f1'))
            rows.append(f'<tr><td>{html.escape(group)}</td><td>{html.escape(name)}</td><td>{tp}</td><td>{fp}</td><td>{fn}</td>{values}</tr>')
    cards_by_batch = {}
    for detail in details:
        counts = ' · '.join(f'{html.escape(name)}: {c["correct"]}/{c["references"]} correct; false {c["false"]}; missed {c["missed"]}'
                            for name, c in detail['class_counts'].items())
        heading = f'{detail["batch"]} · {detail["image"]}' if detail["batch"] else detail["image"]
        cards_by_batch.setdefault(detail["batch"] or "Images", []).append(
            f'<h3>{html.escape(heading)}</h3><p>{counts}</p>'
            '<div style="display:grid;grid-template-columns:1fr 1fr"><strong>Manual annotations</strong>'
            '<strong>Model predictions</strong></div>'
            f'<img loading="lazy" alt="Manual annotations on the left, model predictions on the right" src="pictures/{detail["picture"]}">')
    batch_links, sections = [], []
    for index, (batch, cards) in enumerate(sorted(cards_by_batch.items()), 1):
        name = html.escape(batch.replace("_", " "))
        batch_links.append(f'<a href="#batch-{index}">{name} ({len(cards)})</a>')
        sections.append(f'<section id="batch-{index}"><h2>{name}</h2>{"".join(cards)}</section>')
    matrix_header = "".join(f"<th>{html.escape(name)}</th>" for name in matrix_names)
    matrix_rows = []
    for name, counts in confusion.items():
        cells = "".join(f"<td>{counts[pred]}</td>" for pred in matrix_names)
        matrix_rows.append(f"<tr><th>{html.escape(name)}</th>{cells}</tr>")
    mean_iou = sum(matched_ious) / len(matched_ious) if matched_ious else None
    iou_label = f"{mean_iou:.3f}" if mean_iou is not None else "No matches"
    iou_rows = iou_sensitivity(details)
    report = {"split": split, "provenance": provenance, "confidence": confidence, "iou": iou,
              "metric": "exact_polygon_iou", "mean_matched_iou": mean_iou, "confusion": confusion,
              "classes": totals, "batches": batch_totals, "images": details, "iou_sensitivity": iou_rows}
    if grid:
        report["threshold_grid"] = grid
        report["best_confidence_by_iou"] = best_by_iou
        report["confidence_sweep"] = [{key: value for key, value in row.items() if key != "iou"}
                                      for row in grid if row["iou"] == iou]
    if split == "val":
        threshold_analysis = validation_thresholds(output, report)
    else:
        write_score_csv(output / "test_iou_scores.csv", ({"confidence": confidence, **row} for row in iou_rows))
        threshold_analysis = ('<section><h2>Test results by IoU</h2>'
                              f'<p>Same predictions at confidence {confidence:g} for every IoU. '
                              '<a href="test_iou_scores.csv">Download CSV</a></p>'
                              f'{threshold_table(iou_rows, "iou", "IoU")}</section>')
    page = f'''<!doctype html><html><head><meta charset="utf-8"><title>OBB analysis</title><style>body{{font:16px sans-serif;max-width:1200px;margin:auto;padding:24px}}img{{max-width:100%}}td,th{{padding:6px;border:1px solid #aaa}}table{{border-collapse:collapse}}</style></head><body>
    <h1>Rotated box analysis · {html.escape(split)}</h1><p>Confidence {confidence:g}. Primary exact polygon IoU {iou:g}. Mean IoU for matched detections {iou_label}.</p>
    <p>Blue boxes are manual references. Green predictions match a reference. Red predictions are false detections.</p>
    <nav>{'<a href="#threshold-grid">IoU × confidence</a> · ' if grid else ''}{" · ".join(batch_links)}</nav>
    <h2>Class and batch results at IoU {iou:g}</h2>
    <table><tr><th>Batch</th><th>Class</th><th>Correct</th><th>False</th><th>Missed</th><th>Precision</th><th>Recall</th><th>F1</th></tr>{''.join(rows)}</table>
    <h2>Confusion matrix</h2><p>Rows are reference classes. Columns are predicted classes. Background counts missed objects or false detections.</p>
    <table><tr><th>Reference / prediction</th>{matrix_header}</tr>{''.join(matrix_rows)}</table>
    {threshold_analysis}<h2>{len(details)} evaluation images</h2>{''.join(sections)}</body></html>'''
    (output / "index.html").write_text(page, encoding="utf-8")
    (output / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
