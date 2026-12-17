"""Human-readable list of every extracted feature, how it is computed, and its values in one analysed frame."""

from __future__ import annotations

from parcel_catalog import CompareConfig
from parcel_features import ParcelConfig


def _steps(parcel: ParcelConfig, compare: CompareConfig, detectors=None):
    yolo = getattr(detectors, "yolo", None)
    conf = "YOLO confidence" if yolo is None else f"YOLO confidence >= {yolo.confidence}"
    return [
        ("Preparation (runs before any feature)", [], "features/Pre_Processing.py, report_preprocessing.py", [
            "Use the conveyor plane from the Studio transform, or fit the empty belt when no matrix is supplied.",
            "Build a float32 height map in millimetres with zero at the belt.",
            f"Mask the empty-belt guards and sides, dilating the mask by {parcel.background_margin_px} px.",
            "For a moving belt, project the shifted cloud points and sample colours bilinearly with the report's "
            "90 ms delay. YOLO uses the aligned image and SDK barcode boxes are mapped into it.",
        ], "Provides the depth and colour grids for the measurements below."),
        ("Parcel outline (segmentation)", ["bbox_px", "image_bbox_px", "center_px", "area_px"],
         "parcel_features.get_parcel_contours / get_region_contours", [
            f"Threshold the height map at {parcel.min_height_mm} mm and remove the guard mask.",
            f"3D mode: open ({parcel.open_px} px) and close ({parcel.close_px} px), then take every external contour.",
            f"YOLO mode: each parcel box ({conf}) is filled in the 2D image and mapped to the point-cloud grid. A box "
            "that overlaps no other box and is away from the field-of-view edge is grown by 30 image px (clipped at "
            "other boxes) to recover edges cut by a tight box. Inside the box: threshold, open, close, keep the "
            "largest contour; pixels already claimed by an earlier box are excluded.",
            f"Contours within {parcel.fov_margin_px} px of the {'/'.join(parcel.partial_sides)} view edge are "
            "partial parcels (entering/leaving): recorded, never catalogued.",
            "area_px: contour area in point-cloud pixels; bbox_px: bounding box in "
            "point-cloud pixels; image_bbox_px: the same box scaled to 2D image pixels.",
        ], "Defines the mask every other parcel feature is measured in. Not scored directly."),
        ("Bounding cube", ["length_mm", "width_mm", "max_height_mm"],
         "features/bounding_cube/parcel_bounding_cube.py", [
            "Fit the smallest rotated rectangle around the parcel outline in cloud pixels.",
            "Convert its sides to mm with camera intrinsics and mean surface height.",
            "Take the maximum finite height inside the outline. The three dimensions are compared in descending order.",
        ], f"Relative deviation per dimension, tolerance {compare.dimension_tolerance_fraction:.0%}."),
        ("Minimum-area filter (internal)", [], "parcel_features._top_view", [
            f"Project the valid points onto the conveyor plane on a {parcel.top_view_mm} mm grid.",
            f"Use the filled footprint to reject parcels below {parcel.min_area_mm2:.0f} mm².",
        ], "The footprint also provides the belt-plane centre used in passage tracking."),
        ("Volume", ["volume_cm3"], "features/volume/parcel_volume.py", [
            "Multiply outline area in pixels by the pixel area at median height and by that median height.",
        ], f"Relative deviation with tolerance {compare.volume_tolerance:.0%}."),
        ("Material colour", ["color_lab"], "features/avg_color_parcel/parcel_color.py", [
            "Mean Lab of the aligned cloud colours inside the parcel outline after removing labels and barcodes.",
        ], f"Lab distance with tolerance {compare.color_tolerance}."),
        ("Timestamp", ["timestamp"], "features/timestamp.py", [
            "Zivid frame.info.time_stamp, shared by every parcel in the frame.",
        ], "Reject a repeat sighting after the 8 s grace period and before the 100 s belt cycle."),
        ("Barcodes (decoding)", ["barcodes", "labels[].barcodes[]"], "barcode_scanner.py, label_features._barcodes",
         [
            "The Zivid barcode API scans the full 2D image (the only decoder).",
            "Each SDK box is refined to a rotated outline (1D: bar-direction fit; 2D: matrix fit); otherwise the "
            "axis-aligned SDK box is kept (geometry 'sdk_box').",
            "Hybrid/YOLO modes: a YOLO barcode box containing a decoded code tags it 'zivid+yolo'; a YOLO box without "
            "a decoded code becomes an undecoded barcode (geometry 'yolo') that replaces an undecoded SDK candidate.",
            "Each code joins the label containing its centre; decoded codes outside all labels get a "
            "barcode + quiet-zone label.",
        ], "A shared decoded value matches. If both sides have decoded values and none is shared, reject the pair."),
        ("Label region", ["labels[].boundary", "corners_px", "area_px"], "label_features.LabelDetector", [
            "YOLO label mode: each YOLO label box is a label ('yolo').",
            "Heuristic mode: from each decoded code, search outward for the first straight colour step on each side "
            "('paper_region'), grow over matching paper, and (if enabled) add text-only labels from print blocks.",
            "Each label goes to the parcel its mask overlaps most in point-cloud coordinates; otherwise it is "
            "'unassigned'.",
        ], "Labels and barcodes are paired separately, one to one."),
        ("Label colour and ink", ["labels[].paper_lab", "labels[].ink_ratio"],
         "features/avg_color, label_features.LabelDetector", [
            "Mean Lab inside the label with barcode polygons removed.",
            "Ink ratio is the share of label pixels in the detector's ink mask.",
        ], "Label appearance terms."),
        ("Sticker size", ["labels[].length_mm", "width_mm", "barcodes[].length_mm", "height_mm"],
         "features/sticker_size/sticker_size.py", [
            "Fit a rotated rectangle to the four sticker corners and convert the sides to mm at their mean height.",
        ], "Compare both dimensions in descending order."),
        ("Label pose on parcel", ["labels[].on_parcel", "barcodes[].on_parcel"],
         "features/label_placement, features/label_orientation", [
            "Express the sticker centre along the parcel box's long and short sides.",
            "Subtract the parcel's 2D long-axis angle from the sticker's angle. Use the original detector boxes.",
            "Try the full sticker layout at 0° and 180°.",
        ], f"Placement distance is Euclidean distance / √2 with tolerance {compare.label_position_tolerance}."),
    ]


_PARCEL_FIELDS = ("timestamp", "barcodes", "image_bbox_px", "length_mm", "width_mm",
                  "max_height_mm", "volume_cm3", "center_plane_mm", "color_lab")
_LABEL_FIELDS = ("boundary", "texts", "length_mm", "width_mm", "paper_lab", "ink_ratio",
                 "on_parcel")
_BARCODE_FIELDS = ("text", "format", "kind", "source", "geometry", "length_mm", "height_mm", "on_parcel", "guided_status")


def _cell(value):
    return "-" if value is None else str(value).replace("|", "/")


def _table(rows, fields):
    lines = ["| feature | " + " | ".join(name for name, _ in rows) + " |",
             "|---|" + "---|" * len(rows)]
    lines += [f"| {field} | " + " | ".join(_cell(record.get(field)) for _, record in rows) + " |" for field in fields]
    return lines


def feature_walkthrough(analysis, parcel_config=None, compare_config=None, detectors=None):
    """Markdown: the extraction steps of every feature, then this frame's measured values."""
    parcel_config = parcel_config or ParcelConfig()
    compare_config = compare_config or CompareConfig()
    lines = ["# Feature extraction walkthrough", "",
             "Part 1 lists every feature the pipeline extracts and how; part 2 shows the values measured in this frame.",
             "Stage images with the same names are in this report folder (see evidence.json).", "",
             "## Part 1: how each feature is extracted", ""]
    for number, (name, fields, source, steps, used) in enumerate(
            _steps(parcel_config, compare_config, detectors), 1):
        lines.append(f"### {number}. {name}")
        if fields:
            lines.append("Fields: " + ", ".join(f"`{field}`" for field in fields))
        lines.append(f"Source: `{source}`")
        lines += [f"{index}. {step}" for index, step in enumerate(steps, 1)]
        lines += [f"Used for: {used}", ""]

    parcels = [observation.to_dict() for observation in analysis.parcels]
    timestamp = None if analysis.timestamp is None else analysis.timestamp.isoformat()
    lines += ["## Part 2: values in this frame", "",
              f"Timestamp: {_cell(timestamp)}; whole parcels: {len(parcels)}; partial parcels: "
              f"{len(analysis.partial_parcels)}; unassigned labels: {len(analysis.unassigned_labels)}", ""]
    if analysis.color_correction is not None:
        lines += [f"Colour correction: {analysis.color_correction}", ""]
    if parcels:
        lines += ["### Parcels", ""] + _table([(f"P{i}", p) for i, p in enumerate(parcels)], _PARCEL_FIELDS) + [""]
    for index, parcel in enumerate(parcels):
        labels = parcel.get("labels", [])
        if not labels:
            continue
        lines += [f"### Labels on P{index}", ""]
        lines += _table([(f"P{index}.L{j}", label) for j, label in enumerate(labels)], _LABEL_FIELDS) + [""]
        codes = [(f"P{index}.L{j}.B{k}", code) for j, label in enumerate(labels)
                 for k, code in enumerate(label.get("barcodes", []))]
        if codes:
            lines += [f"### Barcodes on P{index}", ""] + _table(codes, _BARCODE_FIELDS) + [""]
    unassigned = [label.to_dict() for label in analysis.unassigned_labels]
    if unassigned:
        lines += ["### Unassigned labels", ""]
        lines += _table([(f"U{j}", label) for j, label in enumerate(unassigned)], _LABEL_FIELDS) + [""]
    partial = [partial.to_dict() for partial in analysis.partial_parcels]
    if partial:
        lines += ["### Partial parcels (not catalogued)", ""]
        lines += _table([(f"X{j}", p) for j, p in enumerate(partial)], ("bbox_px", "clipped", "visible_area_mm2"))
    return "\n".join(lines) + "\n"
