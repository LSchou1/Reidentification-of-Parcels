"""Human-readable list of every extracted feature, how it is computed, and its values in one analysed frame."""

from __future__ import annotations

from parcel_catalog import LONG_BARCODE, CompareConfig
from parcel_features import ParcelConfig


def _steps(parcel: ParcelConfig, compare: CompareConfig, detectors=None):
    yolo = getattr(detectors, "yolo", None)
    conf = "YOLO confidence" if yolo is None else f"YOLO confidence >= {yolo.confidence}"
    w, iw, lw = compare.weights, compare.identity_weights, compare.label_weights
    return [
        ("Preparation (runs before any feature)", [], "label_features.ConveyorPlane, "
         "parcel_features.background_mask, conveyor_color.py", [
            "Fit the conveyor plane to the empty-belt capture (RANSAC, 4 mm inliers).",
            "Height map: signed distance of every point-cloud point to that plane, in mm.",
            f"Guard mask: empty-belt regions higher than {parcel.min_height_mm} mm and everything outside the belt "
            f"sides, dilated by {parcel.background_margin_px} px; these pixels can never be parcel.",
            "Moving belt only (--speed): the 3D colours are resampled along the belt direction by speed x the "
            "measured 2D-to-3D capture delay (conveyor_color.corrected_cloud_bgr), so colour lines up with geometry.",
        ], "Every feature below."),
        ("Parcel outline (segmentation)", ["bbox_px", "image_bbox_px", "center_px", "area_px", "circumference_px"],
         "parcel_features.get_parcel_contours / get_region_contours", [
            f"Threshold the height map at {parcel.min_height_mm} mm and remove the guard mask.",
            f"3D mode: open ({parcel.open_px} px) and close ({parcel.close_px} px), then take every external contour.",
            f"YOLO mode: each parcel box ({conf}) is filled in the 2D image and mapped to the point-cloud grid. A box "
            "that overlaps no other box and is away from the field-of-view edge is grown by 30 image px (clipped at "
            "other boxes) to recover edges cut by a tight box. Inside the box: threshold, open, close, keep the "
            "largest contour; pixels already claimed by an earlier box are excluded.",
            f"Contours within {parcel.fov_margin_px} px of the {'/'.join(parcel.partial_sides)} view edge are "
            "partial parcels (entering/leaving): recorded, never catalogued.",
            "area_px / circumference_px: contour area and perimeter in point-cloud pixels; bbox_px: bounding box in "
            "point-cloud pixels; image_bbox_px: the same box scaled to 2D image pixels.",
        ], "Defines the mask every other parcel feature is measured in. Not scored directly."),
        ("Height", ["max_height_mm", "mean_height_mm"], "features/parcel_height.py", [
            f"Keep mask pixels with a finite height above {parcel.min_height_mm} mm (needs >= 10 points).",
            "max_height_mm = 99th percentile of those heights (robust to spikes); mean_height_mm = their mean.",
        ], f"max_height_mm is the third of the sorted dimensions (weight {w['dimensions']}) and decides "
           "'same face up' for label comparison."),
        ("3D centre", ["center_xyz_mm"], "features/parcel_position.py", [
            "Mean camera XYZ of the valid above-threshold points.",
        ], "Diagnostics only."),
        ("Highest point", ["highest_point_px", "highest_point_xyz_mm"], "features/highest_point.py", [
            "Median-blur (5 px) the heights inside the mask, outside = 0.",
            "Take the arg-max cell: its (row, column) and its camera XYZ.",
        ], "Diagnostics only (a robust top point, e.g. for a gripper)."),
        ("Top-view footprint", [], "parcel_features._top_view", [
            f"Project the valid points onto the conveyor plane and rasterise them on a {parcel.top_view_mm} mm grid "
            "(max height per cell), close 3 px, keep the largest outline and fill it.",
            "This is independent of camera distance and parcel position, so all mm features below use it.",
        ], "Basis for area, circumference, dimensions, orientation, plane centre and volume."),
        ("Area", ["area_mm2"], "features/parcel_area.py", [
            "Filled footprint cells x cell area.",
            f"Parcels below {parcel.min_area_mm2:.0f} mm2 are dropped (minimum-area filter).",
        ], "Filter only."),
        ("Circumference", ["circumference_mm"], "features/parcel_circumference.py", [
            "Arc length of the footprint outline x cell size.",
        ], "Diagnostics only."),
        ("Length and width", ["length_mm", "width_mm"], "features/parcel_dimensions.py", [
            "Minimum-area rotated rectangle around the footprint outline; long side = length, short side = width.",
        ], f"Sorted with max_height_mm into three dimensions, compared largest-to-largest (weight {w['dimensions']}, "
           f"tolerance {compare.dimension_tolerance_mm} mm + {compare.dimension_tolerance_fraction:.0%})."),
        ("Orientation", ["orientation_deg"], "features/parcel_orientation.py", [
            "Angle of the rectangle's long edge in conveyor XY, folded to [-90, 90).",
        ], "Reference axis for label pose and label angle."),
        ("Plane centre", ["center_plane_mm"], "features/parcel_position.py", [
            "Centre of the rotated rectangle, converted back to conveyor-plane mm.",
        ], "Label pose origin; temporal mode predicts where a parcel moves between frames from it."),
        ("Volume", ["volume_cm3"], "features/parcel_volume.py", [
            "Sum over footprint cells of the cell height x cell area (empty cells get the median parcel height).",
            "Assumes the parcel is solid below its visible top.",
        ], f"Physical score, weight {w['volume']}, Gaussian on |log ratio| with tolerance {compare.volume_tolerance}."),
        ("Hue / saturation / brightness", ["hue_deg", "saturation", "value", "colored_fraction"],
         "features/parcel_hsv.py", [
            "HSV of the (corrected) cloud colours inside the mask.",
            f"Pixels with S >= {parcel.min_saturation} and V >= {parcel.min_value} are 'coloured'; "
            "colored_fraction is their share.",
            "hue_deg = saturation-weighted circular mean of coloured pixels, None when < 5 % are coloured.",
        ], "Diagnostics only."),
        ("Material colour", ["color_lab"], "features/parcel_color.py (median_lab, material_color)", [
            "First the median CIE-LAB of the whole mask.",
            "After label assignment: remove assigned label masks (dilated 5 px) and white paper/glare pixels "
            "(OpenCV L >= 204, |a|,|b| <= 12); take the median LAB of what remains.",
            "If less than 25 % remains, retry without the paper rule; if still too little keep the first value.",
        ], f"Physical score, weight {w['color']}, CIE76 tolerance {compare.color_tolerance}; delta-E above "
           f"{compare.color_veto_delta_e} multiplies confidence by {compare.color_veto_factor} (veto)."),
        ("Timestamp", ["timestamp"], "features/timestamp.py", [
            "Zivid frame.info.time_stamp, shared by every parcel in the frame.",
        ], "Temporal mode: a parcel whose position continues a track within max_gap_s is the same passage; "
           "an identity can only reappear after min_lap_s. Timing never proves identity on its own."),
        ("Barcodes (decoding)", ["barcodes", "labels[].barcodes[]"], "barcode_scanner.py, label_features._barcodes",
         [
            "The Zivid barcode API scans the full 2D image (the only decoder).",
            "Each SDK box is refined to a rotated outline (1D: bar-direction fit; 2D: matrix fit); otherwise the "
            "axis-aligned SDK box is kept (geometry 'sdk_box').",
            "Hybrid/YOLO modes: a YOLO barcode box containing a decoded code tags it 'zivid+yolo'; a YOLO box without "
            "a decoded code becomes an undecoded barcode (geometry 'yolo') that replaces an undecoded SDK candidate.",
            "Each code joins the label containing its centre; decoded codes outside all labels get a "
            "barcode + quiet-zone label.",
        ], f"Decoded values >= {LONG_BARCODE} characters are tracking numbers: a shared one decides the match at "
           f"confidence {compare.barcode_match_confidence}. Shorter values (sort codes) are an identity feature "
           f"(weight {iw['barcode_values']}); inside a label they add 'barcode' (weight {lw['barcode']})."),
        ("Label region", ["labels[].boundary", "corners_px", "area_px"], "label_features.LabelDetector", [
            "YOLO label mode: each YOLO label box is a label ('yolo').",
            "Heuristic mode: from each decoded code, search outward for the first straight colour step on each side "
            "('paper_region'), grow over matching paper, and (if enabled) add text-only labels from print blocks.",
            "Each label goes to the parcel its mask overlaps most in point-cloud coordinates; otherwise it is "
            "'unassigned'.",
        ], f"Labels are paired one-to-one between two sightings (weight {iw['labels']}); only raises confidence."),
        ("Label paper colour", ["labels[].paper_lab"], "features/label_color.py", [
            "Close and median-blur the image to suppress print; black-hat > 35 marks ink.",
            "Median LAB of label pixels that are not ink.",
        ], f"Label score 'color' (weight {lw['color']}, tolerance {compare.label_color_tolerance} delta-E)."),
        ("Label print", ["labels[].ink_ratio", "dhash", "dhash_180"], "features/label_print.py", [
            "ink_ratio = share of ink pixels in the label mask.",
            "Rectify the label (long side horizontal, 64 px high), 9x8 difference hash -> 64 bits; also for the "
            "label rotated 180 deg.",
        ], f"Label score 'print' (weight {lw['print']}): identical at <= {compare.print_same_bits} bits, "
           f"unrelated at >= {compare.print_different_bits} bits Hamming distance."),
        ("Label 3D geometry", ["labels[].length_mm", "width_mm", "area_mm2", "center_xyz_mm", "normal_xyz"],
         "label_features._measure, features/label_size.py, label_area.py", [
            "Map the label mask to the point cloud (needs >= 12 valid points); fit a plane by SVD.",
            "RANSAC homography (3 px) from image pixels to that plane; transform the label corners.",
            "length/width = side lengths, area = polygon area, centre = mean corner on the plane, normal = plane "
            "normal (facing the camera). Barcode length/height/centre use the same homography.",
        ], f"Label score 'size' (weight {lw['size']}, tolerance {compare.label_size_tolerance_mm} mm + 5 %)."),
        ("Label height and tilt", ["labels[].height_above_conveyor_mm", "tilt_deg", "orientation_deg"],
         "features/label_height.py, label_orientation_3d.py", [
            "Height of the label centre above the conveyor plane; tilt = angle between label and belt normals.",
            "orientation_deg = label long axis in conveyor XY.",
        ], "Diagnostics; orientation feeds the label pose angle."),
        ("Label pose on parcel", ["labels[].on_parcel"], "features/label_placement_3d.py", [
            "Label centre minus parcel plane centre, expressed along/across the parcel long axis (mm).",
            "angle_deg = label orientation minus parcel orientation, folded to [-90, 90).",
            "180 deg (or 90 deg for square parcels) turns are tried when comparing.",
        ], f"Label scores 'position' (weight {lw['position']}, {compare.label_position_tolerance_mm} mm) and "
           f"'angle' (weight {lw['angle']}, {compare.label_angle_tolerance_deg} deg)."),
    ]


_PARCEL_FIELDS = ("timestamp", "barcodes", "image_bbox_px", "area_mm2", "circumference_mm", "length_mm", "width_mm",
                  "max_height_mm", "mean_height_mm", "volume_cm3", "orientation_deg", "center_plane_mm",
                  "center_xyz_mm", "highest_point_px", "highest_point_xyz_mm", "hue_deg", "saturation", "value",
                  "colored_fraction", "color_lab")
_LABEL_FIELDS = ("boundary", "texts", "length_mm", "width_mm", "area_mm2", "height_above_conveyor_mm", "tilt_deg",
                 "orientation_deg", "paper_lab", "ink_ratio", "dhash", "on_parcel")
_BARCODE_FIELDS = ("text", "format", "kind", "source", "geometry", "length_mm", "height_mm", "guided_status")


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
