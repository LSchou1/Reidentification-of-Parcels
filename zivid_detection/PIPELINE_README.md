# Parcel pipeline

The pipeline finds parcels on a conveyor in Zivid 2D+3D captures, measures them, reads their labels and barcodes, and
re-identifies the same package across frames.

| Part | Script | Does |
|---|---|---|
| Capture | [capture_sequence.py](capture_sequence.py) | Records `.zdf` frames (2D colour image + 3D point cloud) |
| Triggered capture | [continuous_catalog.py](continuous_catalog.py) | Greyscale parcel trigger, then parallel PNG/ZDF recording for offline analysis |
| Frame analysis | [parcel_pipeline.py](parcel_pipeline.py) | Parcels, labels and barcodes per frame → `features.jsonl` |
| Re-identification | [parcel_catalog.py](parcel_catalog.py) | Matches each parcel to a known package or adds a new one |
| Final-system replay | [final_system_test.py](final_system_test.py) | Independent-run baseline/temporal diagnostics; no accuracy claims without identity labels |

Supporting modules: [parcel_features.py](parcel_features.py) (segmentation and measurement),
[label_features.py](label_features.py) (labels, belt plane, 2D↔3D mapping), [barcode_scanner.py](barcode_scanner.py)
(Zivid barcode API), [conveyor_color.py](conveyor_color.py) (moving-belt colour correction) and the optional
[yolo_detector.py](yolo_detector.py) (trained YOLO model, section 4.6) and [report_figures.py](report_figures.py).

```
.zdf frame (2D colour + 3D xyz)
   │
   ├─ 1. Belt plane + height map ─────────────┐
   ├─ 2. Moving-belt colour correction        │
   ├─ 3. Parcel segmentation (3D) ────────────┤─ whole parcels / partial parcels
   ├─ 4. Barcodes (Zivid SDK) + labels (2D) ──┤
   ├─ 5. Labels → parcels, material colour    │
   ▼                                          ▼
features.jsonl (one line per frame) ──► 6. Catalog matching ──► parcel_catalog.json + overview
```

## Quick start

All commands and options are listed in [README.md](README.md); this section is only a short example.

```
python parcel_catalog.py --list-datasets
python parcel_catalog.py --dataset FastSpeed --workers 4 --image-every 6 --no-comparisons
python parcel_catalog.py --all
python parcel_catalog.py --input ..\data\zivid\raw\Test-Captures1 --empty-conveyor ..\data\zivid\raw\Empty-Conveyor   # any folder
```

Requires the Zivid SDK 2.19 Python package and a Zivid license with barcode detection
(see [SDK and license setup](docs/barcode_api.md)).

---

## Continuous acquisition

[continuous_catalog.py](continuous_catalog.py) is a capture-only entry point; the saved-dataset pipeline and its
commands are unchanged. Commands and controls are in [README.md](README.md#5-greyscale-triggered-continuous-capture).

1. Connect and wait for Enter without capturing. Enter arms greyscale Settings2D monitoring, using
   `configs/Grey-Scale-Fast-Capture.yml` and the local empty-belt PNG by default.
2. Convert both images to greyscale and blur with a 5x5 Gaussian kernel. A pixel counts as changed when it differs
   by more than 20 intensity levels (0-255). Trigger when at least `--trigger-fraction` of the image (default 5%)
   has changed in `--trigger-frames` consecutive greyscale frames (default 2), so single noisy frames or small
   changes are ignored. The armed terminal shows the live changed share for tuning. These are not calibrated
   3D parcel measurements. Reject dimension mismatches;
   the camera placement, settings and lighting must match the reference.
3. Release every greyscale frame without saving. On a trigger, immediately capture combined **2D+3D RGB** using
   `configs/Fast-Optimized-Defaults.yml`. Await point-cloud processing before the next acquisition, preserving the shared
   capture script's constraint. No extra RGB warm-up burst consumes the parcel after detection.
4. Target 0.5 seconds between combined capture starts, accounting for work time. Eight saver threads write every
   PNG/ZDF pair using the existing capture helper, each owning its frame until saving finishes. No 3D parcel
   rejection, barcode analysis, catalog matching, annotation or overview publishing occurs here.
5. Unfinished saves are intentionally unlimited: warn at 40, 45, 50 and each additional five, but never pause or stop
   because of the backlog count. Completed futures are removed. Around 50 live frames may retain 12 GB of GPU memory;
   warning-only operation can exhaust memory if saving is slower than acquisition.
6. Enter stops combined acquisition and drains accepted saves, then waits for a fresh Enter before rearming
   greyscale. Recording does not stop automatically between parcels. Enter during greyscale cancels arming.
   Ctrl+C exits after draining accepted saves; an interrupted acquisition may be incomplete.

Files use unique run IDs and sequence numbers. Each ZDF retains its SDK capture timestamp
(`frame.info.time_stamp`, fractional seconds, timezone unspecified), so no companion timestamp file is necessary.
After recording, run the usual saved-frame catalog workflow with its own 3D empty-belt reference.
The greyscale PNG is only for triggering; it does not replace the 3D belt-plane/guard calibration.
The runner does not control the conveyor. The 0.5-second interval, trigger reliability and 30-second sustained
throughput require hardware validation; terminal timing/backlog summaries expose whether saving keeps up.

### Optional final-system passage matching

The final-system runner reuses the analyzer and catalog, but starts a fresh
catalog per recording run and writes unique local reports. Its default detectors
are YOLO parcels/labels with hybrid full-frame Zivid decoding plus YOLO-only
undecoded boxes. Production defaults are unchanged. Hybrid pairs detections by
position and suppresses duplicate YOLO polygons at IoU >= 0.8; it never drops an
SDK-only valid decode because YOLO missed it or invents a decode for a YOLO box.

`passage_tracking.py` uses SDK timestamps and existing footprint centers to
predict short-term motion with calibrated plane velocity. One-to-one,
unambiguous associations preserve one passage across repeated frames.
Competing associations within 10% of position tolerance are uncertain and
competing old tracks are retired. Missing geometry or invalid timing fails
temporal replay, rather than silently using appearance-only continuity.

New passages are ineligible for an identity before the measured minimum lap
interval from its most recent passage start. This veto precedes catalog
assignment and decisive barcode matching; an older matching sighting cannot
bypass it. A continued passage keeps its identity based on motion association
(its reported confidence of 1 is a continuity decision, not measured accuracy).
After the minimum interval, physical features/barcodes still decide. No
arbitrary maximum lap time rejects a parcel that missed a lap or stopped.

Timing is opt-in and requires measured minimum lap, maximum continuity gap,
position tolerance and signed plane velocity. Live-Flow runs at 200 mm/s with
a lap of about 185-189 s (`min_lap_s` 170). The two READMEs contain commands,
prerequisites and the deferred labelled evaluation procedure. Catalog size,
temporal eligibility and synthetic tests cannot prove real-data identity
correctness; overlap and missed detections may still fragment passages.
---

## 0. Datasets and runs

[datasets.json](datasets.json) lists each test set: folder, belt speed (mm/s), empty-belt capture and the
camera-to-conveyor transform (`.yml` exported from Zivid Studio). Entries override the manifest defaults; FastSpeed
was recorded with a different camera placement, so it uses `configs/ConveyorTransform.yml` and its own empty belt
`../data/zivid/raw/Test-Captures-FastSpeed-EmptyConveyor`. All manifest paths are relative to
`zivid_detection/datasets.json`; configurations are tracked, recordings/results are local.

**Every dataset needs an empty-belt capture** recorded with the same camera placement
(`python capture_sequence.py --count 1 --output-dir <folder>`). A dataset without one fails before its results folder
is touched, and `--list-datasets` marks it `EMPTY BELT MISSING`. `--input` runs need `--empty-conveyor`.

The transform is **only used by the colour correction** (step 2), to know which way the belt moves. The belt plane for
heights and measurements comes from the empty-belt capture (step 1), never from the transform.

`--dataset X`:
1. Deletes `../data/zivid/results/Results-Catalog/X` (only inside the results root, and never a folder containing `.zdf` files).
2. Runs `parcel_pipeline.main` on every frame, writing `features.jsonl`.
3. Builds a new catalog from `features.jsonl` (never extends an earlier run) and writes `run_info.json`.

Several datasets run one after another; a failing dataset is reported and the rest still run.

**Performance options**
- `--workers N`: frames are analysed in N spawned processes. Each worker has its own `zivid.Application` and
  analyser; it receives only file paths and returns records and encoded images. At most N frames are in flight, and
  results are written in file order by one writer, so the output is identical to a serial run.
- `--image-every N`: saves `*_features.jpg` for frame 0 and every Nth frame. All frames are still analysed.
- `--no-comparisons`: skips `comparisons.csv`, which has S·(S−1)/2 rows for S sightings (2.4 million for FastSpeed).
- `--timings`: per-stage timing statistics in `run_info.json`.

---

## 1. Belt plane and height map

The plane is fitted **once, from the empty-belt capture** (`ConveyorPlane.fit_empty_belt` in
[label_features.py](label_features.py)), with a trimmed least-squares fit:
1. Up to 60,000 valid points, taken as an even grid subsample (deterministic, no random sampling).
2. A least-squares plane (SVD: the normal is the direction of least spread) through all of them.
3. Refit through only the points close to the previous plane, and repeat until the set stops changing. "Close"
   starts at the median distance, because raised guards pull the first fit a few mm off the belt while the belt is
   still the closer half; it then tightens to 4 mm.
4. If fewer than 50 % of the points end within 4 mm of the plane, the capture is rejected ("is this an empty-belt
   capture?"). On the real empty belt about 82 % are, and the result matches the earlier RANSAC fit to 0.003°.

The normal is oriented towards the camera, and the plane is stored as a rotation + centroid: `to_plane_coords` gives
belt X/Y in mm and Z = height above the belt.

**Ignore mask:** everything already more than 2 mm high on the empty belt (side guards, rails), plus pixels outside
the belt's left/right boundaries, is dilated by 7 px and cleared from every frame's parcel mask. The boundaries are
the first and last valid points within 2 mm of the plane in each row containing belt points. This excludes guards
even where the empty capture has missing 3D returns; colour is not used. Interior missing-data holes are not masked
just because they are missing, and rows without belt points retain only the raised-obstacle mask. Parcels extending
beyond the calibrated belt boundaries are clipped by this mask.

**Placement check:** nothing can be below the belt. If more than 5 % of a frame's points are more than 15 mm below the
empty-belt plane (or the point cloud has another size), the camera has moved since the empty belt was recorded, and
the frame stops with "The empty-belt capture does not match this camera placement". Matching recordings have under
0.5 % such points; a swapped empty belt gives 14–35 %.

**Height map:** the plane Z of every point in mm (NaN where the camera has no point). It is computed once per frame and
shared by parcel segmentation, label detection and measurement.

**Resolutions:** the 3D capture uses `by2x2` sampling, so the point cloud has half the resolution of the 2D image.
`PixelMapping` converts between them (`image = cloud × stride + offset`) when labels found in 2D are assigned to
parcels found in 3D.

---

## 2. Moving-belt colour correction ([conveyor_color.py](conveyor_color.py))

Only applies when the dataset speed is > 0. The colour image is exposed before the 3D patterns, so on a moving belt
the point-cloud colours belong to where the objects *were*.

**Delay** (`capture_timeline`), from the settings stored in the ZDF and the timing model behind Zivid's acquisition
speed calculator (per camera model):
- 3D image period = max(202 µs + 3D exposure, readout time for the sampling mode).
- 3D start = total acquisition time (from the ZDF) − number of patterns × period.
- 3D middle = 3D start + (patterns − 1)/2 × period + exposure/2.
- Colour time = 2D exposure / 2.
- **delay = 3D middle − colour time.** For example, about 90 ms in SpeedTest-01ms, i.e. a 9 mm shift at 100 mm/s.

| Value | Source |
|---|---|
| Camera model, 2D and 3D exposure, sampling mode, engine | ZDF (`frame.settings`, `frame.camera_info`) |
| Total acquisition time | ZDF (`frame.info.metrics.acquisition_time`), measured by the camera |
| Lens intrinsics | ZDF (`estimate_intrinsics(frame)`) |
| Frame overhead (202 µs), readout per sampling mode, patterns per engine | Constants from Zivid's timing model |
| Belt speed | `datasets.json` / `--speed` |

Assumed: the 2D image is taken first, starting at t = 0, and the 3D patterns run back to back at the end. The time
between consecutive frames is not used. A 3D-only capture with the same settings would give a measured 3D duration to
replace the modelled `patterns × period`, which would check both the constants and the "no gap" assumption.

**Resampling:**
1. Belt direction in camera coordinates: image "down" (0, 1, 0) projected onto the belt plane from the transform.
   The belt is assumed to move from the top to the bottom of the image.
2. Each 3D point is moved back by speed × delay along that direction.
3. It is projected into the colour image with the camera intrinsics (including k1–k3 and p1–p2 lens distortion).
4. Its colour is sampled there with bilinear interpolation. Points that project outside the image keep their colour.

This is done in chunks of 4,096 points to limit memory. If the correction fails, the frame is analysed with the raw
colours and a warning is printed once. Only colours are corrected; 3D positions and label sizes are not.

---

## 3. Parcel segmentation ([parcel_features.py](parcel_features.py))

Everything here works on the **point-cloud grid**. The Zivid point cloud is organised: a 2D array (half the 2D image
resolution with `by2x2`) where each pixel holds the X, Y, Z of one 3D point. The height map is the same array with one
height per pixel. Masks, kernels and contours are therefore 2D image operations, but on a mask made from 3D heights,
and each contour pixel points to a real 3D point. Sizes in mm come from those 3D points, not from pixel counts.

A *kernel* is a small square window (e.g. 5×5 pixels) slid over the mask. *Erosion* keeps a pixel only if the whole
window is set; *dilation* sets it if any pixel in the window is set. *Opening* (erode, then dilate) removes specks
smaller than the window; *closing* (dilate, then erode) fills holes and gaps smaller than it. The label steps (4.3–4.4)
use the same operations on the full-resolution 2D colour image instead.

### 3.1 Candidate shapes
1. **Threshold:** points more than `min_height_mm` = 2 mm above the belt; the ignore mask (rails) is cleared.
2. **Morphology:** opening with a 5×5 kernel removes isolated noise; closing with a 9×9 kernel fills small holes,
   such as missing points on shiny bags.
3. **Contours:** `cv2.findContours` traces the border pixels of each connected white region of the mask; each outline
   is one candidate parcel. `RETR_EXTERNAL` keeps only outer outlines, so holes inside a parcel are ignored.

### 3.2 Field-of-view edge: whole vs. partial parcels
The camera returns no points in an uneven band around the image, deeper on some sides and changing with the scene.
A parcel entering or leaving the view is cut off by that band, not by the image border, so checking only the
image border is not enough. The edge of the real field of view is therefore found in each frame
(`_field_of_view`):

1. **Valid mask:** finite points, cleaned with a 5×5 opening so single stray points don't count.
2. **Edge profiles** (`_edge_profile`):
   - For each column, the first and last row with valid data gives the top and bottom edges.
   - For each row, the first and last column with valid data gives the left and right edges.
   - Each profile is median-filtered over 31 px (`fov_smooth_px`), so holes, shadows or dark spots inside the view
     don't dent the edge, and stray points in the band don't extend it.
3. **Inside region:** pixels between the top/bottom limits of their column *and* between the left/right limits of
   their row. The outermost image row/column is never inside.
4. **Edge band:** the outside region dilated by a (2 × 15 + 1) px square, so everything within `fov_margin_px` = 15 px
   of the view edge.

A contour with points in the edge band is cut off. To name the cut-off sides (`clipped_sides`), each
contour point in the band is assigned to the view limit it is closest to straight up, down, left or right (distance
to that column's top/bottom limit or that row's left/right limit, also capped by the image border). A side is
reported if it gets at least 2 × 15 = 30 points; otherwise the side with the most points is used. Measuring against
the actual limits rather than the parcel's bounding box keeps the names right on a slanted or curved view edge.

Only a cut-off at the **top or bottom** (`partial_sides`, the belt's travel direction: parcels entering or leaving)
makes a **partial parcel**. A parcel touching only the left or right view edge lies against a side guard and is
complete, so it stays a whole parcel. A parcel cut at the top and left is partial, and both sides are reported.

Partial parcels are kept in `partial_parcels` (centre, bounding box, cut-off sides, visible area in mm²) and drawn
grey, but they are **never catalogued**: their size and volume would be wrong.

Only partial parcels with a visible area of at least 5,000 mm² are kept. The area is the convex hull of the contour's
points in the belt plane.

### 3.3 Measuring a whole parcel (`measure_parcel`)
Uses points inside the contour that are more than 2 mm high.

- **Height:** the 99th percentile of all point heights (the top 1 % is skipped to ignore spikes). This is the height of
  the parcel's highest part above the belt, so a tilted box reads taller than its own side length. The volume below
  uses every point's height.
- **Top view:** the points are projected into belt-plane coordinates and rasterised on a 2 mm grid, keeping the
  maximum height per cell, with a 3×3 closing.
  - **Footprint:** the largest outline in the grid, filled. Its area is used only by the minimum-area filter; area and
    circumference are not saved or compared.
  - **Length, width, orientation:** the smallest rectangle, at any angle, that contains the whole footprint
    (`cv2.minAreaRect`). It is computed exactly, not by trial and error: the smallest enclosing rectangle always has
    one side along an edge of the footprint's convex hull, so OpenCV only tests those few angles ("rotating
    calipers") and keeps the smallest. The orientation is the long side's angle in belt coordinates (−90° to 90°).
  - **Volume:** the sum over footprint cells of cell height × 4 mm². Empty cells (holes in the point cloud) get the
    parcel's median height.
- **Colour:** the mean LAB colour (refined to the material colour after label assignment, see §5).

Parcels with a footprint under `min_area_mm2` = 5,000 mm² (about 7×7 cm) are dropped. Parcels are sorted top to bottom,
then left to right, which gives their index P0, P1, … in a frame.

---

## 4. Barcodes and labels

Labels are found in the full-resolution 2D image.

### 4.1 Barcode detection ([barcode_scanner.py](barcode_scanner.py))
All detection and decoding uses the licensed Zivid SDK (`zivid.experimental.toolbox.barcode.BarcodeDetector`, created
once and reused):
- **Linear codes** (Code128, Code39, Code93, EAN-8/13, UPC-A/E, ITF): `detect_linear_codes` then
  `decode_linear_codes`. Detection returns a bounding box for every candidate *before* decoding, so codes that
  don't decode still have a box; they are kept as *unconfirmed*.
- **Matrix codes** (QR, Data Matrix): `read_matrix_codes` detects and decodes in one call and only returns decoded
  codes, so an unreadable matrix code gives no box.
- **Duplicates:** reports with the same value whose boxes overlap by at least 50 % are merged.
- **Errors:** SDK and license errors are raised, never turned into an empty result.

### 4.2 Barcode outline (`_refine_linear`, `_refine_matrix` in [label_features.py](label_features.py))
The SDK only gives axis-aligned boxes, plus the read direction of decoded codes (`orientation()`, SDK 2.19), so the
rotated outline is measured inside each box, enlarged by 10 %:
- **Linear:**
  1. **Bar angle:** for a decoded code, the SDK read direction is *u* (across the bars). For an unconfirmed
     candidate, the brightness gradient (Scharr filter) is computed per pixel. At every bar edge it points straight
     across the bars, so the strong gradients share one direction. The structure tensor gives that dominant
     direction; its *coherence* (0 = random, 1 = all parallel) must be at least 0.4. This gives two axes: *u* across
     the bars and *v* along them.
  2. **Rotate into the code frame:** every edge pixel whose gradient lies within ~25° of *u* is kept and its position
     is expressed as (u, v). The code is now axis-aligned in these coordinates.
  3. **Bar height (along v):** count the edge pixels per v row. Rows through the bars have many edges; the text under
     the code has few, all in different directions. The longest run of rows with at least half the busiest row's
     count is the bar band; it must be at least 6 px.
  4. **Code length (along u):** inside the band, find the u columns that have edges along most of the band. Between
     bars the gaps are small; the quiet zone at each end is a large gap. Columns are grouped, splitting at gaps over
     4 × the typical bar spacing, and the largest group is the code. Another group is added if it is itself a bar
     pattern overlapping the SDK box (a crease or glare spot splitting the code).
  5. **Corners:** the band's v limits and the code's u limits form a rectangle in (u, v), which is mapped back to
     image pixels.
- **Matrix:** Otsu threshold, closing, the largest dark blob → minimum-area rectangle. It must be roughly square and
  fit the SDK box.
- **Fallback:** if the outline can't be measured, the SDK box is kept (`geometry: "sdk_box"`), without angle or size.
- **Read direction:** every decoded code also reports `read_angle_deg`, the SDK read direction in [0, 360)° clockwise
  as displayed (0 = upright, 180 = upside down), also with the `sdk_box` fallback.

### 4.3 Label around a barcode
A shipping label is a light, evenly coloured sheet with print on it. The idea is simple: start at the barcode and look
outwards until the colour changes from "paper" to "parcel".

**Preparation (once per frame):** the print would interfere, so a copy of the image with the print removed is made:
dark text and bars are painted over with the surrounding paper colour (a 15×15 closing, then a 7×7 median blur). This
copy is converted to LAB (lightness + two colour axes) for colour comparisons. A separate *ink mask* marks the print.

Each decoded barcode, largest first, gets a label in one of three ways. A barcode lying on a label that is already
found just joins that label.

1. **Rectangle search** (`_find_label`), for labels with clear straight edges:
   - The image is rotated so the barcode is horizontal (labels are printed with the code parallel to their edges).
   - From each of the four sides of the code, it walks outwards in 3 px steps, up to 3 × the code size. At every
     step it compares the colour just before and just after, using the median along the whole side so a wrinkle or
     glare spot doesn't count. The first clear colour change (difference ≥ 8; colour counts 2.5× more than
     brightness) is that side's label edge.
   - Check: each of the four edges must show that change along at least 75 % of its length. A straight line where
     the colour changes all the way along is a real label edge; a shadow or a fold usually isn't.
   - Success → a `paper_region` label.
2. **Paper growing** (`_grow_labels`), when no clear rectangle is found (e.g. a curved label on a bag):
   - The paper colour is taken under the code. Starting there, all connected pixels with a similar colour (difference
     < 14) are collected, and the rectangle around them is the label.
   - It is rejected if it spreads too far (reaches 600 px from the code, meaning it leaked onto a similar-coloured
     parcel), is not rectangle-like (fills < 70 % of its rectangle) or is barely larger than the code.
3. **Barcode only:** if both fail (e.g. a code printed straight on the parcel), the "label" is just the code plus a 15 %
   margin.

Undecoded (*unconfirmed*) barcodes can be false detections, so they may join a label found from another code but never
create one.

### 4.4 Labels without a barcode (`_find_text_labels`)
Labels with only text (or with an unreadable code) are found from the print instead:
1. **Find text blocks:** a 21×21 closing joins the letters of the ink mask into blocks. Each block
   of at least 1,500 px is a possible label.
2. **Grow paper around it,** as in 4.3 step 2, first with a strict colour tolerance (14), then looser (28, 42) if that
   fails.
3. **Keep it only if it looks like a label:**
   - at least 60 px on the short side;
   - 1.5–50 % of it is print (not blank, not all print);
   - the paper is fairly light (L ≥ 110);
   - it stands out from the area just around it (contrast ≥ 18);
   - with 3D data: the label lies on a parcel (≥ 90 % above 2 mm) and is mostly surrounded by parcel (≥ 60 %). This
     stops a whole white parcel on the belt being taken as a label.
4. **Merge:** if it covers labels already found, they are merged into one.

### 4.5 Label description and 3D measurement
- **Paper colour:** the mean LAB of all label pixels in the original image, including print.
- **Print fingerprint:** a 64-bit difference hash (dHash) of the label rectified to 64 px high, stored for both 0° and
  180°, so a turned label still matches.
- **Size in mm** (`_measure`):
  1. The label's 3D points get an SVD plane fit.
  2. A RANSAC homography maps image pixels to that plane.
  3. The label and barcode corners are mapped through it, which works even where edge points are missing.
  - This gives the label length, width, area, 3D centre and orientation on the belt, and each barcode's length and
    height in mm.

### 4.6 Optional YOLO detectors ([yolo_detector.py](yolo_detector.py))
To compare the Zivid barcode API and the heuristics above with machine learning, each stage can use the
YOLOv8s-OBB model trained in `../model_training` (classes `barcode`, `label`, `parcel`; rotated boxes in the 2D image;
weights `batch16-best.pt`). The batch 16 and 24 checkpoints were retrained; batch 16 prediction confidence is now
0.30 (previously 0.35), matching its validation-selected threshold. The optional detector uses the same 0.30 default.
The model runs once per frame on the full-resolution BGR image (~20 ms on the GPU at 1280 px); the stages only select
its boxes by class and confidence. The default stays the 3D + heuristic + API pipeline.

| Stage | Option | Method |
|---|---|---|
| Parcels | `--parcel-detector yolo` | Each YOLO parcel box (most confident first) is mapped to the point-cloud grid. Isolated boxes expand by 30 image pixels before height segmentation to recover outlines clipped by a tight box. Expansion is disabled when box masks overlap or lie near the measured field-of-view edge, and it is clipped at other boxes. Inside the region, points above the existing height threshold and not already taken form one parcel (opening/closing, largest contour); the field-of-view check of 3.2 still marks partial parcels. Measurement (3.3) is unchanged. Touching parcels split only when YOLO provides separate boxes. |
| Labels | `--label-detector yolo` | YOLO label boxes are the labels (`boundary: "yolo"`). A barcode joins the box containing its centre; decoded or YOLO codes outside every box get a barcode-only label (4.3, step 3). No text-only labels (4.4). Description and 3D measurement (4.5) are unchanged. |
| Barcodes | `--barcode-detector yolo` | YOLO barcode boxes only (`geometry: "yolo"`, `source: "yolo"`), not decoded; side ratio ≥ 0.75 → `2d`, else `1d`. The SDK is not called. |
| Barcodes | `--barcode-detector yolo-guided` | YOLO boxes (lower threshold, 0.2) are padded by 15 %. The SDK still searches the **whole** frame (SDK 2.19 accepts only a whole `Frame2D`, no crop), but only linear candidates centred in a box are decoded and only matrix codes centred in a box are kept. Each YOLO box is then `decoded` (an SDK code lies in it; `source: "zivid+yolo"`), `sdk_candidate_not_decoded` (an undecoded SDK candidate lies in it; the YOLO box replaces it) or `missed_by_sdk`. |

Guided decoding cannot read more codes than the API, because the SDK still finds the candidates. What it gives is fewer
decode calls and false positives outside the boxes, and a per-box explanation of what the API missed. A true crop-and-
rescan (e.g. upscaled crops of `missed_by_sdk` boxes) would need an SDK that accepts image crops or a second decoder.

[compare_detectors.py](compare_detectors.py) runs presets of these options on the same frames and the same belt plane
and scores the decoded values against `expected-barcodes.json`.

The separate [`zxing_decode`](../zxing_decode/README.md) evaluation compares ZXing decoding of saved batch 16 barcode
boxes with the Zivid API on the frozen test split. It does not change the live pipeline's barcode detector or decoder.

---

## 5. Frame assembly ([parcel_pipeline.py](parcel_pipeline.py), `FrameAnalyzer.analyze`)

- **Label → parcel:** each label mask is mapped to the point-cloud grid; the parcel with the largest overlap gets it.
  Labels with no overlap are stored as `unassigned_labels`.
- **Label pose on the parcel** (`label_placement_on_parcel`): the label centre is mapped from image pixels to the
  point-cloud grid and stored as `center_uv` fractions of the parcel's 2D minimum-area rectangle. The angle remains
  relative to the parcel orientation in conveyor XY. During comparison the fractions rotate about `[0.5, 0.5]`.
  This legacy 2D placement is perspective-dependent; catalog entries without `center_uv` skip the position score.
- **Material colour** (`material_color`): the parcel's mean LAB colour without assigned label masks (dilated 5×5).
  White/grey pixels, undetected labels and glare are retained. At least 25 % of the parcel must remain after detected
  label removal; otherwise the initial whole-parcel mean is kept.
- **Output:** one JSON line per frame in `features.jsonl`: `file`, `timestamp`, `parcels`, `partial_parcels`,
  `unassigned_labels`, `color_correction`, and `detectors` when a YOLO option is used (methods, weights SHA-256,
  thresholds, inference time, guided counts). With `--debug`, every barcode result is printed, and candidate images
  and JSON (`*_candidates.jpg/.json`) are saved.
- **Report figures** (`--report-figures DIR`, [report_figures.py](report_figures.py)): for selected frames, every
  step above is drawn from the analyzer's own intermediates (no second analysis) as `NN_<step>.png` plus a captioned
  `panel.png`/`panel.pdf`. The 3D top view projects each parcel's points onto the belt plane at 1 mm per cell,
  turned to the camera image orientation.

**Annotated image** (`*_features.jpg`):

| Colour | Meaning |
|---|---|
| Magenta | Parcels, with dimensions and volume |
| Green | Labels |
| Orange / red | Barcodes |
| Grey | Partial parcels, labelled `partial (side)` |

---

## 6. Re-identification ([parcel_catalog.py](parcel_catalog.py))

Each parcel in a frame is compared with **every sighting** of every package in the catalog. A package's score is its
best sighting, because each sighting may show another side or turn. All settings are in `CompareConfig`.

### Stage 1: tracking number
A decoded value of 8 or more characters on both sightings → the same package, confidence 1.0. Different tracking
numbers do not count against a match by default (`conflicting_barcode_factor` = 1.0), because only one of several
labels may be readable per capture.

### Stage 2: physical features
Each feature gives a similarity `exp(−½ (difference / tolerance)²)`: 0.61 at one tolerance, 0.14 at two.

| Feature | Difference | Tolerance | Weight |
|---|---|---|---|
| Colour | CIE76 ΔE of material LAB | 10 | 1 |
| Dimensions | RMS of per-dimension errors over the three dimensions sorted largest first | 12 mm + 8 % per dimension | 3 |
| Volume | \|log(volume ratio)\| | 0.2 (about 20 %) | 6 |

- **Combining:** a weighted *geometric* mean, so one feature that clearly disagrees pulls the score down.
  A weight of zero disables a comparison term; it cannot contribute when it is the only available measurement.
- **Sorted dimensions:** a parcel standing upright still matches itself lying down.
- **Same face up:** the two max heights are reported as metadata when they agree within the dimension tolerance.

**Label boost:** labels can only raise the score.
- **Pairing:** labels are paired one-to-one (Hungarian assignment). Each pair is scored on:

  | Feature | Tolerance | Weight |
  |---|---|---|
  | Size | 8 mm + 5 % | 1 |
  | Area | \|log(area ratio)\| 0.15 | 1 |
  | Paper colour | ΔE 12 | 1 |
  | Print (dHash) | 8 bits = identical, 26 bits = unrelated | 1 |
  | Position on the parcel | Euclidean `center_uv` distance / √2; 0.0972 (3 × 0.0324 standard deviation) | 1 |
  | Angle | 13° | 0.5 |
  | Shared code | — | 2 |
  | Barcode size (sorted length/height of the closest barcode, decoded or not) | 5 mm | 1 |

- **Turns:** the parcel is tried turned by 0° and 180°, plus 90° and 270° if width/length > 0.85.
- **Weak pairs:** pairs under 0.35 are dropped.
- **Label score:** the sum of the pairs divided by the smaller label count, so extra labels on one side don't hurt.
- **Short codes:** shared short codes (sort codes) add a Jaccard score (weight 1 vs. 3 for labels).
- **Applying it:** `confidence = physical + 0.5 × identity × (1 − physical)`.

**Colour veto:** ΔE > 8 halves the confidence (also after a label boost). Repeat sightings of a package measure ΔE 0–3;
a black vs. dark-grey bag measures about 14.

### Decision (`ParcelCatalog.add_frame`)
1. **Score matrix:** frame parcels × catalog packages.
2. **Assignment:** only scores ≥ 0.90 take part; a Hungarian assignment (`linear_sum_assignment`) gives each parcel at
   most one package and each package at most one parcel per frame. Two parcels in one frame can never be the same
   package.

   *Hungarian assignment* solves the "who goes with whom" problem: given a table of scores between N parcels and M
   packages, it finds the one-to-one pairing with the highest total score (SciPy's `linear_sum_assignment`). Simply
   giving each parcel its best package could hand one package to two parcels; this can't. The same method pairs the
   labels of two sightings in the label boost.
3. **Matched:** a sighting is added (file, parcel index, timestamp, confidence, reason, full breakdown). The match is
   flagged *ambiguous* if the second-best package scores within 0.05.
4. **Not matched:** a new package `PKG-nnn`. The reason records the best candidate and why it lost.
5. **Already catalogued:** a frame whose file is already in the catalog is skipped, so re-running never creates
   duplicates. `--max-age` can drop packages not seen for N seconds.

### Inspection-only visualisation

`inspect_pipeline.py` is an explicitly invoked offline viewer for one saved ZDF. It calls the same analyzer and
detection logic, but supplies an optional diagnostics collector and writes only to a new folder under
`../data/zivid/inspection/`. The regular `parcel_pipeline.py` / `parcel_catalog.py` entry points do not enable
diagnostic collection; inspection never calls their writers, dataset cleanup or camera-capture paths.

The report groups actual intermediates by selected workflow: empty-belt plane and masks, height threshold and
morphology, field-of-view classification, parcel measurement footprint, barcode outcomes, print suppression,
barcode-edge searches, paper-growth checks, text-label candidate checks, label geometry and parcel assignment.
Each evidence item records its status and relevant values/limits; YOLO branches are recorded as selected, and
heuristic branch evidence is present only when it ran. The matching workflow replays ordered `features.jsonl`
records through the target frame into a fresh in-memory catalog; it does not use a saved catalog's package state.
The report checks whether target-frame records match the re-analysis before relating replayed IDs to detections.

This visualisation cannot reveal internal Zivid SDK barcode-detector operations or greyscale trigger decisions
whose monitoring frames were not saved. To avoid shared CPU/GPU/disk contention, run it offline rather than beside
production cataloging. See the [usage guide](README.md#43-offline-workflow-inspector-separate-from-cataloging)
for commands and provenance limits.

---

## Outputs (`../data/zivid/results/Results-Catalog/<dataset>/`)

| File | Content |
|---|---|
| `features.jsonl` | Per-frame analysis (step 5) |
| `*_features.jpg` | Annotated frames (every Nth with `--image-every`) |
| `parcel_catalog.json` | Packages, sightings, confidence and score breakdown per sighting |
| `catalog_overview.jpg` / `catalog_overview_01.jpg`, … | One row of crops per package, 40 packages per page, at most 12 evenly spaced sightings per row |
| `comparisons.csv` | Every sighting vs. every other, per feature (skip with `--no-comparisons`) |
| `run_info.json` | Settings, frame/package/barcode counts, optional stage timings |

## Known limitations
- **Merged parcels:** touching parcels become one shape and give an odd package with 1–2 sightings.
- **Motion:** only colours are corrected for belt motion; label and barcode sizes in mm are not.
- **No tracking:** matching uses appearance only, so two identical-looking packages without a readable tracking number
  can be confused.
- **Tuning:** thresholds are tuned for the current camera height and the native 2D resolution, and may need retuning
  if either changes.
