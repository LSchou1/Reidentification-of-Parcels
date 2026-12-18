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

Temporal identity assignment is offline: track all ordered frames, close the
final passage, then match completed passage descriptions. Median sorted physical
dimensions, volume and Lab colour use available measurements only. Corresponding
labels are associated one-to-one with turn-aware geometry, then their sorted
dimensions, normalized position and Lab colour are median-aggregated. Orientation
uses a circular median modulo 180° (90° for nearly square labels). Barcode-only
geometry remains separate from actual labels; all distinct decoded strings remain.

A completed passage is compared with every earlier completed passage of each ID;
the best passage score is the ID score. Within a passage, tracking already shows one
parcel, so its labels are trusted to recur: the passage keeps one group per label
(the most common count among frames that see labels, ties keep more), and every
detection joins its closest group by running median without a threshold; extra
detections in a frame are dropped. Barcode regions are grouped the same way. Frames
are aligned to the passage
using all four 90° turns, because a near-square parcel can swap measured length and
width. Passage-to-passage label comparison also tries all four turns. Barcodes use the existing rule per
passage pair: shared decoded lists are decisive and disjoint nonempty lists
reject that pair. Minimum-lap eligibility precedes barcode scoring. Passages are
assigned in batches: each batch is every waiting passage on the belt when the
next one completes, and one-to-one assignment maximizes eligible scores, so
overlapping passages cannot share an ID while nonoverlapping returns can reuse
one. Only passages that finished before a passage started are compared with it.
New IDs are created deterministically in replay order. Every original sighting
receives the final passage decision and evidence (including the best-matching
earlier passage), without changing input features. No maximum lap time rejects
stopped parcels.

The report's fixed timing window applies in the ordinary catalog. Final-system baseline replay disables it, and
calibrated passage replay uses its own measured minimum lap. The latter requires measured minimum lap, maximum continuity gap,
position tolerance and signed plane velocity. Only raw analysis in this calibrated experiment writes conveyor-plane positions for replay. Live-Flow runs at 200 mm/s with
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

When a camera-to-conveyor matrix exported from Zivid Studio is supplied, use its Z=0 plane.
The normal faces the camera, so points above the belt have positive height even with an older matrix
whose Z axis faces away from the camera. Each frame shares one float32 height map in mm.
Without a matrix, the plane is fitted once from the empty-belt capture using trimmed least squares.
The empty-belt capture still supplies the guard mask with a Studio matrix.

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

## 2. Moving-belt colour correction

The report uses a measured delay of 90 ms. At 200 mm/s the shift is 18 mm. At other configured
speeds the shift is speed × 0.09 s. The direction is the projection of camera image-down onto the
conveyor plane. Project the shifted 3D points with the frame intrinsics and lens distortion, then sample
the point-cloud colours bilinearly. This reuses the projection and interpolation in
[Pre_Processing.py](../features/Pre_Processing.py).

YOLO, label detection and colour measurements use the corrected image. When the 2D and cloud
sizes differ, the corrected image is resized to the 2D dimensions for detection. The Zivid SDK
decodes the native Frame2D. Its boxes are mapped through the same sampling coordinates before
comparison with YOLO boxes and label assignment. A box without projected 3D support cannot be
assigned in the corrected image.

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

### 3.3 Measuring a whole parcel

The original functions in [features](../features) receive the parcel outline, the belt-relative
height map and the frame intrinsics. Length and width use the smallest rectangle around the outline, scaled to mm
at the mean parcel height. The height saved for matching is the median of finite point heights inside the outline.
Volume still uses the contour area scaled at the median height, multiplied by that median height.
Replaying saved features keeps their original dimensions; reanalyse captures to obtain median height from older p99 features.

The top-view footprint is used for the minimum-area filter and to locate the parcel in the conveyor plane.
Parcels smaller than 5,000 mm² are dropped. Whole parcels are sorted top to bottom, then left to right.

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
- **Fallback:** if the outline cannot be measured, keep the SDK box (`geometry: "sdk_box"`).
- The SDK read direction guides barcode refinement. The exported sticker angle is relative to the parcel.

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

### 4.5 Label and barcode features

- **Size:** map the four corners to point-cloud pixels, take the mean of their heights, then convert the sides of
  their minimum-area rectangle to mm at that distance. A missing depth sample leaves the size unavailable.
- **Label colour:** take the mean Lab inside the label after excluding barcode polygons.
- **Pose:** both labels and barcodes get a 2D placement and orientation relative to the parcel box.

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
| Labels | `--label-detector yolo` | YOLO label boxes are the labels (`boundary: "yolo"`). A barcode joins the box containing its centre; decoded or YOLO codes outside every box get a barcode-only label (4.3, step 3). No text-only labels (4.4). The sticker features use the YOLO box corners. |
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
- **Sticker pose:** project the label or barcode centre along the long and short sides of the parcel box.
  The relative angle is between the corresponding long axes in the image. YOLO mode uses the original parcel OBB.
  The 3D parcel detector uses an enclosing rectangle around its contour.
- **Material colour:** take the mean Lab from the motion-corrected cloud colours inside the parcel contour after
  masking the polygons of detected labels and barcodes. A fully covered parcel has no material colour.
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

1. **Timestamp.** Reject a pair whose timestamps differ by more than 8 s and less than 100 s.
2. **Decoded barcodes.** A shared decoded value matches. If both sightings have decoded values and none is shared,
   reject the pair. Continue when a decoded value is missing on either side.
3. **Universal features.** Compute symmetric relative deviations for volume and each of the three sorted
   dimensions (saved as `dimensions_mm`), and CIE76 distance for Lab. Convert each deviation to a Gaussian similarity and multiply the
   similarities raised to their weights. Reject pairs below the universal threshold (0.50 by default).
4. **Occasional features.** Pair labels and barcodes separately using Hungarian assignment. Both use their
   sorted sizes, relative angle and normalized placement. Labels also use colour. Apply the same weighted
   product to each pair. Try the layout at 0° and 180°, then use the higher mean similarity to close that
   fraction of the gap to 1.0.
   The denominator is the smaller label count plus the smaller barcode count.

Existing JSONL files can still be read. Re-extract captures to obtain the report measurements and barcode poses in
those records.

### Decision (`ParcelCatalog.add_frame`)
1. **Score matrix:** frame parcels × catalog packages.
2. **Assignment:** only scores ≥ 0.90 take part; a Hungarian assignment (`linear_sum_assignment`) gives each parcel at
   most one package and each package at most one parcel per frame. Two parcels in one frame can never be the same
   package.

   *Hungarian assignment* solves the "who goes with whom" problem: given a table of scores between N parcels and M
   packages, it finds the one-to-one pairing with the highest total score (SciPy's `linear_sum_assignment`). Simply
   giving each parcel its best package could hand one package to two parcels; this can't. The same method pairs the
   stickers of two sightings in the optional feature boost.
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
barcode-edge searches, paper-growth checks, text-label candidate checks and parcel assignment.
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
- **Motion:** sticker size uses the four corner heights in the motion-aligned image. Size is unavailable if any corner has no valid depth.
- **No tracking:** matching uses appearance only, so two identical-looking packages without a readable tracking number
  can be confused.
- **Tuning:** thresholds are tuned for the current camera height and the native 2D resolution, and may need retuning
  if either changes.
