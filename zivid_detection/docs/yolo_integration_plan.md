# YOLO integration: design notes

Status: **implemented**. Usage is in [README.md](../README.md) (sections 4.1, 4.2 and 6) and the algorithm in
[PIPELINE_README.md](../PIPELINE_README.md) (section 4.6). This note keeps the design decisions for the report.

## Purpose

Test the licensed Zivid barcode API and the 3D/heuristic stages against the YOLOv8s-OBB model trained in
`../model_training` (classes `barcode`, `label`, `parcel`). The model **locates** rotated boxes; it does not decode
barcodes or read text. Decoded values therefore always come from the Zivid SDK.

## Options per stage

| Stage | Default | YOLO alternatives |
|---|---|---|
| Parcels | `--parcel-detector 3d` | `yolo`: hybrid; YOLO boxes select the region, the 3D points inside are measured as before |
| Labels | `--label-detector heuristic` | `yolo`: YOLO label boxes; codes join the box they lie in |
| Barcodes | `--barcode-detector api` | `yolo`: boxes only, no values; `yolo-guided`: API decoding restricted to YOLO boxes |

The model runs once per frame; all stages share its detections. Defaults reproduce the previous output exactly; YOLO
fields are added to `features.jsonl` only when a YOLO option is used, with the weights SHA-256 and thresholds.

## Guided decoding: what is possible with SDK 2.19

`BarcodeDetector` accepts only a whole `zivid.Frame2D`, so a real "crop and decode" is not possible. Implemented:
the SDK detects candidates in the whole frame, and only those centred in a padded (15 %) YOLO box are decoded. Each
box gets `decoded`, `sdk_candidate_not_decoded` or `missed_by_sdk`. This lowers decode work and false positives and
explains misses, but it cannot read more codes than the API.

Ballpark for raising recall (not implemented): for `sdk_candidate_not_decoded` / `missed_by_sdk` boxes, cut the
rotated box out of the 2D image, deskew it to horizontal, upscale it 2-3× and apply CLAHE, then decode it with either

- a future SDK version that accepts an image or region (then the same adapter can be reused), or
- a second decoder (e.g. zxing-cpp, already a test dependency), with its results marked `source: "yolo+zxing"`
  so they stay separate from the licensed API in the comparison.

## Comparison

`compare_detectors.py` loads every frame once and runs the presets `api`, `yolo-guided`, `yolo-barcodes` and
`yolo-all` against one shared empty-belt plane and one shared model, after an untimed warm-up. `summary.csv` scores
the decoded values against `../data/zivid/fixtures/expected-barcodes.json` and records the guided statuses and the
YOLO, barcode-scan and analysis times. On the three standstill frames, `api`, `yolo-guided` and `yolo-all` all
decoded 11/11 expected codes; YOLO inference took ~90 ms per frame within the pipeline.

## Report visualisation

`--report-figures DIR` (with `--report-every N`) writes, per selected frame, one PNG per step and a captioned
`panel.png`/`panel.pdf`:

1. input 2D image, 2. empty-belt plane and masked background, 3. height map, 4. colour correction (moving belt),
5. parcel segmentation (with YOLO parcel boxes), 6. barcodes (API + YOLO boxes), 7. barcode outline close-ups,
8. labels, 9. label-to-parcel assignment, 10. 3D top view with measurements, 11. final annotation.

The figures are drawn from the analyzer's own intermediates, so they show exactly what the run used. Output belongs in
the ignored `../data/zivid/results/Report-Figures/`.
