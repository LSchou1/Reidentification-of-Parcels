# Zivid parcel pipeline: how to run it

The commands to use **right now**. Every `python …` line in this file is checked by
`unit_test/test_readme_commands.py`, so the tests fail if a command here no longer matches the scripts. How the
detection works is explained in [PIPELINE_README.md](PIPELINE_README.md).

## Setup (Windows PowerShell)

Requires Python 3.13, the native Zivid SDK 2.19 and a Zivid license with barcode detection
(see [SDK and license setup](docs/barcode_api.md)). No license or dataset is included in Git.
Create the environment once in the repository root, then run everything from this folder:

```
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r zivid_detection\requirements-dev.txt
.venv\Scripts\Activate.ps1
cd zivid_detection
```

Datasets are expected under the ignored `../data/zivid/` folder; list the known ones with
`python parcel_catalog.py --list-datasets`.

---

## 1. Run the cataloguer on the test datasets (most common)

The datasets (folder, belt speed, empty belt, conveyor transform) are listed in [datasets.json](datasets.json).
Use `--help` with `parcel_catalog.py` for all options and example commands.

```
python parcel_catalog.py --list-datasets
python parcel_catalog.py --dataset SpeedTest-01ms
python parcel_catalog.py --dataset Standstill SpeedTest-01ms Overlap
python parcel_catalog.py --all
```

- Results go to `../data/zivid/results/Results-Catalog/<dataset>/`. That folder is **deleted and rebuilt** on every run, so a re-run
  never mixes with an earlier one. Other datasets' folders are left alone.
- Datasets run one after another; a failing one is reported in the summary and the rest still run.
- `--dataset` takes the manifest name or the folder name (`Test-Captures-Overlap`).

**Large datasets (FastSpeed, LabelsDown, Overlap): use the faster options**

```
python parcel_catalog.py --dataset FastSpeed --workers 2 --image-every 10 --no-comparisons
python parcel_catalog.py --all --workers 2 --image-every 10 --no-comparisons --timings
```

| Option | Effect |
|---|---|
| `--workers N` | Analyse frames in N processes (default 1). Start with 2; more needs more memory. Output is identical. |
| `--image-every N` | Save the annotated `*_features.jpg` only for frame 1 and every Nth frame. All frames are still analysed. |
| `--no-comparisons` | Skip `comparisons.csv` (millions of rows on FastSpeed). |
| `--timings` | Add per-stage timing statistics to `run_info.json`. |
| `--threshold X` | Override the catalog match threshold. |
| `--max-age S` | Forget packages not seen for S seconds. |
| `--manifest FILE` | Use another dataset list than `datasets.json`. |

**Output per dataset** (`../data/zivid/results/Results-Catalog/<dataset>/`): `parcel_catalog.json`, `catalog_overview.jpg` (or
`_01`, `_02`, … pages), `features.jsonl`, annotated `*_features.jpg`, `run_info.json` and, unless skipped,
`comparisons.csv`.

## 2. Add a new dataset

1. Record the frames: `python capture_sequence.py --count 0 --interval 0.5 --save-workers 4 --settings configs\Fast-Optimized-Defaults.yml --output-dir ..\data\zivid\raw\Test-Captures-MyData`
   (Ctrl+C stops). Saving a PNG/ZDF pair takes ~1.4 s per save worker, so a steady interval needs about
   1.75 s ÷ `--save-workers` (1–16, default 1): 4 workers keep up with 0.5 s. If saving falls behind, at most 50 frames
   wait (~240 MB GPU memory each), then capture slows to the saving speed and a warning is printed.
2. **Record an empty belt with the same camera placement** (required; nothing on the belt):
   `python capture_sequence.py --count 1 --settings configs\Fast-Optimized-Defaults.yml --output-dir ..\data\zivid\raw\Test-Captures-MyData-EmptyConveyor`
3. Add it to [datasets.json](datasets.json), e.g.
   `"MyData": {"input": "..\\data\\zivid\\raw\\Test-Captures-MyData", "speed_mm_s": 200, "empty_conveyor": "..\\data\\zivid\\raw\\Test-Captures-MyData-EmptyConveyor"}`.
   Without `empty_conveyor` / `conveyor_transform` the defaults are used (the V2 placement).
4. `python parcel_catalog.py --list-datasets` must not show `EMPTY BELT MISSING`, then run it with `--dataset MyData`.

If the camera was moved after the empty belt was recorded, frames stop with *"The empty-belt capture does not match
this camera placement"*: record a new empty belt.

## 3. Any folder, without datasets.json

```
python parcel_catalog.py --input ..\data\zivid\raw\Test-Captures-Overlap --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --output-dir ..\data\zivid\results\Results-Overlap
python parcel_catalog.py --features ..\data\zivid\results\Results-Overlap\features.jsonl --output-dir ..\data\zivid\results\Results-Overlap --reset
```

- `--input` needs `--empty-conveyor` (a `.zdf` or a folder; the newest `.zdf` is used).
- `--input` runs no colour correction for a moving belt; use a dataset (section 1) or `parcel_pipeline.py --speed`
  (section 4) for that.
- `--features` re-matches an existing analysis without re-reading the frames (fast for tuning `--threshold`).
- Without `--reset` an existing `--catalog` (default `parcel_catalog.json` in `--output-dir`) is extended.

## 4. Frame analysis only (`parcel_pipeline.py`)

```
python parcel_pipeline.py --input ..\data\zivid\raw\Test-Captures-SpeedTest-01ms --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --output-dir ..\data\zivid\results\Results-Pipeline --speed 100 --conveyor-transform configs\ConveyorTransformV2.yml
python parcel_pipeline.py --input ..\data\zivid\raw\Test-Captures-SpeedTest-Standstill --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --output-dir ..\data\zivid\results\Results-Debug --debug
```

Writes `features.jsonl` and annotated images. Useful options: `--debug` (every Zivid barcode result plus
`*_candidates.jpg/.json`), `--workers N`, `--image-every N`, `--no-images`, `--timings FILE.json`,
`--catalog FILE.json` (match into a catalog as frames are analysed).

### 4.1 YOLO model instead of (or with) the Zivid API and 3D stages

The trained YOLOv8-OBB model from `../model_training/models/batch16-best.pt` finds **barcode, label and parcel**
boxes in the 2D image. It does not decode barcodes. Install the optional packages once (CUDA 12.8 build of torch;
Ultralytics without its dependencies so it does not replace `opencv-contrib-python`):

```
python -m pip install -r requirements-yolo.txt
python -m pip install --no-deps ultralytics==8.4.115
```

```
python parcel_pipeline.py --input ..\data\zivid\raw\Test-Captures-SpeedTest-Standstill --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --output-dir ..\data\zivid\results\Results-YOLO --parcel-detector yolo --label-detector yolo --barcode-detector yolo-guided
python parcel_catalog.py --dataset Standstill --barcode-detector yolo-guided
```

| Option (`parcel_pipeline.py` and `parcel_catalog.py`) | Effect |
|---|---|
| `--parcel-detector 3d\|yolo` | `3d` (default): parcels from the height map. `yolo`: one parcel per YOLO parcel box (splits touching parcels), still measured in 3D. |
| `--label-detector heuristic\|yolo` | `heuristic` (default): label edges / paper growth / text blocks. `yolo`: YOLO label boxes; codes join the box they lie in. |
| `--barcode-detector api\|yolo\|yolo-guided` | `api` (default): Zivid barcode API. `yolo`: YOLO boxes only (located, not decoded). `yolo-guided`: the API decodes only candidates inside YOLO barcode boxes; every box gets a status `decoded`, `sdk_candidate_not_decoded` or `missed_by_sdk`. |
| `--yolo-weights FILE` | Other weights (default `../model_training/models/batch16-best.pt`). |
| `--yolo-confidence X`, `--yolo-guided-confidence X` | Box thresholds (default 0.30; barcode boxes for `yolo-guided` 0.2). |
| `--yolo-iou X`, `--yolo-imgsz N`, `--yolo-device cpu\|0` | NMS IoU (0.5), inference size (1280), device (CUDA if available). |

The default 3D + heuristic + Zivid API pipeline is unchanged. The optional batch 16 YOLO
checkpoint has been retrained, and YOLO box confidence now defaults to 0.30 instead of
0.35; results from YOLO modes can therefore differ. Guided barcode detection still uses
the Zivid API to decode. With a YOLO option, each `features.jsonl` record gets a `detectors`
entry (methods, weights SHA-256, thresholds, inference time, guided counts) and barcodes/labels get
`yolo_confidence` / `guided_status`. `label_features.py` keeps the Zivid API only.

### 4.2 Report figures of every pipeline step

```
python parcel_pipeline.py --input ..\data\zivid\raw\Test-Captures-SpeedTest-Standstill --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --output-dir ..\data\zivid\results\Results-Report --no-images --report-figures ..\data\zivid\results\Report-Figures\Standstill
python parcel_catalog.py --dataset Overlap --report-figures ..\data\zivid\results\Report-Figures\Overlap --report-every 50
```

For frame 1 and then every `--report-every N`th frame, `DIR/<frame>/` gets `01_input.png` … `11_final.png`
(input, belt plane, height map, colour correction when `--speed` is used, parcel segmentation, barcodes, barcode
outlines, labels, label-to-parcel, 3D top view, result) and a captioned `panel.png` + `panel.pdf`. Works with
every detector option; needs matplotlib from `requirements-yolo.txt`.

### 4.3 Offline workflow inspector (separate from cataloging)

Inspect one saved frame without invoking catalog writers, resetting results or changing a production catalog:

```
python inspect_pipeline.py --input ..\data\zivid\raw\MyCapture.zdf --empty-conveyor ..\data\zivid\raw\MyEmptyBelt --workflow labels
python inspect_pipeline.py --input ..\data\zivid\raw\MyCapture.zdf --empty-conveyor ..\data\zivid\raw\MyEmptyBelt --workflow parcels --workflow labels --workflow assembly
python inspect_pipeline.py --input ..\data\zivid\raw\MyCapture.zdf --empty-conveyor ..\data\zivid\raw\MyEmptyBelt --features ..\data\zivid\results\Results-Catalog\Standstill\features.jsonl --catalog-settings ..\data\zivid\results\Results-Catalog\Standstill\parcel_catalog.json --workflow matching
```

The inspector is an explicit offline command: it reuses the analyzer and matching logic but stores replay state only
in memory. It does not call the production catalog workflow, open a camera, write features/catalogs, or delete results.
Every invocation creates a new, collision-resistant report folder under the ignored
`../data/zivid/inspection/`; existing reports are never overwritten. The default workflow is `all`; `--workflow`
can be repeated to select `calibration`, `color`, `parcels`, `barcodes`, `labels`, `assembly` or `matching`.
Selected workflows may run prerequisite computations, but only selected evidence is saved. The report contains
individual stage images, workflow panels and `evidence.json` with statuses, settings and decision details.
For matching, `--features` must contain ordered records through the selected frame. The inspector replays those
records into a fresh in-memory catalog; `--catalog-settings` optionally reads comparison settings from a catalog
file, but never loads or changes that file's package state. It compares the saved target record with the new frame
analysis before linking IDs; mismatches are reported, not linked. Missing history/settings limit historical
fidelity and are identified in the report.

The report covers saved-frame analysis and re-identification only. It does not inspect the greyscale acquisition
trigger; those monitoring frames are not retained by the capture workflow. Run offline, not concurrently with
production cataloging on the same machine, to avoid resource contention. The Zivid SDK's internal barcode detector
steps are opaque; the report explains the SDK results and the pipeline's subsequent decisions.

## 5. Greyscale-triggered continuous capture

```
python continuous_catalog.py
python continuous_catalog.py --settings configs\Fast-Optimized-Defaults.yml --greyscale-settings configs\Grey-Scale-Fast-Capture.yml --background ..\data\zivid\raw\Test-Captures-EmptyConveyor-Greyscale --interval 0.5 --save-workers 8 --trigger-fraction 0.05 --trigger-frames 2 --output-dir ..\data\zivid\raw\Results-Live
```

These are equivalent; use **one** in an interactive Windows terminal. Files are saved in the ignored
`../data/zivid/raw/Results-Live` (the full path is printed at startup). No barcode analysis, catalog matching or
overview generation runs during capture. Saved-dataset workflows in sections 1-4 are unchanged.

1. Start the script. It connects, loads settings and the background, then waits without capturing.
2. Press **Enter** to start unsaved greyscale 2D monitoring. The terminal shows the live share of the image that
   differs from the background. When it stays above `--trigger-fraction` (5%) for `--trigger-frames` (2) frames in a
   row, capture switches automatically to combined RGB/3D using `Fast-Optimized-Defaults.yml`.
3. Every combined capture is saved as a matching **PNG/ZDF pair**. Recording continues across empty gaps.
4. Press **Enter** to stop acquisition. An in-progress capture finishes; accepted saves drain.
5. Wait for the next **Ready** prompt, then press a **fresh Enter** to start greyscale monitoring again.
   Enter pressed during draining does not rearm the camera. Enter during greyscale monitoring cancels it.

**Ctrl+C** exits and drains accepted saves (exit 130); an interrupted acquisition may be incomplete.
Disk/capture errors stop the script (exit 1), with accepted work drained where possible.
This script does **not** control or stop the conveyor.

The background must match the camera placement, lighting and greyscale settings. A folder uses its newest PNG.
To record a replacement with an empty belt:

```
python capture_sequence.py --count 1 --settings configs\Grey-Scale-Fast-Capture.yml --output-dir ..\data\zivid\raw\Test-Captures-EmptyConveyor-Greyscale
```

| Option | Effect |
|---|---|
| `--settings FILE` | Combined RGB/3D settings; default `configs/Fast-Optimized-Defaults.yml`. `--auto-settings` uses Capture Assistant instead. |
| `--greyscale-settings FILE` | Greyscale Settings2D file; default `configs/Grey-Scale-Fast-Capture.yml`. |
| `--background FILE_OR_FOLDER` | Empty-belt PNG or folder; default `../data/zivid/raw/Test-Captures-EmptyConveyor-Greyscale`. |
| `--interval S` | Target seconds between combined capture starts; default 0.5. Work time counts toward the interval; 0 captures back-to-back. |
| `--save-workers N` | Parallel PNG/ZDF saver threads, 1-16; default 8. |
| `--trigger-fraction F` | Share of the image (0-1) that must differ from the background; default 0.05 = 5%. Raise it if the empty belt triggers, lower it if small parcels are missed. |
| `--trigger-frames N` | Consecutive greyscale frames above the fraction before recording starts; default 2. Ignores single noisy frames. |
| `--count N` | Combined captures per triggered run before draining and returning to Ready; default 0 = until Enter. No automatic duration limit. |
| `--output-dir FOLDER` | Default `../data/zivid/raw/Results-Live`. Unique run IDs prevent overwriting earlier runs. |
| `--ip ADDRESS` | Camera address; default 172.28.60.5. |

There is **no pending-save limit or backpressure**. Background saving necessarily buffers unfinished frames.
Warnings start at **40 unfinished frames**, then 45, 50 and each additional five; **50 is not a stop threshold**.
Warnings reset when the backlog drops below 40. Around 50 unfinished frames may retain **12 GB of GPU memory**;
other processing also needs memory. If saving falls behind, acquisition continues and can exhaust memory or leave
a long drain period. Add workers only if measurement shows that helps; all workers share the same disk.

The target is approximately **0.5 seconds between starts for at least 30 seconds**, not a guaranteed hardware rate.
Existing captures average about 118 MiB per pair: budget **237 MiB/s** and **7 GiB for 30 seconds / 60 pairs**.
The terminal reports acquired/saved totals, mean/max start interval, overruns, peak unfinished saves and drain time.
Verify these with a real 30-second flow; eight workers do not guarantee sufficient disk/SDK/PNG throughput.
Point-cloud processing still completes before the next acquisition, as in the shared capture script.

Each filename contains a run ID and six-digit sequence number. The **ZDF embeds its own capture timestamp**
including fractional seconds; this was verified on saved frames, not inferred from file modification time.
Read it with the installed SDK (replace the example path with a saved file):

```python
from pathlib import Path
import zivid

path = Path(r"..\data\zivid\raw\Results-Live\RUN_ID_000001.zdf")
with zivid.Application():
    with zivid.Frame(path) as frame:
        sequence = int(path.stem.rsplit("_", 1)[1])
        print(path.name, f"seq{sequence}", frame.info.time_stamp.isoformat(timespec="milliseconds"))
```

The SDK returns a timezone-naive datetime; do not assume UTC. The embedded 2D image also exposes
`frame.frame_2d().info.time_stamp`. No redundant companion timestamp file is written.

After capture, build the catalog separately. This needs a **3D empty-belt ZDF**, not the greyscale trigger PNG:

```
python parcel_catalog.py --input ..\data\zivid\raw\Results-Live --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --output-dir ..\data\zivid\results\Results-Live-Report --reset
```

Re-record that RGB/3D reference if the camera moved. For moving-belt colour correction, use a configured dataset
or the offline pipeline's `--speed`/`--conveyor-transform` options (section 4).

The old continuous runner's `--empty-conveyor`, `--workers`, `--queue-size`, `--save-frames`/`--no-save-frames`,
`--speed` and `--conveyor-transform` options are removed. Live features, catalogs and annotated images are no longer
produced. Other capture entry points default to `configs/Fast-Optimized-Defaults.yml`, the baseline for all captures.
Their default capture output is now `../data/zivid/raw/Test-Captures1`.
The catalog's non-manifest default output is `../data/zivid/results/Results-Catalog`.

## 6. Tools

```
python label_features.py ..\data\zivid\raw\Test-Captures-SpeedTest-Standstill --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --debug-dir ..\data\zivid\results\label-debug
python highest_point.py ..\data\zivid\raw\Test-Captures-VolumeData --image-dir ..\data\zivid\results\highest-point-images
python compare_detectors.py --input ..\data\zivid\raw\Test-Captures-SpeedTest-Standstill --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB
```

- `label_features.py`: labels and barcodes only, with debug images.
- `highest_point.py`: the highest point (smallest camera Z) per frame.
- `compare_detectors.py`: Zivid API vs. YOLO on the same frames (needs section 4.1's packages). Each frame is
  analysed with the presets `api`, `yolo-guided`, `yolo-barcodes` and `yolo-all` (`--presets` to choose) after one
  untimed warm-up. Output in `../data/zivid/results/Detector-Comparison/<date_time>/` (or `--output-dir`):
  `<preset>/features.jsonl`, `compare_<frame>.jpg` (API results and YOLO boxes) and `summary.csv` (counts,
  expected barcodes found/missed from `../data/zivid/fixtures/expected-barcodes.json`, guided statuses, YOLO and
  barcode-scan time).

## 7. Camera settings experiment

Use [the camera experiment guide](experiments/camera_settings/README.md) to compare the current colour settings with
one step up/down in aperture, gain and exposure using `capture_sequence.py`. The folder contains seven complete
settings files, commands for **3 standstill + 30 moving frames at 0.2 m/s** per case, a final baseline repeat,
and a results worksheet. After capturing, `evaluate_settings.py` measures every frame and fills the worksheet:

```
..\.venv\Scripts\python.exe experiments\camera_settings\evaluate_settings.py --rating-sheets
```

Captures, evaluation output and completed worksheets stay in ignored
`../data/zivid/experiments/camera_settings/`; 3D settings are unchanged.

## 8. Tests

```
..\.venv\Scripts\python.exe -m pytest unit_test -q
```

Known failures: the end-to-end test needs a real baseline capture in
`../data/zivid/fixtures/Standstill-Capture-Baseline` and fails when it is absent.

README command checks do not require private captures to exist in a fresh clone;
maintained configuration paths must exist. Actual analysis requires the separately
supplied datasets and matching empty-belt recordings.
Licensed real-capture checks also load expected barcode values from the ignored
`../data/zivid/fixtures/expected-barcodes.json`; no real tracking numbers are
included in committed tests.
