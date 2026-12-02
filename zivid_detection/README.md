# Zivid parcel pipeline: how to run it

The commands to use **right now**. Every `python …` line in this file is checked by
`unit_test/test_readme_commands.py`, so the tests fail if a command here no longer matches the scripts. How the
detection works is explained in [PIPELINE_README.md](PIPELINE_README.md).

Run everything from this folder with the project's virtual environment:

```
cd C:\LocalProject\Bachelor_Project\Zivid-V3
.venv\Scripts\Activate.ps1
cd zivid_detection
```

Requires the Zivid SDK 2.19 Python package and a Zivid license with barcode detection
(see [SDK and license setup](docs/barcode_api.md)). No license or dataset is included in Git.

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
produced. Other capture entry points still default to the missing `configs/Standstill-Defaults.yml`; pass their settings explicitly.
Their default capture output is now `../data/zivid/raw/Test-Captures1`.
The catalog's non-manifest default output is `../data/zivid/results/Results-Catalog`.

## 6. Tools

```
python label_features.py ..\data\zivid\raw\Test-Captures-SpeedTest-Standstill --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --debug-dir ..\data\zivid\results\label-debug
python highest_point.py ..\data\zivid\raw\Test-Captures-VolumeData --image-dir ..\data\zivid\results\highest-point-images
```

- `label_features.py`: labels and barcodes only, with debug images.
- `highest_point.py`: the highest point (smallest camera Z) per frame.

## 7. Camera settings experiment

Use [the camera experiment guide](experiments/camera_settings/README.md) to compare the current colour settings with
one step up/down in aperture, gain and exposure using `capture_sequence.py`. The folder contains seven complete
settings files, commands for **3 standstill + 30 moving frames at 0.2 m/s** per case, a final baseline repeat,
and a manual results worksheet. Captures and completed worksheets stay in ignored
`../data/zivid/experiments/camera_settings/`; 3D settings are unchanged.

## 8. Tests

```
..\.venv\Scripts\python.exe -m pytest unit_test -q
```

Pre-migration baseline: 133 passed and five failures, including missing standstill
settings, a default-settings path expectation, two experiment interval expectations
(the scripts use 0.2 s but tests expect 0.5 s), and the missing real baseline capture.
The migrated default-settings expectation now uses `configs/`; no replacement
calibration or real fixture is supplied. Real baseline captures belong in
`../data/zivid/fixtures/Standstill-Capture-Baseline`.
Post-migration validation: 135 passed and four remaining pre-existing failures
(missing standstill settings, the two interval expectations, and the missing real baseline).

README command checks do not require private captures to exist in a fresh clone;
maintained configuration paths must exist. Actual analysis requires the separately
supplied datasets and matching empty-belt recordings.
Licensed real-capture checks also load expected barcode values from the ignored
`../data/zivid/fixtures/expected-barcodes.json`; no real tracking numbers are
included in committed tests.
See [portable environment setup](../README.md) to recreate the ignored root `.venv`.
