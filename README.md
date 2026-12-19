# Reidentification of Parcels

Shared repository for the bachelor project on re-identifying parcels in a
CEP bulk flow. Each part of the project lives in its own module folder so the
team can develop them independently.

## Label Up Test 2

See the [replay guide](README-LABEL-UP-TEST2.md) for the input file,
run command and reference result.

## Test 12 with Live-Flow passage tracking

Run from the repository root with the original Live-Flow captures and the
[Zivid and YOLO environment](zivid_detection/README.md).

~~~sh
python zivid_detection/parcel_catalog.py --dataset Live-Flow --parcel-detector yolo --label-detector yolo --barcode-detector hybrid --timings
~~~

Live-Flow uses the original dimension and volume measurements, 90° matching
and Test 12 thresholds. The tracker uses measured conveyor-plane centers and
the November 27 calibration in [datasets.json](zivid_detection/datasets.json).
Its minimum lap rule replaces the fixed timestamp gate. Other datasets retain
their existing defaults. Each run rebuilds only its own output directory
under `data/zivid/results/Test12-Tracking/Live-Flow/`.
Temporal workflows finish the entire ordered replay before assigning IDs.
Completed passages use median physical and associated-label measurements;
each completed passage is compared with all earlier passages of every ID and the
best passage score counts (barcode rule per passage pair). Joint assignment forbids
overlapping passages sharing an ID but permits eligible nonoverlapping returns.
The catalog saves passage aggregates, intervals and final decisions for every
sighting. The pairwise CSV scores raw appearance independently of assignment.
Per-frame height is the median and is also used to scale the footprint dimensions.
Replaying saved features does not remeasure any dimensions.

| Module | Contents |
| --- | --- |
| [model_training](model_training/README.md) | YOLO OBB training, annotation, validation, testing, detection, and Python/MATLAB analysis. |
| [zivid_detection](zivid_detection/README.md) | Zivid 3D capture, parcel features, barcode detection and catalog matching. |
| [zxing_decode](zxing_decode/README.md) | Standalone evaluation of saved YOLO barcode boxes with ZXing and the Zivid API. |
| [features](features/) | The report's original preprocessing and feature implementations, used by `zivid_detection`. |
| [legacy](legacy/README.md) | Original outline experiment kept for reference. |
| [examples](examples/README.md) | Standalone samples and reference code pieces. |

Each module has its own README with setup instructions, commands and tests.
Run a module's commands from inside its folder. New modules get their own
top-level folder and a row in the table above.

Final-system offline diagnostics use Live-Flow by default (independent
recording runs, YOLO parcels/labels and hybrid Zivid decoding). From
`zivid_detection`, replay saved features with
`python final_system_test.py --features ..\data\zivid\results\Final-Features\features.jsonl --mode baseline`.
For calibrated timestamp matching across the back-to-back Live-Flow recordings, use
`python final_system_test.py --features ..\data\zivid\results\Final-Features\features.jsonl --mode both --calibration ..\data\zivid\calibration\temporal.json --join-recordings`.
Raw Live-Flow analysis uses 200 mm/s and the EmptyConveyor-RGB empty belt.
Fresh reports go under ignored `data/zivid/results/Final-System/`.
Add `--overviews` for package contact sheets or `--catalog-settings FILE` to
replay with edited comparison weights without changing the saved features.
Label position uses parcel-relative fractions and a normalized-distance
default tolerance of 0.0972 (3 × the measured standard deviation); see
[pipeline details](zivid_detection/PIPELINE_README.md).
See the module README for calibration and evaluation; unlabelled replay does
not measure identification accuracy.

To inspect saved-frame pipeline steps without running or changing the catalog,
use `python inspect_pipeline.py --input ..\data\zivid\raw\MyCapture.zdf --empty-conveyor ..\data\zivid\raw\MyEmptyBelt --workflow labels`
from `zivid_detection`. The inspector writes a separate report under the ignored
`data/zivid/inspection/`; see the module README for workflow selection and
matching-replay details.

## Repository layout

```
model_training/     training module (models/ holds the published checkpoints)
zivid_detection/    detection module (code, configs, tests, docs)
examples/           standalone samples, not used by the modules
features/           feature extraction modules used by zivid_detection
legacy/             unused features and prototypes (not run, not tested)
zxing_decode/       standalone barcode comparison
data/               local only, ignored by Git (datasets, captures, reports, results)
```

## Data policy

Datasets, recordings, annotations, generated results, report exports, license
files and secrets are never committed; keep them under the ignored `data/`
folder and share them separately. The pretrained, batch 16 and batch 24 model
weights are the exception and are included in `model_training/models/`.
Notebooks are committed without saved outputs.

The batch 16 and 24 report summaries and their original figures are stored
locally under `data/reports/parent-upstream-20261206/`; they are not included
in a fresh clone.

Parent main through `0ba66d9` is integrated. Its updated report assets are local
under `data/reports/parent-upstream-20261214/`. The updated MATLAB live scripts
in `rapport_analyse/` retain source without saved outputs; MATLAB execution
requires the local report exports. Prototype median-volume and strict
barcode-conflict changes do not change the production catalog's defaults.

## Environments

Each module uses its own virtual environment, created from that module's
requirements files; see the module READMEs. Virtual environments are
machine-specific and are not committed.

Before pushing, run the module test suites and check the staged files:

```powershell
python model_training\scripts\check_repository.py
git diff --cached --stat
```
