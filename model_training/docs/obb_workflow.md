# OBB workflow

Use `python obb.py --help`. Commands accept `--config FILE`, `--data-root FOLDER`,
`--run-name NAME` and `--device auto|cpu|mps|0`. Relative asset paths in YAML are
relative to the module root, not to the data root or config file.
`--data-root` only changes private data and default experiment-output locations. The default config is `model_training/obb.yaml`; the default data root is the repository root.

## Annotation review

`python obb.py gallery` builds browser editors for the selected batches under
`tmp/obb_review/<batch>/index.html`. The editor reads
`data/annotated/<batch>/obb/annotations.json`; the data format is in [data.md](data.md).
Move, resize, rotate, add or delete boxes. Mark every image reviewed and export
JSON. Browser drafts are not the master annotations: save the exported JSON as
that batch's `obb/annotations.json`, keeping a separate backup of previous edits.
Rerun `check` and create a **new dataset name** when annotations change.

## Split and training

1. `python obb.py check` validates the private assets.
2. `python obb.py split` creates an immutable dataset, split record and file manifest.
3. `python obb.py train --run-name NEW_NAME` trains, validates and then tests.

The configured `weights` is the initialization checkpoint; `training/weights/best.pt`
is the trained model used for evaluation. Ultralytics selects its best checkpoint
using validation mAP50–95. Training exports the per-epoch validation scores to
`training/matlab_training_map.csv`; the complete losses remain in `results.csv`.
Split seed and training seed are explicitly separate. `workers: 0` is the portable
starting point. Batch size is the number of images per optimization step, not the
number of batches. Existing experiment directories cannot be overwritten.

Validation scores predictions at a confidence grid and polygon-IoU thresholds
0.50, 0.75 and 0.95. `train` chooses the confidence maximizing pooled F1 at the
configured primary IoU, normally 0.50. Test reuses the saved threshold and checks
that model and dataset hashes match the validation report.

The recording-based split keeps each recording in one partition, with every batch
represented. Counts can differ from 70/15/15 because whole groups are assigned.
Do not choose model settings or confidence using test results.

## Interrupted runs

If training finished but evaluation did not:

```sh
python obb.py validate --config configs/batch16.yaml --select-confidence
python obb.py test --config configs/batch16.yaml
```

Only run a stage when its output directory does not already exist. Preserve a
partial report by moving that directory outside the experiment before retrying;
do not remove successful historical reports. Plain `validate` uses the configured
confidence (or `--confidence`); it does not select a threshold unless requested.

## Outputs and interpretation

- `val/` and `test/`: HTML reference/prediction galleries, confusion matrix,
  per-class/per-batch counts, precision, recall and F1 in `analysis.json`.
- `val/threshold_grid.csv`: the full confidence/IoU analysis, plus PNG/PDF curves.
- `test/test_iou_scores.csv`: test scores at fixed confidence for the three IoUs.
- `training/results.csv`: training/validation losses and Ultralytics validation mAP.
- `analysis/`: regenerated mAP and box/classification loss plots and best-epoch table.

The custom reports use **exact polygon IoU**. Ultralytics OBB mAP uses its own OBB
matching metric (ProbIoU). These are different evaluations; do not present custom
F1 as the F1 belonging to a particular point on the Ultralytics mAP curve.

`compare --against RUN` compares completed **test** reports with the same frozen
dataset, classes and primary IoU. `analyze --against RUN` compares **validation
training curves** and identifies the best validation epoch; it does not run test.

Prediction accepts `--source IMAGE_OR_FOLDER` and optionally `--weights CHECKPOINT`.
It needs no manual annotations. Use trained three-class weights; the aerial-image
pretrained checkpoint is only useful as initialization for this task.

## Separate models, datasets and outputs

- Model paths in YAML (`weights`, `trained_weights`) are relative to `model_training/`.
- `--weights PATH` is relative to the shell working directory, or absolute. It is
  supported by train, predict, validate and test. Train uses it only for initialization.
- `--data-root PATH` locates private `data/` and default experiment outputs.
- `--dataset PATH` selects a frozen dataset directly for train/validate/test/check,
  or the destination for split. Validation/test use its frozen labels without
  requiring source annotation JSON. If source JSON is present, changed annotations
  are still rejected. Training retains its source-annotation consistency check.
- `--output PATH` selects the exact stage output for predict/validate/test. It must
  not already exist. For test, `--threshold-from PATH` selects the validation JSON;
  its model/dataset hashes must match. Without these flags the historical run layout
  is retained, including `val/analysis.json` as the default threshold source.
- Prediction without `--output` creates a fresh `predictions/<UTC timestamp>_<id>/`
  directory on every invocation, so earlier images and coordinate exports remain.

`python obb.py check --dataset /path/to/frozen/dataset` verifies the frozen file
manifest without reading the raw-image source directories.
