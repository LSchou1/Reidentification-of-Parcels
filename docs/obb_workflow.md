# Rotated boxes

The OBB workflow detects rotated rectangles for barcode, label and parcel.
The original straight-box workflow and its trained models remain separate.

## Review the draft pictures

Open `tmp/obb_review/Test-Captures-FastSpeed-MainData-PNG/index.html`.
Move, resize or rotate each box and mark each image reviewed. The current
angles are only partial estimates; many boxes still use straight placeholders.
Export the JSON and send it to Codex to put in the project. The gallery keeps
a browser draft, but export it as a backup. The annotated picture copies and
coordinates are in `data/annotated/Test-Captures-FastSpeed-MainData-PNG/obb/`.
The original photos are unchanged in `data/raw/`.

## Train and evaluate

The current `obb.yaml` selects Label up, Label down and Overlap for one model.
Each batch needs reviewed OBB annotations. Build the frozen split once, then
run training from the project folder.

```sh
.venv/bin/python obb.py split
.venv/bin/python obb.py train
```

`train` trains the model, selects confidence with `best.pt` on validation,
and runs the test with the saved thresholds. Set a new `run_name` in
`obb.yaml` for each new experiment. Open
`data/output/obb/<run_name>/test/index.html` for the scores, confusion matrix
and side-by-side images of the manual boxes and model predictions.
The pretrained OBB weights were trained on aerial images, so they need training
on our classes first. Training allows up to 30 epochs by default and can stop
earlier when validation stops improving.
After training, `training/matlab_training_map.csv` contains validation
mAP50 and mAP50–95 for each epoch. The MATLAB Live Script reads this file
for the selected run.

`validate --select-confidence` runs inference once per validation image for
the threshold analysis. It scores every confidence and IoU pair using those
predictions. The validation HTML shows an F1 heatmap, the best confidence at
each fixed IoU, and a CSV with precision, recall, F1, TP, FP and FN. The configured
IoU determines which row is used to choose confidence for test.
The files for MATLAB are in `data/output/obb/<run_name>/val/`.
`threshold_grid.csv` contains the heatmap data, and
`matlab_confidence_curve.csv` and `matlab_iou_curve.csv` contain the two
cross-sections through the maximum used in the Live Script.

To finish an interrupted evaluation after training, run
`.venv/bin/python obb.py validate --select-confidence` if validation is
missing, then `.venv/bin/python obb.py test`. Test reuses the confidence and
IoU from `val/analysis.json` for the same weights and dataset.
Move a partial report folder aside before rerunning that stage. Plain
`validate` uses the configured confidence or an explicit `--confidence`.

Validation and test use three rotated polygon IoU thresholds: 0.50, 0.75 and
0.95. Validation selects confidence at the primary `iou` from `obb.yaml`
(0.50 by default). The test report and `test_iou_scores.csv` show precision,
recall and F1 at all three IoUs using that one confidence. Class and batch
breakdowns and the confusion matrix use the primary IoU.
If an application needs
tightly cropped barcodes, validate crop usability by measuring how many
barcodes can be decoded at the required localization quality.

With `split_by_recording: true`, frames from the same recording stay together
and each batch is represented in train, validation and test. The image totals
can deviate from 70/15/15 because the split assigns whole recordings.
The test measures performance on held-out recordings. The same physical parcel
can recur in a different recording.

Reuse the same frozen test images and matching rules for a before/after
comparison. Use validation to choose the checkpoint and confidence threshold.
Use test to report the final results after the choices are fixed. A scored
baseline needs the same object classes and the same test set. Earlier scores
from other splits describe those earlier experiments.

The frozen dataset is in `data/output/obb/datasets/`. Reuse its dataset name
and skip `split` when running a new model on the same test images. If images,
annotations or classes change, select a new dataset name.

After testing two OBB runs on the same frozen dataset, set `run_name` to one
and run `.venv/bin/python obb.py compare --against OTHER_RUN` for a comparison.
Use `.venv/bin/python obb.py predict` to run the trained OBB model on one
selected batch. A model trained on our three classes is required for meaningful
parcel, label and barcode predictions.
