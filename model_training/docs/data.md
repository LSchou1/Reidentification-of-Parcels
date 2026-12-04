# Private assets and data format

Only the three explicitly published checkpoints under `models/` are shipped in Git.
Datasets, annotations, other checkpoints, ZIP bundles and generated reports stay local. Get the private assets separately from the project owner. Existing owners
can keep their asset folders where they are and pass `--data-root PATH`.
Model weights are included in the module; the private asset folder does not need
a `models/` directory. Paths below are relative to that asset root (by default the
`model_training/` root):

```text
data/raw/<batch>/<image>.png
data/annotated/<batch>/obb/annotations.json
data/output/obb/datasets/<dataset_name>/
data/output/obb/<run_name>/training/weights/best.pt
data/output/obb/<run_name>/training/results.csv
data/output/obb/<run_name>/val/analysis.json
```

The report uses `Single_label_up`, `Single_label_down` and `Overlap`, with the
frozen dataset `three_batches_recording_v1`. Preserve its `data.yaml`, `split.json`,
`manifest.json`, `images/` and `labels/` together. **Do not rebuild or edit this split
just to move to a new computer.** The loader resolves paths at runtime without
changing the frozen files or the model/dataset hashes in validation reports.
New datasets store portable batch identities rather than source-machine paths.

For report reproduction, keep each experiment's complete directory, including
`training/args.yaml`, `training/results.csv`, `training/matlab_training_map.csv`,
weights and `val/` / `test/` reports. Do not mix reports from different checkpoints.
The local importer optionally copies the complete `data/output/obb/` directory.

For a new dataset, images are PNG/JPG/JPEG. JSON keys are relative image paths:

```json
{
  "capture_01_000001.png": {
    "width": 100,
    "height": 80,
    "reviewed": true,
    "barcode": [],
    "label": [],
    "parcel": [[10, 10, 90, 10, 90, 70, 10, 70]]
  }
}
```

Each box is four ordered corners in original-image pixels. Annotations must cover
exactly the images in the batch; every image must be reviewed. Empty class lists
are valid. Keep originals clean. Annotation previews are never training inputs.
With `split_by_recording: true`, names must end in `_<frame number>` and each batch
needs at least three recordings. Frames from the same recording stay together;
the same physical parcel can still occur across different recordings. The held-out
test therefore measures new recordings, not necessarily unseen physical parcels.

`python obb.py check` validates annotations and checks the frozen manifest if
present. The split fails on invalid boxes or missing review. The training stage
also requires every enabled class to occur in its training partition.

`.gitignore` and `scripts/check_repository.py` keep assets out of normal commits.
Never force-add private assets. Before pushing, inspect the staged diff and run
the check after staging. Back up private assets separately; a source branch is
not a backup of the dataset.
