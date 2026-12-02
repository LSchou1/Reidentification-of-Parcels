# Bachelor detection

Detect parcels, whole labels (shipping labels and test stickers) and barcodes. Measure a pretrained baseline,
then train on your annotated data and compare the results.

## Three data folders

```text
data/
  raw/                         Original photographs, organised by batch
  annotated/                   Pictures with reference boxes and coordinate JSON
  output/                      Galleries, checkpoints, fixed split record and analysis
tmp/                           Disposable caches, scratch work and retired copies
```

The current 100-image batch is `next_batch`. The earlier 23-photo collection is
`real_photos`; it is now annotated for all three classes too (31 parcel boxes,
27 barcode boxes and 18 label boxes). Earlier reports, retired projects and
annotation history are in `tmp/archive/`.

For the current batch:

- Originals: `data/raw/next_batch/`
- Pictures with reference boxes: directly in `data/annotated/next_batch/`
- The only coordinate file: `data/annotated/next_batch/annotations.json`
- Annotation gallery: `tmp/next_batch/annotation_review/index.html`
- Generated training datasets: `tmp/next_batch/datasets/`
- Training and analysis results: `data/output/next_batch/experiments/`

Each annotated batch contains only photos and one `annotations.json` file.
The pictures here show your reference boxes; the JSON holds their pixel coordinates
and physical group IDs. Training always reads clean images from `raw/` and boxes
from the JSON. It never reads the pictures with drawn boxes.
The code generates YOLO `.txt` files under `tmp/<batch>/` when splitting.

## Run the workflow

Run commands from this `bachelor-detection` folder with its existing `.venv`.
Choose batches, active classes and training settings in [`workflow.yaml`](workflow.yaml).
See [the workflow guide](docs/simple_workflow.md) for grouping and evaluation.

```yaml
batches: [next_batch, real_photos] # Folder names inside data/raw/; ONE model
classes: [barcode, label, parcel]
```

For several batches, use e.g. `batches: [next_batch, batch_02]`. Leave `{batch}`
in the four path settings; the code fills it in for each selected batch.
Training uses **one shared model for all selected batches**. The code joins their
training images, validation images and test images separately, preserving each
batch's frozen split. It saves one comparison and model in `data/output/combined/`.
With one batch selected, its existing output location is kept.
Preparation, whole-batch inspection and the annotation gallery still run per batch.
Select all the older and newer batches you want the shared model to learn from;
change `run_name` when changing that selection. This trains once on the combined
training data, starting from the configured pretrained weights.

```sh
# Show the current paths and dataset status.
.venv/bin/python workflow.py status

# Annotated batch: find all configured classes and open analysis before splitting.
.venv/bin/python workflow.py inspect --confidence 0.05

# NEW batches only: copy raw photos, then ask the assistant to annotate them.
.venv/bin/python workflow.py prepare

# After annotation: split images (parcel IDs are only required in grouped mode).
.venv/bin/python workflow.py split
.venv/bin/python workflow.py baseline
.venv/bin/python workflow.py train --dry-run
.venv/bin/python workflow.py train
.venv/bin/python workflow.py validate
.venv/bin/python workflow.py test
```

**The current batch is already prepared and annotated.** Its final annotations
contain 485 parcels, 123 barcodes and 144 labels, including dimension/weight test stickers. Run `inspect` now to get
the pictures and per-class analysis in `data/output/next_batch/inference/index.html`.
This is exploratory inference on the whole batch, not a held-out test. It uses
`classes` from `workflow.yaml`, never trains, and does not change the later
validation threshold. Predictions are cached, so a new inspection confidence
can be analysed without running the models again. The 0.05 value is a low
inspection threshold, not a recommendation for the final model.
For training, run `split`; do not run `prepare` again. The current configuration
uses `split_mode: exploratory`, so you can experiment with the current images.
The same parcels and neighbouring frames may occur in train/val/test. Exact
duplicate pixels stay together. Reports identify this as performance on familiar
parcels, not generalisation to new physical parcels. Your group IDs stay intact.
The split is fixed and reused across training runs; change `run_name` for a new
experiment. Exploratory checkpoints and reports use a separate `exploratory/` folder.

For later evaluation on new physical parcels, set `split_mode: grouped`.
Keep every view of the same physical parcel in one group, including appearances
in different recordings. Use `parcel_A|parcel_B` when a frame shows both. At least
three independent groups are needed for train/validation/test. If these frames
all connect through reused parcels, collect independent parcels for validation
and testing instead of splitting related frames across those sets.

`classes: [barcode, label, parcel]` enables all three classes. Removing a class
filters a generated dataset without deleting its master annotations. Validation
selects checkpoints and confidence thresholds. Test data stays held back until
those choices are frozen. Reports include IoU, confusion matrices, precision,
recall, F1, AP/mAP, CSV/JSON and a before/after comparison. No accuracy is calculated.

Open `data/output/combined/index.html` for shared model experiment links, or
`data/output/next_batch/index.html` for the completed single-batch experiment.
The annotation editor is in `tmp/next_batch/annotation_review/index.html`.
`tmp/` contains disposable generated files. The fixed split record stays with
the permanent results so training copies can be rebuilt after deleting `tmp/`.

## Review annotations

Open `tmp/next_batch/annotation_review/index.html` in a browser. Select,
move, resize, add or delete boxes, then export the JSON and ask the assistant to
import it. Browser drafts do not update the YOLO files automatically.
Regenerate the current gallery and coordinate exports with:

```sh
.venv/bin/python -m src.export_annotation_gallery
```

## Simple bachelor example

Start with [`src/simple_ml_example.py`](src/simple_ml_example.py) and its
[short guide](docs/simple_ml_example.md). It shows one readable class for loading
an image, finding objects and drawing boxes, plus explicit training/evaluation steps.

## Code

- `workflow.py`: commands in workflow order.
- `workflow.yaml`: the settings you normally change.
- `src/workflow_data.py`: JSON coordinates, grouping and reproducible splits.
- `src/workflow_models.py`: model inference.
- `src/workflow_reports.py`: analysis and model comparison.

Optional old notebooks and Docker setup have been moved to `tmp/optional/`.
They are not required for this local project and can be removed.

Lower-level commands are documented in [training_evaluation.md](docs/training_evaluation.md).

## Environment and checks

The local environment uses Python 3.12. For a fresh macOS environment:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Model files are in `models/`; `workflow.yaml` names the weights to use. The
workflow checks local weights and does not download them automatically.

```sh
.venv/bin/python -m pytest -q
```

Photos, annotations, experiment outputs and recovery archives are ignored by Git.
Keep a separate backup of your data.
