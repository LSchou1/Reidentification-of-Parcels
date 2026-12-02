# Parcel, label and barcode detection with YOLO OBB

Ny i koden? Se [den danske læseguide](docs/code_guide.md) for filernes ansvar, træningsforløbet og centrale begreber.

This project trains and evaluates **YOLOv8s-OBB** oriented bounding boxes for
`barcode`, `label` and `parcel`. One command-line workflow covers annotation
review, a frozen train/validation/test split, training, confidence selection,
testing, prediction and report figures.

**The repository includes all three model checkpoints**: the original pretrained
YOLOv8s-OBB and the best models from batch 16 and batch 24. See [models](models/README.md).
Images, annotations, frozen datasets and experiment reports remain private.
After installation, a fresh clone can predict on your own images without training
or importing the private dataset:

```sh
python obb.py predict --config configs/batch16.yaml --source /path/to/images
python obb.py predict --config configs/batch24.yaml --source /path/to/images
```

Training and scored validation/test still require the separately supplied annotated
data described in [docs/data.md](docs/data.md).

## Install (Python 3.12)

```sh
git clone https://github.com/LSchou1/Reidentification-of-Parcels.git
cd Reidentification-of-Parcels/model_training
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and
`.venv\Scripts\Activate.ps1`; alternatively call `.venv\Scripts\python.exe`
directly for every `python` command. Run commands from the `model_training/` folder.
For NVIDIA CUDA, install the matching PyTorch 2.8.0 / torchvision 0.23.0 build
for your GPU before installing requirements. CPU and Apple MPS use the standard
installation above. `--device auto` selects CUDA, then MPS, then CPU;
`--device cpu`, `--device mps` or `--device 0` overrides it.

## Supply private assets

Copy a separately shared project asset folder using:

```sh
python scripts/import_assets.py --from /path/to/private/project --include-results
python obb.py check
```

The importer verifies copies and refuses to replace different existing files.
`--include-results` also imports existing frozen splits, checkpoints and reports;
omit it for a new experiment from raw photos and annotations. Nothing is downloaded
or uploaded. Alternatively use `--data-root /path/to/private/project` on every
`obb.py` command; the asset folder must contain `data/`. Models are resolved independently from this module.
Do not put private assets in `src/`, `docs/` or another tracked folder.

## Train a new experiment

Edit `obb.yaml`: batches, classes, dataset name and training settings. The default
is 50 epochs, batch 16 and patience 15. Use a smaller batch if GPU memory is limited.
Give each experiment a new `run_name`; existing results are never overwritten.

```sh
python obb.py check
python obb.py split
python obb.py train --run-name my_experiment
```

Run `split` **once** for a new dataset. Skip it when reusing an existing frozen
split. `train` trains, selects confidence on validation using `best.pt`, then tests
with that exact model and saved confidence. Read the report in
`data/output/obb/my_experiment/test/index.html`.
The split seed (42) and training seed (0) are separate settings. Device and library
versions can affect results; this is not a guarantee of identical scores on another GPU.

## Evaluate a bundled model on a frozen dataset

A complete frozen dataset contains images, YOLO labels, `data.yaml`, `split.json`
and `manifest.json`. Validation/test do not require the original annotation JSON
or a copy of the old training directory. Use a config whose batches/classes match
that dataset. The report dataset works with the batch 16 and 24 configs:

```sh
python obb.py validate --config configs/batch16.yaml --dataset /path/to/frozen/dataset --select-confidence --output /path/to/new/validation
python obb.py test --config configs/batch16.yaml --dataset /path/to/frozen/dataset --threshold-from /path/to/new/validation/analysis.json --output /path/to/new/test
```

The test checks the validation model/dataset hashes before scoring. A validation
report from batch 16 cannot be used to test batch 24. Existing output folders are
never overwritten. `--weights PATH` explicitly selects a checkpoint for prediction,
validation or test; during training it selects initialization only, and the newly
trained `best.pt` is used for automatic validation/test.

Model selection is: explicit `--weights`, then a local run's `best.pt`, then the
config's bundled `trained_weights`. Training and `predict --pretrained` use the
config's `weights`, resolved relative to this module. Absolute config paths are
also supported. `--data-root` never changes these configured model paths.

## Use the report experiments

`configs/batch16.yaml` and `configs/batch24.yaml` identify the existing report runs.
They preserve their epochs, batch and patience settings. To train a fresh repeat,
use `--run-name repeat_batch16` so the historical results remain untouched.

```sh
# Regenerate mAP, box loss and classification loss plots from existing CSV files.
python obb.py analyze --config configs/batch16.yaml --against obb_50epo_24batch

# Complete test evaluation only if that run's test/ folder does not already exist.
python obb.py test --config configs/batch16.yaml

# Compare completed test reports from the same frozen dataset.
python obb.py compare --config configs/batch16.yaml --against obb_50epo_24batch

# Predict without any manual annotations.
python obb.py predict --config configs/batch16.yaml --source /path/to/images
```

Prediction uses confidence 0.35 in the report configs. It saves images and OBB
coordinates under the run's `predictions/<timestamp>_<id>/` directory. You can
use `--output /path/to/new/output` to choose an explicit destination.
By default every prediction creates a timestamped subfolder, so repeating a command
keeps previous predictions intact.
Training uses pretrained `models/yolov8s-obb.pt`; prediction normally uses the
chosen run's trained `best.pt`, falling back to the bundled `trained_weights`
when that local experiment is absent. The original pretrained model has aerial classes
and cannot meaningfully detect our three classes before fine-tuning.

See [the workflow guide](docs/obb_workflow.md) for annotation editing, interrupted
runs and metrics, and [analysis](docs/analysis.md) for Python and MATLAB plots.

## Repository layout

```text
obb.py / obb.yaml           Main commands and default configuration
configs/                   Batch 16 and batch 24 report configurations
src/obb_*.py                Dataset, training, evaluation, gallery and curve analysis
src/obb_editor.js           Browser annotation editor
analysis/matlab/           MATLAB source; no saved figures or private data
scripts/                   Local asset import and Git privacy check
tests/                     Synthetic-data Python tests and JavaScript editor tests
data/                      Local images, annotations, frozen datasets and results
models/                    Published pretrained and batch 16/24 checkpoints
```

The original data/output layout is retained so existing reports and the external
MATLAB Live Script keep working. `tmp/`, `.venv/` and `exports/` are local and ignored.
Python dependencies are installed normally; no code is loaded from `tmp/`.

## Development and pre-push checks

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
node tests/test_obb_editor.js
python scripts/check_repository.py
git diff --cached --stat
```

Node.js 22 is only needed for editor tests. MATLAB is optional. The commands above use synthetic images and need no private dataset.
The repository checker also covers `zivid_detection/` and `examples/`, rejecting
recordings, generated assets, license files, secrets, and notebook saved outputs.
Published weights under each module's `models/` folder are permitted. Private
assets can live under the root's ignored `data/model_training/`; pass
`--data-root ../data/model_training` when using that location.
There is no active GitHub Actions workflow: the shared repository root is kept
to README and team module folders. Run these checks locally before pushing. Real-model smoke-test instructions
are in [docs/verification.md](docs/verification.md).

The source-only snapshot before cleanup is branch `backup/pre-cleanup-20261202`.
[Migration notes](docs/migration.md) explain the removed legacy code and preserved assets.
