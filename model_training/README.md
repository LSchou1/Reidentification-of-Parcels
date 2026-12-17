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

The importer defaults to `data/` at the repository root and verifies each copy.
Use `--to` to choose another asset root. Existing files with different contents are protected.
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

## Report results and bundled models

Open [the report analysis](docs/analysis.md) for the final batch 16 and batch 24
training curves and batch 16 validation and test metrics. The aggregate results
and original figures are local under
`../data/reports/parent-upstream-20261206/`; they are not committed. The
output-free MATLAB scripts read those local report files.

`obb.yaml` selects batch 16 for a fresh clone. Use `configs/batch24.yaml` to
choose batch 24, or use `--weights` to override the checkpoint.

```sh
python obb.py predict --source /path/to/images
python obb.py predict --config configs/batch24.yaml --source /path/to/images
```

Prediction defaults to confidence 0.30 for batch 16 and 0.35 for batch 24. It saves images and OBB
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
scripts/                   Local asset import and Git privacy check
models/                    Published pretrained and batch 16/24 checkpoints
```

Local images, annotations and outputs live in the repository root’s `data/` folder.
The full batch 16 and 24 runs, if supplied, belong under `data/output/obb/final/`.
The local report data and original figures are under
`data/reports/parent-upstream-20261206/`; the MATLAB source scripts are in
`../rapport_analyse/`.

Run `python scripts/check_repository.py` to check the Git index for private assets.
