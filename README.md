# Reidentification of Parcels

Shared repository for the bachelor project on re-identifying parcels in a
CEP bulk flow. Each part of the project lives in its own module folder so the
team can develop them independently.

| Module | Contents |
| --- | --- |
| [model_training](model_training/README.md) | YOLO OBB training, annotation, validation, testing, detection, and Python/MATLAB analysis. |
| [zivid_detection](zivid_detection/README.md) | Zivid 3D capture, parcel features, barcode detection and catalog matching. |
| [examples](examples/README.md) | Standalone samples and reference code pieces. |

Each module has its own README with setup instructions, commands and tests.
Run a module's commands from inside its folder. New modules get their own
top-level folder and a row in the table above.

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
data/               local only, ignored by Git (datasets, captures, results)
```

## Data policy

Datasets, recordings, annotations, generated results, license files and
secrets are never committed; keep them under the ignored `data/` folder and
share them separately. The pretrained, batch 16 and batch 24 model weights are
the exception and are included in `model_training/models/`. Notebooks are
committed without saved outputs.

## Environments

Each module uses its own virtual environment, created from that module's
requirements files; see the module READMEs. Virtual environments are
machine-specific and are not committed.

Before pushing, run the module test suites and check the staged files:

```powershell
python model_training\scripts\check_repository.py
git diff --cached --stat
```
