# Reidentification of Parcels

Fælles repository til bachelorprojektet. Hver del af projektet ligger i sin egen
mappe, så teamet kan arbejde og tilføje moduler uafhængigt af hinanden.

| Modul | Indhold |
| --- | --- |
| [model_training](model_training/README.md) | YOLO OBB-træning, annotering, validering, test, detektion samt Python- og MATLAB-analyse. |
| [zivid_detection](zivid_detection/README.md) | Zivid capture, parcel features, barcode detection and catalog matching. |
| [examples](examples/README.md) | Standalone samples and reference code pieces. |

Start med [installations- og kørselsvejledningen](model_training/README.md).
Kør modulets kommandoer fra `model_training/`.

De tre modelvægte (pretrained, batch 16 og batch 24) følger med i
`model_training/models/`. Billeder, annoteringer og øvrige træningsresultater
forbliver private og deles separat efter behov.
Nye teammoduler placeres i hver sin mappe i roden; fælles README opdateres med et link.

## Code, examples and private data

The modules remain independent; there is no automatic detection-to-training
adapter. `zivid_detection/configs/` contains maintained camera settings and
transforms. Recordings and their capture-specific settings remain under the
ignored `data/zivid/raw/`; generated reports belong under `data/zivid/results/`.
Camera experiment captures and completed worksheets live under
`data/zivid/experiments/camera_settings/`.

**Never commit datasets, derived annotations/features, generated reports,
vendor license files, secrets, or notebook saved outputs/attachments.**
Model weights are allowed when deliberately published; the upstream pretrained,
batch 16 and batch 24 checkpoints remain in `model_training/models/`.
Keep private assets in `data/`, not alongside tracked code. Nothing downloads or
uploads local datasets automatically.

## Portable environments (Windows PowerShell)

Do not copy or commit `.venv`: it contains machine-specific interpreter paths.
The existing root environment is retained locally for Zivid. Recreate it with
Python 3.13 and a matching native Zivid SDK 2.19 installation:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r zivid_detection\requirements-dev.txt
.venv\Scripts\Activate.ps1
Set-Location zivid_detection
python parcel_catalog.py --list-datasets
```

For the last command, activate the environment first or use
`..\.venv\Scripts\python.exe parcel_catalog.py --list-datasets`.
See [the Zivid run guide](zivid_detection/README.md) for capture and analysis,
and [license setup](zivid_detection/docs/barcode_api.md) for installing a
separately supplied license. No license is included.

From the repository root, create a **separate Python 3.12 environment** for
the upstream training module; keep its dependency versions unchanged:

```powershell
py -3.12 -m venv model_training\.venv
model_training\.venv\Scripts\python.exe -m pip install -r model_training\requirements-dev.txt
Set-Location model_training
.venv\Scripts\python.exe obb.py check --data-root ..\data\model_training
.venv\Scripts\python.exe -m pytest -q
```

Install the correct GPU PyTorch build first if required, as explained in
[the training guide](model_training/README.md). With `--data-root`, that local
folder must contain `data/` and `models/`. Published checkpoint overrides still
resolve against the module, as upstream intended.

## Before pushing

From `zivid_detection/`, run:

```powershell
..\.venv\Scripts\python.exe -m pytest unit_test\test_readme_commands.py -q
..\.venv\Scripts\python.exe -m pytest unit_test -q
```

Run upstream's Python and JavaScript tests separately. From the root, after
staging only reviewed code/configuration/documentation:

```powershell
.venv\Scripts\python.exe model_training\scripts\check_repository.py
git diff --cached --stat
```

The checker examines the Git index, including notebook outputs, rather than
trusting `.gitignore`. Do not stage private files with `git add -f`.
Synthetic fixtures, when needed, belong in a documented `fixtures/synthetic/`
directory under the module's tests; real captures never belong there.
Real-camera, licensed-decoder and dataset tests require local assets; see the
module guides for current baseline limitations.
