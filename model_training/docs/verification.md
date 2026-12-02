# Verification

## Checks performed during the cleanup

- Fresh Python 3.12 environment installed from `requirements-dev.txt`; `pip check` passed.
- 30 Python tests passed: split integrity, exact polygon IoU, report counts, validation
  before test, matching model/dataset provenance, moved datasets, old path compatibility,
  best-epoch analysis and refusal to overwrite private assets.
- JavaScript editor tests passed: rotation, undo, edge handling, draft restore and failed saves.
- A separate 10-image synthetic dataset completed split, one actual YOLOv8s-OBB training
  epoch on CPU, confidence selection and test. Both reports used the same saved model,
  dataset hash, confidence and IoU. This verifies execution, not detection quality.
- The original batch-16 checkpoint loaded in the fresh environment and predicted all
  three classes on a real local project image. Outputs were written outside the report runs.
- Python curve analysis on copies of the report CSVs selected batch 16, epoch 40,
  validation mAP50–95 0.69397.
- MATLAB R2025a ran `analysis/matlab/OBB_validering_med_mAP.m` against the original local
  results successfully and created seven figures. It selected the same epoch/model and
  the saved validation confidence 0.35.

The local execution checks were performed on macOS/Apple Silicon. Windows and Linux execution has not been verified here. A successful local Mac
check alone does not establish that the other platforms have passed. No root-level
GitHub Actions workflow is installed, to respect the shared repository layout. Full 50-epoch experiments were not repeated during
cleanup, and the historical batch-16 test report was not created or altered.

The 4,267 original local data/model files were preserved with unchanged sizes and
modification times. An additional full raw-image scan was stopped because reads
of the existing cloud-backed files were slow; this is not a claim that every raw
image was decoded again. The training/evaluation execution checks above used a
separate local dataset and did complete.

## Follow-up cleanup

- Training model paths are independent of the private data root. A real one-epoch
  CPU run with an external asset root completed training, validation and test.
- Bundled-model validation and test completed using a separate frozen dataset without
  master annotation JSON files. A threshold report from another model was rejected.
- Repeated predictions produced separate output folders. Explicit output paths worked,
  and existing output folders were rejected.
- All 4,246 files under the original local `data/` retained their sizes and modification
  times. Report experiments were not rerun or overwritten.
- Retired root `models/`, `weights/` and `exports/` were moved to a sibling archive outside
  the repository. The retired root virtual environment and cache-only `src/` and `tests/`
  directories were removed. The active environment remains in `model_training/.venv/`.

## Repeat checks

```sh
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
node tests/test_obb_editor.js
python obb.py --help
python scripts/check_repository.py
```

For real private assets, run `python obb.py check`. To repeat an end-to-end smoke
check, copy a small reviewed batch into a **separate asset root**, use a new dataset
and run name, set `epochs: 1`, `batch: 2`, `workers: 0`, `imgsz: 128` and `device: cpu`,
and run `split` then `train` using that config and `--data-root`. Never run a smoke
experiment into the report's existing directories. Smoke scores are not report scores.

To rerun report plots without model inference:

```sh
python obb.py analyze --config configs/batch16.yaml --against obb_50epo_24batch
```
