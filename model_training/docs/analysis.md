# Analysis in Python and MATLAB

## Final results used in the report

Open the report's saved Live Scripts and figures in `rapport_analyse/`. To
regenerate the validation plots with the bundled results, run
`model_training/analysis/matlab/OBB_validering_med_mAP.m` in MATLAB R2025a.

| Report section | Bundled data under `model_training/analysis/matlab/results/` |
| --- | --- |
| Training and validation | Batch 16 and batch 24 each contain 50 epochs. The loss plots use `training/results.csv`; the mAP plot uses `training/matlab_training_map.csv`. The chosen batch 16 threshold and grid are in `batch16/val/`. |
| Test | `batch16/test/analysis.json` contains aggregate results for 76 test images at confidence 0.30 and polygon IoU 0.50. |

Both runs used the same revised annotations and frozen dataset. The best
validation mAP50–95 was 71.436% for batch 16 and 71.155% for batch 24, both
at epoch 38. The report evaluates batch 16 on the test split after selecting it
on validation. The validation and test summaries include SHA-256 identities for
the checkpoint and dataset manifest. See [published checkpoints](../models/README.md)
for the model files.

The shared report contains aggregate metrics and figures. The original images,
annotations, per-image detections, full experiment logs and intermediate
checkpoints are local.

## Local experiments in Python

The full final runs can be kept under the private `data/output/obb/final/`
directory, one folder for each batch plus a shared dataset. This keeps the
training logs, intermediate weights and evaluation galleries available locally.

`analyze` reads each run's `training/results.csv`. It writes new mAP and loss
figures and a summary to the run's `analysis/` folder. For historical runs
moved to an archive that retains the `data/output/obb/` layout, pass the
archive root as `--data-root`:

```sh
python obb.py analyze --data-root /path/to/local/archive \
  --run-name first_run --against second_run
```

Keep trial outputs in an ignored folder. Use `--output` for `predict`,
`validate` and `test`, or prepare a private asset root under `tmp/` and pass
it as `--data-root` for a new training run. Training from that root requires
its source annotations and the matching frozen split.
