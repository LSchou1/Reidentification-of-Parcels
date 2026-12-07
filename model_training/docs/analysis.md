# Analysis in Python and MATLAB

## Final results used in the report

Run the output-free MATLAB scripts in `rapport_analyse/` to regenerate the
validation plots and test metrics. Both scripts read the local report data below
and stop with an error if it is missing. The original figures and output-bearing
Live Scripts are preserved locally alongside the report data, not in Git.

| Report section | Local data under `data/reports/parent-upstream-20261206/analysis_files/` |
| --- | --- |
| Training and validation | Batch 16 and batch 24 each contain 50 epochs. The loss plots use `training/results.csv`; the mAP plot uses `training/matlab_training_map.csv`. The chosen batch 16 threshold and grid are in `batch16/val/`. |
| Test | `batch16/test/analysis.json` contains aggregate results for 76 test images at confidence 0.30 and polygon IoU 0.50. |

Both runs used the same revised annotations and frozen dataset. The best
validation mAP50–95 was 71.436% for batch 16 and 71.155% for batch 24, both
at epoch 38. The report evaluates batch 16 on the test split after selecting it
on validation. The validation and test summaries include SHA-256 identities for
the checkpoint and dataset manifest. See [published checkpoints](../models/README.md)
for the model files.

The local report contains aggregate metrics and figures. The original images,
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
