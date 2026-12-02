# Analysis in Python and MATLAB

## Python (no MATLAB required)

```sh
python obb.py analyze --config configs/batch16.yaml --against obb_50epo_24batch
```

Reads `training/results.csv` for each run. Writes `map.png/.pdf`,
`box_classification_loss.png/.pdf` and `training_summary.csv/.json` to the selected
run's `analysis/`. The table gives completed epochs, best validation mAP50–95,
best epoch and cumulative training seconds if present. It chooses the maximum
over epochs, not the last epoch. Solid lines are training; dashed lines validation.
Blue denotes the first run, orange the second. Loss is not a percentage.
Repeated analysis replaces only its generated plot/table files, never training
metrics, model weights, validation or test reports.

Confidence, IoU, precision, recall, F1 and confusion-matrix analysis are generated
by `validate`/`test` and available in their HTML reports and CSV/JSON exports.
They require annotated images; plotting saved training curves does not.

## MATLAB (optional)

Open `analysis/matlab/OBB_validering_med_mAP.m` in MATLAB and run it. This is the
source extracted from the report's Live Script, without saved outputs/private data.
It compares batch 16 and 24, selects the best validation mAP50–95, shows box and
classification loss together, and keeps angle/DFL loss in a separate figure.
It also reads the selected model's saved validation confidence/IoU curves.

The default asset location is the `model_training/` folder. For data outside it, run in MATLAB:

```matlab
setenv('OBB_DATA_ROOT', '/path/to/private/project');
run('analysis/matlab/OBB_validering_med_mAP.m');
```

Required files for both report runs: `training/results.csv` and
`training/matlab_training_map.csv`. The selected model additionally needs its
`val/threshold_grid.csv`, `val/matlab_iou_curve.csv` and `val/analysis.json`.
The script does not train or modify the results. The original `.mlx` outside this
repository remains untouched. Recent MATLAB is needed for `tiledlayout`, tables
with preserved variable names and `exportgraphics` if exporting figures.
