# Included models

These three checkpoints are stored directly in Git and available after cloning.
They are byte-for-byte copies of the original local files; `checksums.json` records
SHA-256 hashes, sizes and the source experiment identifiers.

| File | Purpose |
| --- | --- |
| `yolov8s-obb.pt` | Original pretrained Ultralytics YOLOv8s-OBB, with aerial-image classes. Initialization for new training. |
| `batch16-best.pt` | Default for detection. Retrained for 50 epochs, batch 16: validation mAP50–95 0.71436 at epoch 38. |
| `batch24-best.pt` | Alternative checkpoint. Retrained for 50 epochs, batch 24: validation mAP50–95 0.71155 at epoch 38. |

Both fine-tuned models detect `barcode`, `label` and `parcel`, in that class order.
The report configs select the corresponding bundled model for prediction, validation and test when
there is no local experiment checkpoint. An explicit `--weights` takes priority.
Both retraining runs used the same revised annotations, frozen splits and original YOLOv8s-OBB initialization.
Batch 16 uses confidence 0.30, selected on validation at polygon-IoU 0.50.
Images, manual annotations and full experiment results are not included.

Run from `model_training/` after installing dependencies:

```sh
python obb.py predict --source /path/to/images
python obb.py predict --config configs/batch24.yaml --source /path/to/images
```

The original pretrained checkpoint is for fine-tuning, not ready-made detection
of these three classes. The checkpoints use Ultralytics; retain the upstream
software/model licensing terms when redistributing or deploying them.
