# Included models

These three checkpoints are stored directly in Git and available after cloning.
They are byte-for-byte copies of the original local files; `checksums.json` records
SHA-256 hashes, sizes and the source experiment identifiers.

| File | Purpose |
| --- | --- |
| `yolov8s-obb.pt` | Original pretrained Ultralytics YOLOv8s-OBB, with aerial-image classes. Initialization for new training. |
| `batch16-best.pt` | Best checkpoint from 50 epochs, batch 16: validation mAP50–95 0.69397 at epoch 40. |
| `batch24-best.pt` | Best checkpoint from 50 epochs, batch 24: validation mAP50–95 0.68915 at epoch 38. |

Both fine-tuned models detect `barcode`, `label` and `parcel`, in that class order.
The report configs select the corresponding bundled model for prediction, validation and test when
there is no local experiment checkpoint. An explicit `--weights` takes priority.
Images, manual annotations and full experiment results are not included.

Run from `model_training/` after installing dependencies:

```sh
python obb.py predict --config configs/batch16.yaml --source /path/to/images
python obb.py predict --config configs/batch24.yaml --source /path/to/images
```

The original pretrained checkpoint is for fine-tuning, not ready-made detection
of these three classes. The checkpoints use Ultralytics; retain the upstream
software/model licensing terms when redistributing or deploying them.
