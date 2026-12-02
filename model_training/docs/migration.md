# Source cleanup, 2026-12-02

Before cleanup, all current project source was committed as `013ffa1` and pushed
to `backup/pre-cleanup-20261202`. It includes the former straight-box workflow
and source for the separately distributed training/Windows bundles. It contains
no private images, annotations, weights or experiment outputs.

Removed from the active source tree:

| Area | Reason |
| --- | --- |
| `workflow.py`, `workflow.yaml`, `src/workflow_*` | Superseded by the OBB workflow used in the report. |
| `barcode_dataset.py`, `train_barcodes.py`, `evaluate_barcodes.py` | Axis-aligned dataset/training/evaluation; OBB has its own matching and split. |
| `detect_packages.py`, `setup_barcode_model.py`, barcode config | Old separate barcode/YOLO-World detector setup. |
| `detect_barcodes.py` | Old detector and decoder pipeline; current scope is OBB localization/classification, not barcode content decoding. |
| `annotation_editor.js`, `export_annotation_gallery.py` | Replaced by the rotated-box editor. |
| `simple_ml_example.py` | Demonstrates the retired workflow. |
| `main.py`, `utils/image_processing.py`, empty detection/tracking packages | Initial Canny example and unimplemented placeholders, unused by OBB. |
| Old tests and guides | Described/tested the removed workflow; OBB tests retained. |
| Source copies under `exports/` | Distribution artifacts belong outside the main source tree; preserved on the backup branch and in the original local packages. |
| CLIP/ZXing dependencies | Only used by the retired YOLO-World/barcode decoding implementation. |
| Automatic `tmp/obb_review/runtime` import | Replaced by ordinary reproducible dependency installation. |

Images, annotations, pretrained weights, historical checkpoints, experiment
outputs, existing ZIPs and the original external MATLAB Live Script are preserved
locally. Old local recovery folders are not deleted blindly: they may hold the
only copy of an earlier annotation or report. They are ignored and have no role
in the new installation. They can be archived separately after verifying backups.

Existing report data paths remain unchanged. Old manifests with absolute paths
remain valid; a temporary resolved YAML handles training on a moved dataset.
Source identity checks use batch names and annotation hashes, not machine paths.
No frozen manifest, validation provenance or historical score is rewritten.

The default config starts a new batch-16 experiment. Historical configs remain
available in `configs/`; do not overwrite their run names when repeating training.
MATLAB source is now inside the repository and Python can produce the main report
curves without MATLAB. Data import is local only; no public data hosting is added.

All maintained source is under `model_training/`. The repository root contains
only this module and the shared README. Private assets can remain outside the
module using `--data-root`; MATLAB uses `OBB_DATA_ROOT` for the same purpose.
