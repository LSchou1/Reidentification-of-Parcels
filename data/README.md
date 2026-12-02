# Local private data

This folder is excluded from Git except for this guide and empty placeholders.
See [docs/data.md](../docs/data.md) for the annotation format and private-asset import.

- `raw/<batch>/`: clean original images.
- `annotated/<batch>/obb/annotations.json`: reviewed OBB reference corners.
- `output/obb/datasets/<dataset_name>/`: immutable split and its manifest.
- `output/obb/<run_name>/`: training, validation, test and analysis outputs.

Keep the report datasets, annotations and results together in a separate backup.
Do not delete or regenerate the report's frozen split when moving computers.
