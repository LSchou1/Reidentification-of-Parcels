# Current 100-photo annotations

Coordinates are saved in `data/annotated/next_batch/annotations.json`.
The folder contains 100 pictures with reference boxes and this coordinate JSON.
There are 485 parcel boxes, 123 barcode boxes and 144 label boxes.

The user confirmed that `label` includes shipping labels AND test/dimension/weight
stickers. The 113 previously excluded sticker boxes were moved into `label`;
their coordinates, parcel/barcode boxes and train/val/test image assignments
were preserved. The test images now contain 25 label references, rather than 3.
Earlier reports used the narrower shipping-only definition and remain historical.
The existing model was trained before this annotation correction.

Box lists use original-image `[x1, y1, x2, y2]` pixels. The training classes are
`barcode`, `label` and `parcel`. `review_id` preserves A01–B50 review references.
Current exploratory splitting allows different views of the same parcels across
sets; physical group IDs are used only when grouped splitting is selected.

Gallery: `tmp/next_batch/annotation_review/index.html`.
Regenerate it with `.venv/bin/python -m src.export_annotation_gallery`.
Browser drafts require export/import before changing the saved JSON.

The pre-correction JSON, plans and generated datasets are backed up in
`tmp/label_policy_update/before/next_batch/`. These are recovery material.
See `docs/simple_workflow.md` for inference, training and evaluation.
