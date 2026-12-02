# Earlier 23-photo collection

Originals are in `data/raw/real_photos/`. Reference pictures and one
`annotations.json` are in `data/annotated/real_photos/`.

All 23 photos are reviewed for the three classes: 31 parcel boxes, 27 barcode
boxes and 18 label boxes. `label` includes whole shipping labels and
test/dimension/weight stickers. Eight previously excluded sticker boxes were
moved into `label`, preserving their coordinates and the frozen image split.

Collection group IDs remain `development_collection_23`. Current exploratory
splitting allows different views of familiar parcels in different sets. These
photos are not evidence of independent physical parcel identities.

The pre-correction JSON, plans and generated datasets are backed up in
`tmp/label_policy_update/before/real_photos/`. Earlier reports used the narrower
shipping-only label definition. See `docs/simple_workflow.md` for current commands.
