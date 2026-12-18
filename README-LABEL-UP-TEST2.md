# Reproduce Label Up Test 2

This guide replays parcel matching and passage tracking on the saved
`FastSpeed-MainDataV2` Label Up features. The replay runs on a CPU from
`features.jsonl`. A Zivid camera, SDK, raw captures and YOLO weights are only
needed for capturing data or extracting new features.

## 1. Get the code and input

```sh
git clone --branch feature/label-up-test-2 https://github.com/LSchou1/Reidentification-of-Parcels.git
cd Reidentification-of-Parcels
```

Ask the project team for the original
`Results-Catalog/FastSpeed-MainDataV2/features.jsonl` and place it at
`data/zivid/features/FastSpeed-MainDataV2/features.jsonl`. The branch contains
the replay code and configuration. The team shares the input file separately.

Use the 707 original JSONL frame records in their saved order. Keep the
capture basenames, including their frame numbers, and preserve the order of
parcels within each record. The tracker uses the frame numbers and saved
`image_bbox_px` boxes. The original file has SHA-256
`7ca921dafc748c82e205fd000847deb9615804d37805e685c0712ac5f8c119f0`.
Line ending changes can affect this file hash.

## 2. Run the replay

Use Python 3.12. The commands below use the versions verified on macOS and
run from the repository root in a POSIX shell. On Windows, use
`.venv\Scripts\python.exe` in place of `.venv/bin/python`.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.2.6 scipy==1.17.1 opencv-python-headless==4.11.0.86
.venv/bin/python zivid_detection/parcel_catalog.py --features "data/zivid/features/FastSpeed-MainDataV2/features.jsonl" --preset FastSpeed-MainDataV2 --output-dir "data/zivid/results/Label-Up-Test2-Replay" --no-comparisons
```

Use a fresh output directory for each replay (or pass `--reset` to replace
the previous catalog). The named preset selects the Label Up tracker defined directly in
[`parcel_catalog.py`](zivid_detection/parcel_catalog.py). The `--no-comparisons`
flag skips the pairwise CSV. PNGs are only needed for overview crops.

`CompareConfig` applies a match threshold of 0.89, a physical threshold of
0.30 and an ambiguity margin of 0.05. The physical weights are 1.0, 1.0 and
0.025 for the three dimensions, 0.10 for volume and 1.0 for color. The dimension
tolerance is 10% and the volume tolerance is 12%. Passage label alignment and
comparison try all four quarter turns. `LABEL_UP_TRACKING` predicts the position from
the frame number and box center. Tracking uses a 90 mm radius and a 4 s gap
limit, with no timestamp gate or minimum lap time. A new recording clears
the active tracks and keeps earlier passages eligible for matching. A passage's
ID is assigned after tracking, using its median features and its best match
against any earlier eligible passage. All observations in the passage get that ID.
Saved features keep their extracted dimensions; reanalyse the captures to use
median height for both the height feature and the footprint scale.

## 3. Verify the result

The original first-observation matcher at
[revision `2a8792b`](https://github.com/LSchou1/Reidentification-of-Parcels/tree/2a8792b1a4800eb48df3388d0cc38a9b98ee4af6)
produced **99 catalog IDs** and **288 tracked passages** from
**2,964 observations**. These IDs are predictions, not ground truth. The current
completed-passage matcher can produce different IDs from the same input.
For the historical checksum only, run the replay on that revision with the
original features and verify its output from the repository root:

```python
import hashlib
import json
from pathlib import Path, PureWindowsPath

path = Path("data/zivid/results/Label-Up-Test2-Replay/parcel_catalog.json")
parcels = json.loads(path.read_text(encoding="utf-8"))["parcels"]
assignments = []
passages = set()
for parcel in parcels:
    for sighting in parcel["sightings"]:
        capture = PureWindowsPath(sighting["file"]).name
        assignments.append((capture, sighting["parcel_index"], parcel["id"]))
        passages.add(sighting["observation"]["passage"]["id"])

counts = (len(parcels), len(passages), len(assignments))
assert counts == (99, 288, 2964), counts
payload = json.dumps(sorted(assignments), separators=(",", ":")).encode("utf-8")
digest = hashlib.sha256(payload).hexdigest()
assert digest == "2a4fdf70956c6afcc0105e97c34179e66fce410b13b59108045669878546ad2c", digest
print("Verified 99 IDs, 288 passages and all 2,964 ID assignments.")
```
