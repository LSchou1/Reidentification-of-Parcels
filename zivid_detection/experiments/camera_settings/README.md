# Camera settings: local sweet-spot test

Compare the current colour settings with six one-variable neighbours, at standstill
and at **0.2 m/s (200 mm/s)**. [capture_standstill.py](capture_standstill.py) and [capture_moving.py](capture_moving.py)
run every case of each condition in one go, reusing the capture and saving of
[capture_sequence.py](../../capture_sequence.py). No image-analysis program is needed.

## 1. What changes

The [baseline](settings/00-baseline.yml) is an exact copy of
[Fast-Optimized-Defaults.yml](../../configs/Fast-Optimized-Defaults.yml).
Only `Settings.Color.Settings2D.Acquisitions[0].Acquisition` changes:

| Case / settings file | Aperture (f-number) | Gain | Exposure (us) |
|---|---:|---:|---:|
| [00-baseline](settings/00-baseline.yml) | 2.59 | 2.5 | 3000 |
| [01-aperture-down](settings/01-aperture-down.yml) | 2.37 | 2.5 | 3000 |
| [02-aperture-up](settings/02-aperture-up.yml) | 3.67 | 2.5 | 3000 |
| [03-gain-down](settings/03-gain-down.yml) | 2.59 | 2.0 | 3000 |
| [04-gain-up](settings/04-gain-up.yml) | 2.59 | 3.0 | 3000 |
| [05-exposure-down](settings/05-exposure-down.yml) | 2.59 | 2.5 | 1500 |
| [06-exposure-up](settings/06-exposure-up.yml) | 2.59 | 2.5 | 6000 |

Each variant changes exactly one value. "Aperture up" means a higher f-number:
the aperture closes and admits less light. Aperture up (f/3.67) is about one
photographic stop. Aperture down is f/2.37, the widest the Zivid 2+ LR110
accepts (supported range f/2.37-32; f/1.83 was rejected), so it is only about
a quarter stop brighter than baseline. The gain steps are simply +/-0.5.

All files retain **combined 2D+3D capture**. The 3D acquisition stays at f/2.59,
gain 2.5 and 800 us. Brightness, processing and sampling remain unchanged.
PNG images are therefore comparable while matching ZDFs retain capture metadata.
These files load with the installed SDK; actual camera-model support must still
be checked at capture time. If a setting is rejected, record the error rather
than silently replacing it with a different value.

## 2. Prepare once

Run commands in PowerShell from the repository root (the folder containing
`zivid_detection/`).

- Close Zivid Studio before capturing. Keep camera position, working distance,
  lighting and projector brightness unchanged.
- Use the same representative parcels: printed labels/barcodes, fine dark/light
  edges, bright and dark areas, and representative parcel heights.
- Mark the parcel position/orientation for standstill. For moving runs, use the
  same parcels, orientation, belt track and repeated presentations at 200 mm/s.
  Camera settings do not control or stop the conveyor; operate it normally.
- Warm the camera consistently before the experiment. Keep pauses and room
  lighting comparable; record interruptions and temperature/throttling issues.
- Set the acceptance criteria below **before looking at the variants**. Record
  camera model/serial, date, ambient lighting, target IDs/heights, run order and
  the criteria with your completed worksheet (its `notes` field can hold these).
- Check free disk space. There are **264 saved PNG/ZDF pairs**:
  eight cases including a baseline repeat, each with 3 standstill + 30 moving
  frames. Use one sample pair's disk size to estimate storage plus headroom.

Write down application-specific limits; there is no universal acceptable blur:

| Acceptance criterion | Your limit, set before comparing |
|---|---|
| Required barcode/text readability on comparable target views | |
| Maximum edge blur / edge-transition width in pixels | |
| Acceptable highlight/shadow clipping in the fixed label ROI | |
| Acceptable visible noise and preserved fine detail | |
| Smallest acquisition-time difference worth acting on | |

Human readability is not decoder success. If automatic barcode decoding is your
requirement, use the same decoder/version on every selected view and record
successful reads / eligible views; otherwise label the result "visual only".

## 3. Capture each case

Start with baseline, run the six variants in a randomized order, then repeat
baseline last. Copy [results-template.csv](results-template.csv) to the ignored
`data/zivid/experiments/camera_settings/results.csv` if no local worksheet exists.
Do not overwrite an existing worksheet. Record actual order there, separately for
each condition. For example: `00, 04, 01, 06, 03, 02, 05, 07`.
The numeric case names identify settings; they do not prescribe run order.

### Standstill: all cases in one run

Stop the belt and position the target on its marks. Nothing is reset between
cases; only the camera settings change:

```powershell
.venv\Scripts\python.exe zivid_detection\experiments\camera_settings\capture_standstill.py
```

The script connects once and waits for Enter. Then, for each case, it loads
the settings, takes **four unsaved warm-up captures** and saves **3** PNG/ZDF
pairs (`--interval 0.2`, `--save-workers 4`, the same saving as
capture_sequence.py) in `data\zivid\experiments\camera_settings\captures\<case>\standstill`. The order is baseline,
the six variants shuffled, then `07-baseline-repeat`. It prints the order at
the start and the end; copy it into `run_order`. Keep the scene still until
it prints "All standstill cases saved". Options: `--count`, `--interval`,
`--save-workers`, `--ip`, `--output-root`. It refuses to write into case
folders that already contain files; for a rerun use for example
`--output-root data\zivid\experiments\camera_settings\captures\rerun-01`.

### Moving: all cases in one run

```powershell
.venv\Scripts\python.exe zivid_detection\experiments\camera_settings\capture_moving.py
```

Same options and the same refusal to write into used case folders as
capture_standstill.py, but **30** pairs per case in `captures\<case>\moving`,
and it pauses before every case. It shuffles its own order: record it in
`run_order` separately from the standstill order. For each case:

1. Wait for its **four unsaved warm-up captures** to finish.
2. Reset the scene, start the conveyor at 200 mm/s and stage the same target
   presentations. Press Enter as the parcels approach the camera's view.
3. The 30 pairs are captured (about 15 s) and saved; the next case then
   starts warming up. Stop the conveyor, reset and repeat.
4. Check the printed frame-reported settings match the case. Record errors or
   interval/queue warnings, and exclude incomplete pairs from usable-frame counts.

`--interval 0.5` is the target time between capture starts, **not** exposure or
acquisition time. `--save-workers 4` keeps disk saving off the capture thread.
Do not time the whole run to estimate camera acquisition: it includes
warm-up, waiting for Enter, processing, cadence waits and disk saving.

Tracked experiment code and private results are separated:

```text
zivid_detection\experiments\camera_settings\
  README.md
  results-template.csv              blank schema; copy to the local results folder
  capture_standstill.py             all standstill cases in one run
  capture_moving.py                 all moving cases, Enter before each
  settings\                         seven complete YAML files
data\zivid\experiments\camera_settings\
  results.csv                       completed worksheet, never tracked
  captures\
    00-baseline\standstill\          3 PNG/ZDF pairs + reported settings
    00-baseline\moving\              30 PNG/ZDF pairs + reported settings
    01-aperture-down\standstill\     same layout for each variant
    ...
    07-baseline-repeat\moving\       final drift check
```

A stopped or failed run keeps the cases it finished. Rerun the whole condition
with a fresh `--output-root` such as `data\zivid\experiments\camera_settings\captures\rerun-01`
and record that path in the worksheet. Never mix old and new captures in one
comparison folder. Do not change another setting to compensate for a dark
or bright variant: that brightness change is part of the result.

Thirty moving frames are not necessarily 30 independent target presentations.
The 0.2 s interval was requested, but saved frames were ~0.25 s apart (~50 mm of belt travel). Use repeated
passes if needed; compare the same label/edge near the same image position and
height. If too few matching views were captured, record the shortfall and repeat
the condition in a new folder rather than cherry-picking unrelated good frames.

## 4. Evaluate all captures

Run from the project root **after capturing** (offline; no camera needed, but
keep Zivid Studio closed if another capture is running):

```powershell
.venv\Scripts\python.exe zivid_detection\experiments\camera_settings\evaluate_settings.py --rating-sheets --figures Report\Figures\test\camera_settings
```

| Option | Default | Effect |
|---|---|---|
| `--root` | `data/zivid/experiments/camera_settings` | Folder holding `captures/` and `results.csv` |
| `--output` | `ROOT/evaluation` | Where the CSVs and rating sheets are written |
| `--reuse-zdf-results` | off | Reuse `per_frame.csv` instead of reopening every ZDF (the slow pass) |
| `--rating-sheets` | off | Also write blind rating sheets |
| `--figures DIR` | off | Also write the report figures (`acquisition_time.pdf`, `quality_vs_time.pdf`, `label_montage.png`) |

It reads every PNG/ZDF pair under `captures/<case>/<standstill|moving>/` and writes:

- `evaluation/per_frame.csv`: per frame SDK timings (acquisition, capture,
  throttling), clipping and Zivid barcode decodes/false candidates.
- `evaluation/per_roi.csv`: per label/barcode/parcel region exposure, sharpness and
  saturation, plus the region's image quadrant (TL/TR/BL/BR). YOLO only
  finds where the labels, barcodes and parcels are, so the metrics measure paper
  instead of the dark belt; every number comes from the pixels in those boxes.
  Standstill reuses the YOLO boxes from the first baseline frame on every frame,
  so each label is compared with itself; moving runs YOLO per frame and keeps only
  objects fully inside the central belt band.
- `evaluation/summary.csv`: one row per case and condition with medians,
  bootstrap 95 % intervals and the verdict.
- `results.csv`: the worksheet filled from the summary.

Metrics:

- **Clipping/over-exposure:** % of pixels at or above 250 (and at or below 5) inside labels and
  parcels, plus the 99.5th luminance percentile on labels (highlight compression
  shows here before pixels actually clip).
- **Noise:** temporal SNR from the three pixel-aligned standstill frames
  (pooled per-pixel variance).
- **Sharpness:** gradient energy of each label; standstill uses the paired ratio
  variant / baseline on identical boxes. Parcels were re-laid between moving
  cases, so each moving label is divided by the baseline median of the same image
  quadrant (position_sharpness_ratio); pooled moving sharpness mixes the setting
  with how many labels landed in the sharper left half.
- **Motion blur (`blur_px`):** R-B colour-channel shift on moving labels, found by
  phase correlation of edge maps. It is ~0.15 px at standstill and grows with
  exposure time while the belt moves.
- **Readability:** Zivid barcode decodes per frame and undecodable candidates.
- **Timing:** SDK `acquisition_time`, `capture_time` and `throttling_time` from
  every ZDF (median and max). Exposure time is the programmed 2D exposure, not a
  measurement; cadence/save time is not acquisition.

### Blind rating (optional, by eye)

With `--rating-sheets`, `evaluation/rating/` contains `sheet_NN.png` (the same
label crop from every case, shuffled and coded A-H), `rating_sheet.csv` to fill
in, and `rating_key_DO_NOT_OPEN_BEFORE_RATING.csv`. Rate every sheet before
opening the key. Viewer, zoom (100 %) and display settings must stay the same for every sheet.

## 5. Decide whether baseline is the local sweet spot

The script applies this rule per condition and writes it to `verdict`:

1. Baseline and its final repeat are `reference`. The baseline-vs-repeat
   difference is the noise floor: no change smaller than it, or smaller than
   5 % for the standstill and quadrant-matched moving sharpness ratios, counts against a variant. Check the
   repeat yourself; if it drifts as much as the variants differ, repeat the run.
2. A variant is `worse` if any of these holds:
   - more than 1 % of a label's pixels are saturated;
   - its 95 % interval for sharpness, colour-channel shift or barcode reads is
     clear of baseline in the bad direction;
   - it has more than twice as many undecodable barcode candidates.

   Otherwise it is `not worse`.
3. Each verdict ends with `faster`, `same time` or `slower` (median acquisition
   time vs baseline, beyond the larger of the drift and 1 %). Among cases that
   are not worse, the fastest wins.

Baseline is supported as the local sweet spot when every faster neighbour is
worse and every other neighbour is either worse or slower without a quality gain.
The result applies only to these targets, this camera, lighting, working distance,
speed and six neighbours. It is not a global optimum and does not test changes to the 3D settings.
