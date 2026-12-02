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

Run commands in PowerShell from the project root:

```powershell
Set-Location C:\LocalProject\Bachelor_Project\Zivid-V3
```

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
At the default 0.2 s interval the belt travels 40 mm between capture starts. Use repeated
passes if needed; compare the same label/edge near the same image position and
height. If too few matching views were captured, record the shortfall and repeat
the condition in a new folder rather than cherry-picking unrelated good frames.

## 4. Compare the raw PNGs

Use the unannotated saved PNGs, not colour-corrected pipeline outputs. Keep the
viewer, zoom (prefer 100%), interpolation and display settings identical; do
not apply separate contrast/brightness normalization to each picture.

Fill the local `data/zivid/experiments/camera_settings/results.csv`, one row per case and condition:

- Record `run_order`, `usable_frames` and `target_roi`: target ID, image names,
  crop coordinates, height and position. Use a preselected eligibility rule
  (e.g. whole marked label in a fixed central region), not apparent image quality.
- **Brightness/clipping:** use the same white-label and dark-patch regions.
  Record lost highlight/shadow detail, not just which whole image looks brighter.
- **Noise:** compare a uniform patch across the three static frames at the same
  pixels; changing speckle is temporal noise, stationary texture is not. Three
  frames give only a rough repeatability check, not a precise noise estimate.
- **Sharpness/readability:** inspect the same fine print, barcode bars and edge
  at representative heights. Record readable / eligible views and the evaluation
  method. A darker noisy edge is not automatically motion blur.
- **Blur:** use a sharp edge whose normal is along belt motion, at matching
  height/position. With the same viewer's pixel ruler/profile, record its
  light-to-dark transition width using the same endpoints for every image
  (prefer a consistent 10%-90% intensity transition if the viewer supports it).
  Put the median moving width in `blur_px`, plus range and matching static
  widths in `notes`. Static widths include focus/optics; do not call their
  simple subtraction an exact physical motion-blur measurement.
- Record timing summaries below. Add warnings, rejected settings, missing
  data, comparisons to baseline and pass/fail reasons in `notes` and `verdict`.
  Blank fields are unmeasured, not zero; use `N/A` with a reason if unavailable.

At 200 mm/s the nominal travel during the **colour exposure** is:

| Exposure | Nominal travel |
|---|---:|
| 1500 us | 0.30 mm |
| 3000 us | 0.60 mm |
| 6000 us | 1.20 mm |

This is `speed * exposure`, not measured blur, pixel width or total acquisition
time. Aperture/gain affect brightness, noise and perceived detail, but do not
shorten the exposure. Aperture also affects depth of field.

## 5. Read measured timings without capturing again

The installed SDK exposes timings on saved ZDFs. Run this read-only PowerShell
snippet from the project root **after capturing**. Change `folder` and
`expected_count` for each condition (3 for standstill, 30 for moving).
It prints each frame's timings and summaries; copy the summaries to the worksheet.
This is an offline SDK inspection command, not a new analysis script or camera
connection. Zivid Studio must remain closed during subsequent live captures.

```powershell
@'
from pathlib import Path
from statistics import median
import zivid

folder = Path(r"data\zivid\experiments\camera_settings\captures\00-baseline\moving")
expected_count = 30
paths = sorted(folder.glob("*.zdf"))
assert len(paths) == expected_count, f"Expected {expected_count} ZDFs, found {len(paths)}"
acquisition_ms, capture_ms, throttling_ms = [], [], []
with zivid.Application():
    for path in paths:
        with zivid.Frame(path) as frame:
            metrics = frame.info.metrics
            a = metrics.acquisition_time.total_seconds() * 1000
            c = metrics.capture_time.total_seconds() * 1000
            t = metrics.throttling_time.total_seconds() * 1000
            assert a > 0 and c > 0 and t >= 0, f"Invalid timing metadata: {path}"
            acquisition_ms.append(a)
            capture_ms.append(c)
            throttling_ms.append(t)
            print(f"{path.name}: acquisition={a:.3f} capture={c:.3f} throttling={t:.3f} ms")
print("acquisition_median_ms:", median(acquisition_ms))
print("acquisition_max_ms:", max(acquisition_ms))
print("capture_median_ms:", median(capture_ms))
print("throttling_max_ms:", max(throttling_ms))
'@ | .venv\Scripts\python.exe -
```

Use all complete frames for timing; `usable_frames` refers to eligible quality
comparison views. Record any timing exclusions explicitly. If a file or metric
cannot be read, keep the error and mark timing unavailable; do not replace it
with exposure time or silently skip files.

- **Exposure time:** the programmed colour sensor exposure, not a stopwatch
  measurement of the combined capture.
- **Acquisition time:** SDK-reported acquisition duration for the saved combined
  frame. The unchanged 3D acquisition and camera overhead also contribute.
- **Capture time:** SDK-reported time including transfer and processing until
  the data is ready; this is not just sensor exposure.
- **Throttling time:** camera-enforced waits, included in acquisition time.
  Brightness 2.5 is retained from baseline; SDK brightness above 1 can impose
  duty-cycle limits. Record throttling rather than attributing it to exposure.
- **Cadence/save time:** not measured by the metrics above. The 0.5 s interval,
  queue pressure and disk-save duration must not be presented as acquisition.

## 6. Decide whether baseline is the local sweet spot

1. Check baseline against its final repeat, separately for both conditions.
   If their quality/timing drift is comparable to the variant differences,
   the experiment is inconclusive; control the conditions and repeat.
2. Reject cases that miss your predeclared readability, clipping, noise or blur
   limits. Report the reason, not just an overall subjective ranking.
3. Among acceptable cases, prefer the shortest measured acquisition time;
   use measured blur and detail to assess any practically tied cases. Consider
   median and worst observed acquisition time, not just one fastest frame.
4. If 1500 us is faster and still passes quality limits, the current 3000 us
   setting is **not** demonstrated to be the fastest acceptable choice.
   If 1500 us fails quality while 6000 us adds blur/time without needed detail,
   and neither aperture/gain neighbour improves the trade-off, that supports
   the baseline as a local sweet spot.
5. If measurements or acceptance limits are missing, say so instead of declaring
   a winner. Even a clear result applies only to these targets, this camera,
   lighting, working distance, speed and six neighbours: it is not proof of a
   global optimum, and does not evaluate changing the 3D settings.
