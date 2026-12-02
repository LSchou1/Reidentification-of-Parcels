# Zivid barcode API and license

The project reads barcodes **only** with the Zivid SDK barcode API
(`zivid.experimental.toolbox.barcode.BarcodeDetector`, wrapped in [barcode_scanner.py](../barcode_scanner.py)). The previous
zxing-cpp / OpenCV decoder has been removed, and there is no fallback: a missing or expired license
stops the program with a `BarcodeScannerError` and does not return "no barcodes".

Zivid documentation:

- License installation: https://support.zivid.com/en/latest/camera/api-reference/zivid-software-licensing.html
- Barcode tutorial: https://support.zivid.com/en/latest/camera/academy/applications/barcode-detection.html

## Requirements

- Zivid SDK and Python package `zivid` **2.19** (tested with 2.19.0; the native SDK and the Python
  package must have the same version). The barcode API is
  experimental and may change in later SDK versions.
- A separately supplied `License.yml`, installed for every Windows user that runs
  the programs. No license is committed. The existing local evaluation license
  expires **2027-02-18**; after that, ask Zivid for a replacement.
- A live `zivid.Application` while barcodes are scanned. `label_features.py` and `parcel_pipeline.py`
  create one themselves.

## Install the license

Copy the file unchanged into the user's Zivid API folder (PowerShell, run as the user that runs the
programs):

```powershell
New-Item -ItemType Directory -Force "$env:LOCALAPPDATA\Zivid\API" | Out-Null
Copy-Item ".\data\private\licenses\License.yml" "$env:LOCALAPPDATA\Zivid\API\License.yml"
```

On Linux the location is `~/.config/Zivid/API/License.yml`. To check the installation, run
`.venv\Scripts\python.exe examples\zivid\show_barcodes_from_zdf.py <capture.zdf>` from
the root, or run licensed tests from `zivid_detection`:
`..\.venv\Scripts\python.exe -m pytest unit_test\test_label_features.py -k Licensed`. They are skipped when the
recordings are missing and when no license is installed.

Without a license, the SDK reports "A license is required to perform this action. License status: No
license file is installed at ...".

## What can be scanned

- Only Zivid frames: a 2D+3D `.zdf` / `zivid.Frame` with a 2D color image, or a 2D-only `.zdf` /
  `zivid.Frame2D`. PNG files and NumPy images **cannot be scanned**, and point-cloud colors are not
  used as a substitute. A 3D-only frame is rejected.
- Formats: all linear formats of the SDK (Code128, Code93, Code39, EAN-13, EAN-8, UPC-A, UPC-E, ITF)
  and QR / Data Matrix. Results use the names `Code128`, `EAN13`, `QRCode`, `DataMatrix`, ...

## Results

- Linear codes are detected first, then decoded. A candidate that does not decode is kept as an
  **unconfirmed** barcode (`decoded: false`). It may join a label that was found from paper edges,
  but it never creates a label on its own, because it can be a false detection (belt texture, print).
- Matrix codes are detected and decoded in one SDK step, so only decoded QR / Data Matrix codes are
  reported.
- The SDK reports an axis-aligned box (`sdk_box_px` = x, y, width, height) for each code and, for
  decoded codes, the read direction (`orientation()`, new in SDK 2.19). It is reported as
  `read_angle_deg`: [0, 360) deg, clockwise as displayed, 0 = upright, 180 = upside down. To keep
  rotated measurements, `label_features.py` measures the rotated outline from the bar edges inside that
  box (for decoded 1D codes along the SDK read direction):
  - `geometry: "refined"`: `corners_px`, `angle_deg`, `length_mm` and `height_mm` come from the measured
    outline. `angle_deg` is the outline axis in [-90, 90) deg; use `read_angle_deg` for the reading
    direction.
  - `geometry: "sdk_box"`: no reliable outline was found (crumpled or blurred code). `corners_px` is the
    SDK box, and `angle_deg`, `length_mm` and `height_mm` are empty (`read_angle_deg` is still set
    for decoded codes).
- Every result has `source: "zivid"`. With `--debug`, all SDK results (decoded and unconfirmed) are
  listed together with their label and geometry.

## Usage

```powershell
# 2D+3D or 2D-only recordings
python label_features.py ..\data\zivid\raw\Test-Captures-SpeedTest-Standstill --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --debug --debug-dir ..\data\zivid\results\debug
# full pipeline on recordings, or live with the camera (no --input)
python parcel_pipeline.py --input ..\data\zivid\raw\Test-Captures-SpeedTest-Standstill --empty-conveyor ..\data\zivid\raw\Test-Captures-EmptyConveyor-RGB --output-dir ..\data\zivid\results\Results-Pipeline
```

In code, create the detector inside the application and release it before the application:

```python
with zivid.Application():
    with LabelDetector() as detector, zivid.Frame("capture.zdf") as frame:
        labels = detector.detect_frame(frame, plane=plane)
```