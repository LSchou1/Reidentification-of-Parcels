# Examples and code pieces

- [zivid/conveyor_color_correction.py](zivid/conveyor_color_correction.py):
  standalone moving-conveyor color correction using the shared detection helper.
- [zivid/show_barcodes_from_zdf.py](zivid/show_barcodes_from_zdf.py):
  SDK barcode visualization; requires a separately installed barcode license.
- [snippets/](snippets/): existing reference code pieces, retained as text rather
  than integrated into production logic.

Use the root Zivid environment. From the repository root:

```powershell
.venv\Scripts\python.exe examples\zivid\conveyor_color_correction.py --help
.venv\Scripts\python.exe examples\zivid\show_barcodes_from_zdf.py --help
```

Supply local captures from `data/zivid/raw/`, maintained transforms from
`zivid_detection/configs/`, and output paths under `data/zivid/results/`.
Examples contain no recordings, license payloads or saved output.
