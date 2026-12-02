# Project instructions

- Root `README.md` and `zivid_detection/README.md` are the "how to run it" pages and must show the newest commands. Whenever a command-line option,
  default, required argument, script or dataset workflow changes (in `parcel_catalog.py`, `parcel_pipeline.py`,
  `capture_sequence.py`, `label_features.py`, `highest_point.py` or `datasets.json`), update `README.md` in the same
  change. From `zivid_detection`, run `..\.venv\Scripts\python.exe -m pytest unit_test\test_readme_commands.py -q`.
- `zivid_detection/PIPELINE_README.md` explains how detection works; update it when the algorithm changes.
- Keep modules independent. Store local datasets/results under ignored `data/`; never commit vendor licenses, secrets, or notebook outputs. Deliberately published model weights are allowed.
- Project files use CRLF line endings; keep them.
