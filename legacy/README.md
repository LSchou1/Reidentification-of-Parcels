# Legacy

Features and prototypes that do not affect re-identification in `zivid_detection/parcel_catalog.py`. They are not
run or tested, and their imports may no longer resolve. Everything was removed in the commit after `d0fb69d`; check out
that commit to see how a feature was wired into the pipeline.

| Item | What it measured | Where it was used |
| --- | --- | --- |
| `features/highest_point.py`, `zivid_detection/highest_point.py` (+ test) | Highest parcel point (5×5 median height map) | `parcel_features.py`, annotated images, a CLI |
| `features/parcel_hsv.py` | Parcel HSV hue/saturation | `parcel_features.py`, `describe` output |
| `features/label_height.py` | Label height above belt and tilt | `label_features.py` |
| `features/parcel_circumference.py` | Parcel outline circumference | Parcel comparison; retained here but no longer measured or compared by the active pipeline |
| `features/helpers.py` | `box_points`, `measure` helpers for the prototypes below | prototypes only |
| `features/avg_color`, `avg_color_parcel`, `bounding_cube`, `squareness`, `sticker_size`, `volume`, `label_orientation`, `label_placement`, `unit_test`, `README.md` | Upstream prototype measurements | standalone, never in the pipeline |
| `Parcel Comparison/` | Upstream comparison prototype | standalone |
| `Get parcel outlines/` | Upstream prototype: tightens YOLO parcel boxes to outlines on the depth map | standalone; `parcel_features.py` makes its own outline |
| [Pre_Processing.py](features/Pre_Processing.py) | Upstream prototype: belt-relative height map and motion-corrected colour | standalone; `parcel_pipeline.py` and `conveyor_color.py` handle these in the active pipeline |

Also removed from the saved features (see `d0fb69d`): parcel `center_xyz_mm`/`mean_height_mm`/`highest_point_px`/
`highest_point_xyz_mm`/`hue_deg`/`saturation`/`value`/`colored_fraction`, label `ink_ratio`/`normal_xyz`/`height_above_conveyor_mm`/`tilt_deg` and barcode
`center_xyz_mm`.
