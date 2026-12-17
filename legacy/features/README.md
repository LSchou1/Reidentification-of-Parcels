# Experimental parcel features

These helpers are research prototypes, separate from `zivid_detection`'s
production pipeline and catalog matching.

- `volume/` and `bounding_cube/` estimate physical measurements from a Zivid
  frame and parcel contour; `squareness/` combines those estimates.
- `sticker_size/` estimates label dimensions from image corners and a depth map.
- `avg_color/` measures parcel and label color in the 2D image. It also exposes
  the saved-contour and `FrameAnalysis` entry points documented in its README.
- `avg_color_parcel/` contains an older parcel-only Lab color helper.
- `Parcel Comparison/` is an unintegrated parcel-similarity prototype. Its
  thresholds and matching decisions are not calibrated catalog behavior.

The measurements require Zivid captures, camera calibration and a matching
empty-belt reference where applicable. Validate them against real captures
before relying on the values.
