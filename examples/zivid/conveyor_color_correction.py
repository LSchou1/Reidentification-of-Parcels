"""
Recolor a point cloud captured on a moving conveyor so each 3D point gets the color it had in the 2D image.

In a 2D+3D capture the color image is acquired before the 3D. When the scene moves on a conveyor, the objects have
moved by the time the 3D is acquired, so the raw colors land on the wrong points. This sample shifts each 3D point
back along the conveyor by speed x delay, projects it into the color image and samples the color there.

The delay is the time from the color image to the middle of the 3D images, built from the capture timeline:
    The capture starts with the 2D, and the color image is exposed first.
    The 3D comes last and ends at the acquisition time stored in the ZDF.
    The 3D duration is estimated from the capture settings in the ZDF with the timing model behind the Zivid
    acquisition speed calculator: https://support.zivid.com/en/latest/camera/reference-articles/calculate-3d-capture-speed.html
    Anything between the 2D and the 3D, such as reconfiguring the camera, falls in the gap and adds to the delay.
The capture must have a single 2D acquisition and a single 3D acquisition.

Assumptions:
    The conveyor moves objects from the top to the bottom of the image.
    The transform maps the camera frame to a conveyor frame whose XY plane is the belt plane.
    Everything in the scene moves with the belt. Static parts, such as side rails, get colors shifted by the same
    amount.

The output is a binary PLY in the conveyor frame. Points whose shifted position falls outside the color image are
left out, and the count is printed.

Usage:
    python conveyor_color_correction.py capture.zdf <speed mm/s> transform.yml output.ply

Use a negative speed if the color image is acquired after the 3D.

"""

import argparse
import sys
from pathlib import Path

import numpy as np
import zivid
from zivid.experimental.calibration import estimate_intrinsics

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "zivid_detection"))
from conveyor_color import (  # noqa: E402  (the algorithm is shared with the parcel pipeline)
    capture_timeline as _capture_timeline,
    conveyor_direction_in_camera_frame as _conveyor_direction_in_camera_frame,
    load_transform,
    project as _project,
    sample_bilinear as _sample_bilinear,
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("zdf", type=Path, help="2D+3D capture")
    parser.add_argument("speed", type=float, help="Conveyor speed in mm/s")
    parser.add_argument("transform", type=Path, help="Camera-to-conveyor transform exported from Zivid Studio (.yml)")
    parser.add_argument("output", type=Path, help="Output .ply")
    return parser.parse_args()


def _write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    vertices = np.empty(
        len(points),
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    vertices["x"], vertices["y"], vertices["z"] = points.T
    vertices["red"], vertices["green"], vertices["blue"] = colors.T
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with path.open("wb") as file:
        file.write(header.encode("ascii"))
        vertices.tofile(file)


def _main() -> None:
    args = _args()
    zivid.Application()

    frame = zivid.Frame(args.zdf)
    if frame.frame_2d() is None:
        raise RuntimeError(f"{args.zdf} has no color image")

    camera_to_conveyor = load_transform(args.transform)
    timeline = _capture_timeline(frame)
    shift_mm = args.speed * timeline.delay_ms / 1000
    direction = _conveyor_direction_in_camera_frame(camera_to_conveyor)

    print(
        f"Timeline: color image at {timeline.color_image_ms:.1f} ms, 3D from {timeline.start_3d_ms:.1f} to "
        f"{timeline.acquisition_ms:.1f} ms with its middle at {timeline.middle_3d_ms:.1f} ms"
    )
    print(f"Delay from color image to 3D: {timeline.delay_ms:.1f} ms")
    print(f"Shift: {shift_mm:.2f} mm along {np.round(camera_to_conveyor[:3, :3] @ direction, 3)} (conveyor frame)")

    point_cloud = frame.point_cloud()
    xyz = point_cloud.copy_data("xyz")
    rgba = point_cloud.copy_data("rgba_srgb").astype(np.float32)
    intrinsics = estimate_intrinsics(frame)

    points = xyz[~np.isnan(xyz[:, :, 2])]
    u, v = _project(points - shift_mm * direction, intrinsics)
    height, width = rgba.shape[:2]
    inside = (u >= -0.5) & (u <= width - 0.5) & (v >= -0.5) & (v <= height - 0.5)
    colors = _sample_bilinear(
        rgba[:, :, :3], np.clip(u[inside], 0, width - 1), np.clip(v[inside], 0, height - 1)
    )

    points_in_conveyor_frame = points[inside] @ camera_to_conveyor[:3, :3].T + camera_to_conveyor[:3, 3]
    _write_ply(args.output, points_in_conveyor_frame, colors)

    print(f"Wrote {inside.sum()} points to {args.output}")
    print(f"Left out {np.count_nonzero(~inside)} points shifted outside the color image")


if __name__ == "__main__":
    _main()
