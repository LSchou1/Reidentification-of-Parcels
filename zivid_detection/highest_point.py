"""Find the smallest camera-Z coordinate in Zivid 3D frames.

Captures are made by capture_sequence.py; this module only analyses frames.

    python highest_point.py Standstill-Capture-Baseline --reference-z 1100 --image-dir highest-point-images

From code, call ``highest_point_of_frame(frame)`` on a frame from ``camera.capture_2d_3d``
or ``zivid.Frame(path)``.
"""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw


def find_highest_point(xyz, min_z=700.0, max_z=1700.0):
    """Return (row, column, XYZ in mm), or None when no valid point exists.

    Smallest camera-Z represents greatest height only when the camera looks
    straight down at a reference surface perpendicular to its Z axis.
    """
    if xyz.ndim != 3 or xyz.shape[2] != 3:
        raise ValueError("Expected an organized XYZ array with shape (height, width, 3).")
    if not np.isfinite([min_z, max_z]).all() or not 0 < min_z < max_z:
        raise ValueError("Depth limits must be finite and satisfy 0 < min_z < max_z.")

    depth = xyz[:, :, 2]
    valid = np.isfinite(xyz).all(axis=2) & (depth >= min_z) & (depth <= max_z)
    if not valid.any():
        return None

    index = np.argmin(np.where(valid, depth, np.inf))
    row, column = np.unravel_index(index, depth.shape)
    return int(row), int(column), xyz[row, column].copy()


def highest_point_of_frame(frame, min_z=700.0, max_z=1700.0):
    """Return (result, rgba) for a zivid.Frame; rgba is aligned pixel-for-pixel with the point cloud."""
    point_cloud = frame.point_cloud()
    xyz = point_cloud.copy_data("xyz")
    rgba = point_cloud.copy_data("rgba_srgb")
    if rgba.shape[:2] != xyz.shape[:2]:
        raise ValueError("Color and point-cloud dimensions differ; cannot mark the correct pixel.")
    return find_highest_point(xyz, min_z, max_z), rgba


def save_marked_image(rgba, result, path):
    """Save aligned point-cloud colors as a PNG, marking (column, row)."""
    with Image.fromarray(rgba[:, :, :3]) as image:
        if result is not None:
            row, column, _ = result
            if not (0 <= row < image.height and 0 <= column < image.width):
                raise ValueError("Highest-point pixel is outside the color image.")
            drawing = ImageDraw.Draw(image)
            drawing.ellipse((column - 8, row - 8, column + 8, row + 8), fill="white")
            drawing.ellipse((column - 5, row - 5, column + 5, row + 5), fill="red")
        image.save(path, format="PNG", compress_level=1)


def describe(result, min_z, max_z, reference_z=None):
    if result is None:
        return f"No valid points in {min_z:g}..{max_z:g} mm."
    row, column, (x_mm, y_mm, z_mm) = result
    message = f"pixel(row={row}, col={column}) X={x_mm:.2f} Y={y_mm:.2f} Z={z_mm:.2f} mm"
    if reference_z is not None:
        message += f" height={reference_z - float(z_mm):.2f} mm"
    return message


def zdf_paths(inputs):
    for path in inputs:
        if path.is_dir():
            yield from sorted(path.glob("*.zdf"))
        else:
            yield path


def positive_number(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Use a finite number greater than zero.")
    return number


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Report the smallest camera-Z point in ZDF frames saved by capture_sequence.py."
    )
    parser.add_argument("inputs", nargs="+", type=Path, help=".zdf files or folders containing them")
    parser.add_argument("--min-z", type=positive_number, default=700.0, help="Minimum accepted camera Z in mm")
    parser.add_argument("--max-z", type=positive_number, default=1700.0, help="Maximum accepted camera Z in mm")
    parser.add_argument("--reference-z", type=positive_number, help="Z of a perpendicular reference surface in mm")
    parser.add_argument("--image-dir", type=Path, help="Optionally save marked PNG images in this directory")
    args = parser.parse_args(argv)
    if args.min_z >= args.max_z:
        parser.error("--min-z must be smaller than --max-z")
    return args


def main(argv=None):
    args = parse_arguments(argv)
    paths = list(zdf_paths(args.inputs))
    if not paths:
        print("No .zdf files found.", file=sys.stderr)
        return 1
    try:
        import zivid
    except ImportError as error:
        print(f"Cannot load Zivid: {error}. Install matching Zivid SDK/Python versions.", file=sys.stderr)
        return 1
    if args.image_dir is not None:
        args.image_dir.mkdir(parents=True, exist_ok=True)

    with zivid.Application():
        for path in paths:
            with zivid.Frame(path) as frame:
                result, rgba = highest_point_of_frame(frame, args.min_z, args.max_z)
            print(f"{path.name}: {describe(result, args.min_z, args.max_z, args.reference_z)}", flush=True)
            if args.image_dir is not None:
                suffix = "highest" if result is not None else "no_valid_points"
                image_path = args.image_dir / f"{path.stem}_{suffix}.png"
                save_marked_image(rgba, result, image_path)
                print(f"Saved image: {image_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
