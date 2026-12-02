r"""
Detect and decode barcodes in a ZDF and show their bounding boxes on the 2D color image.

The ZDF can hold a 2D frame, or a 2D+3D frame that contains a 2D color image. Every linear barcode candidate the
detector finds is drawn, whether or not it decodes:
    green: linear barcode, detected and decoded, labeled with its code
    red: linear barcode candidate that was detected but could not be decoded
    orange: matrix barcode, labeled with its code
Matrix barcodes are detected and decoded in one step, so only decoded ones can be shown. Long codes are shortened in
the labels, and the full codes are printed. Close the window or press any key to exit. The annotated image is saved as
a PNG only when --save is given.

Requirements:
    Zivid SDK 2.19 installed, and Python 3.10 or newer with:
        pip install zivid==2.19.* opencv-python
    A Zivid license that includes barcode detection, placed at:
        Windows: %LOCALAPPDATA%\Zivid\API\License.yml
        Linux:   ~/.config/Zivid/API/License.yml
    See https://support.zivid.com/en/latest/camera/api-reference/zivid-software-licensing.html

Note: This example uses experimental SDK features, which may be modified, moved, or deleted in the future without notice.

Usage:
    python show_barcodes_from_zdf.py capture.zdf [--save annotated.png]

"""

import argparse
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np
import zivid
from zivid.experimental.toolbox.barcode import BarcodeDetector

_DECODED_LINEAR_COLOR_BGR = (0, 200, 0)
_UNDECODED_LINEAR_COLOR_BGR = (0, 0, 255)
_MATRIX_COLOR_BGR = (0, 140, 255)
_UNDECODED_LABEL = "not decoded"
_MAX_LABEL_LENGTH = 14
_WINDOW_NAME = "Barcodes"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("zdf", type=Path, help="ZDF with a 2D color image")
    parser.add_argument("--save", type=Path, metavar="PNG", help="Also save the annotated image to this PNG file")
    return parser.parse_args()


def _load_frame_2d(zdf_path: Path) -> zivid.Frame2D:
    if zivid.read_frame_file_type(str(zdf_path)) == zivid.FrameFileType.frame_2d:
        return zivid.Frame2D(zdf_path)
    frame_2d = zivid.Frame(zdf_path).frame_2d()
    if frame_2d is None:
        raise RuntimeError(f"{zdf_path} has no 2D color image")
    return frame_2d


def _shortened(code: str) -> str:
    return code if len(code) <= _MAX_LABEL_LENGTH else code[: _MAX_LABEL_LENGTH - 3] + "..."


def _draw_box(image_bgr: np.ndarray, box: zivid.BoundingBox, label: str, color_bgr: tuple) -> None:
    line_thickness = max(2, image_bgr.shape[1] // 800)
    font_scale = image_bgr.shape[1] / 2800
    cv2.rectangle(image_bgr, (box.x, box.y), (box.x + box.width, box.y + box.height), color_bgr, line_thickness)
    (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, line_thickness)
    label_position = (
        min(box.x, image_bgr.shape[1] - label_width),
        max(box.y - 2 * line_thickness, label_height),
    )
    cv2.putText(
        image_bgr,
        label,
        label_position,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 0, 0),
        line_thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image_bgr,
        label,
        label_position,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color_bgr,
        line_thickness,
        cv2.LINE_AA,
    )


def annotated_barcode_image(zdf_path: Path) -> np.ndarray:
    frame_2d = _load_frame_2d(zdf_path)
    barcode_detector = BarcodeDetector()
    linear_candidates = barcode_detector.detect_linear_codes(frame_2d)
    linear_decodings = barcode_detector.decode_linear_codes(linear_candidates)
    matrix_results = barcode_detector.read_matrix_codes(frame_2d)

    decoded_count = sum(decoding is not None for decoding in linear_decodings)
    print(
        f"{zdf_path}: {len(linear_candidates)} linear candidates ({decoded_count} decoded, "
        f"{len(linear_candidates) - decoded_count} not decoded), {len(matrix_results)} matrix"
    )

    image_rgba = frame_2d.image_rgba_srgb().copy_data()
    image_bgr = cv2.cvtColor(image_rgba, cv2.COLOR_RGBA2BGR)
    for candidate, decoding in zip(linear_candidates, linear_decodings, strict=True):
        if decoding is None:
            print(f"  not decoded at {candidate.bounding_box()}")
            _draw_box(image_bgr, candidate.bounding_box(), _UNDECODED_LABEL, _UNDECODED_LINEAR_COLOR_BGR)
        else:
            print(f"  {decoding.code()} ({decoding.code_format()}) at {candidate.bounding_box()}, "
                  f"read direction {decoding.orientation().angle_in_degrees():.0f} deg")
            _draw_box(image_bgr, candidate.bounding_box(), _shortened(decoding.code()), _DECODED_LINEAR_COLOR_BGR)
    for result in matrix_results:
        print(f"  {result.code()} ({result.code_format()}) at {result.bounding_box()}, "
              f"read direction {result.orientation().angle_in_degrees():.0f} deg")
        _draw_box(image_bgr, result.bounding_box(), _shortened(result.code()), _MATRIX_COLOR_BGR)
    return image_bgr


def _show(image_bgr: np.ndarray) -> None:
    cv2.namedWindow(_WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(_WINDOW_NAME, image_bgr.shape[1] // 2, image_bgr.shape[0] // 2)
    cv2.imshow(_WINDOW_NAME, image_bgr)
    while cv2.getWindowProperty(_WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1:
        if cv2.waitKey(100) != -1:
            break
    cv2.destroyAllWindows()


def _main() -> None:
    args = _args()
    zivid.Application()

    image_bgr = annotated_barcode_image(args.zdf)
    if args.save is not None:
        if not cv2.imwrite(str(args.save), image_bgr):
            raise RuntimeError(f"Could not write {args.save}")
        print(f"Saved annotated image to {args.save}")
    _show(image_bgr)


if __name__ == "__main__":
    _main()
