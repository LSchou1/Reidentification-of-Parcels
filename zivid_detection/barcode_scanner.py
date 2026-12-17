"""Barcode detection and decoding with the licensed Zivid SDK barcode API.

All barcode detection/decoding goes through ``zivid.experimental.toolbox.barcode.BarcodeDetector``; there is
no other decoder. Requirements:

  * Zivid SDK 2.19 (Python package ``zivid==2.19.*``). The barcode API is experimental and may change.
  * A Zivid license with barcode detection, installed for the user running the program at
    ``%LOCALAPPDATA%\\Zivid\\API\\License.yml`` (Windows) or ``~/.config/Zivid/API/License.yml`` (Linux).
    See ``Zivid-Barcode-API+Licens/README.md``.
  * A live ``zivid.Application`` while the scanner is created and used.
  * A Zivid 2D frame (``zivid.Frame2D``, or a 2D+3D ``zivid.Frame`` that contains one). Image arrays and
    PNG files cannot be scanned.

Linear (1D) codes are found with ``detect_linear_codes`` and then decoded with ``decode_linear_codes``.
Candidates that do not decode are kept and marked as unconfirmed: they may be real codes or false
detections. Matrix codes (QR, Data Matrix) are found and decoded in one step, so only decoded matrix codes
are reported. Every decoded code also carries the SDK's read direction (``orientation()``, new in SDK 2.19).
SDK and license errors are raised as ``BarcodeScannerError``; they are never turned into an
empty result.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# SDK format names -> names used in this project's results (the zxing-cpp spelling used before the migration).
FORMAT_NAMES = {
    "code128": "Code128",
    "code93": "Code93",
    "code39": "Code39",
    "ean13": "EAN13",
    "ean8": "EAN8",
    "upcA": "UPCA",
    "upcE": "UPCE",
    "itf": "ITF",
    "qrcode": "QRCode",
    "dataMatrix": "DataMatrix",
}

LICENSE_HINT = ("Check that the Zivid SDK 2.19 is installed, a zivid.Application is alive, and a Zivid license with "
                "barcode detection is installed (Windows: %LOCALAPPDATA%\\Zivid\\API\\License.yml); see "
                "Zivid-Barcode-API+Licens/README.md.")


class BarcodeScannerError(RuntimeError):
    """The Zivid barcode API failed (missing/expired license, no Application, SDK error)."""


@dataclass(frozen=True)
class BarcodeObservation:
    """One SDK barcode result in full-resolution 2D image pixels.

    ``box_px`` is the SDK's axis-aligned bounding box ``(x, y, width, height)``: the detection box for linear
    codes, the decoding box for matrix codes. It says nothing about the rotation of the code.
    """

    kind: str  # "1d" (linear) or "2d" (matrix)
    box_px: tuple
    text: str | None = None
    format: str | None = None
    decoded_box_px: tuple | None = None  # box reported by the linear decoder, if decoded
    # Unit (x, y) read direction in image pixels from the SDK, if decoded: (1, 0) = upright, (-1, 0) = upside down.
    direction: tuple | None = None

    @property
    def decoded(self):
        return self.text is not None

    @property
    def read_angle_deg(self):
        """Read direction in degrees, [0, 360), clockwise as displayed; None if not decoded."""
        if self.direction is None:
            return None
        return float(np.degrees(np.arctan2(self.direction[1], self.direction[0]))) % 360.0

    @property
    def center_px(self):
        x, y, width, height = self.box_px
        return np.array([x + width / 2, y + height / 2], np.float32)


def _box(sdk_box):
    return (int(sdk_box.x), int(sdk_box.y), int(sdk_box.width), int(sdk_box.height))


def _direction(decoding):
    vector = decoding.orientation()
    return (float(vector.x), float(vector.y))


def _format_name(sdk_format):
    return FORMAT_NAMES.get(sdk_format, sdk_format)


def _same_occurrence(a, b):
    """Two reports of the same code value whose boxes overlap (not two copies of a code at different places)."""
    if a.text != b.text:
        return False
    ax, ay, aw, ah = a.box_px
    bx, by, bw, bh = b.box_px
    overlap_w = min(ax + aw, bx + bw) - max(ax, bx)
    overlap_h = min(ay + ah, by + bh) - max(ay, by)
    return overlap_w > 0 and overlap_h > 0 and overlap_w * overlap_h >= 0.5 * min(aw * ah, bw * bh)


def _in_regions(box, regions):
    x, y, width, height = box
    center = (x + width / 2, y + height / 2)
    return any(cv2.pointPolygonTest(np.asarray(region, np.float32).reshape(-1, 1, 2), center, False) >= 0
               for region in regions)


def require_frame_2d(frame):
    """The ``zivid.Frame2D`` of a 2D frame or a 2D+3D frame; anything else is rejected."""
    import zivid

    if isinstance(frame, zivid.Frame2D):
        return frame
    if isinstance(frame, zivid.Frame):
        frame_2d = frame.frame_2d()
        if frame_2d is None:
            raise ValueError("The Zivid frame has no 2D color image (frame_2d() is None); barcode scanning needs a "
                             "2D+3D capture or a 2D frame. Point-cloud colors are not used for barcode scanning.")
        return frame_2d
    raise TypeError(f"Barcode scanning needs a zivid.Frame2D or a 2D+3D zivid.Frame (e.g. loaded from a .zdf), got "
                    f"{type(frame).__name__}. Image arrays and PNG files cannot be scanned with the Zivid barcode API.")


class BarcodeScanner:
    """Reusable wrapper around one Zivid ``BarcodeDetector``.

    The detector is created on the first ``scan`` (a ``zivid.Application`` must exist then) and reused for
    later frames. Call ``release()`` (or use ``with``) before the Application is released.
    """

    def __init__(self, linear_formats=None, matrix_formats=None):
        # None = all formats the SDK supports (LinearBarcodeFormat / MatrixBarcodeFormat values).
        self.linear_formats = None if linear_formats is None else set(linear_formats)
        self.matrix_formats = None if matrix_formats is None else set(matrix_formats)
        self._detector = None
        self.skipped_outside_regions = 0

    def _get_detector(self):
        if self._detector is None:
            from zivid.experimental.toolbox.barcode import BarcodeDetector

            try:
                self._detector = BarcodeDetector()
            except RuntimeError as error:
                raise BarcodeScannerError(f"Could not create the Zivid barcode detector: {error}. {LICENSE_HINT}") \
                    from error
        return self._detector

    def scan(self, frame, regions=None, *, map_box=None):
        """Detect and decode linear and matrix codes; returns a list of ``BarcodeObservation``.

        ``regions`` (list of (4, 2) image-pixel polygons, e.g. padded YOLO barcode boxes) restricts the result:
        the SDK still searches the whole frame (it cannot scan an image crop), but only linear candidates
        centred inside a region are decoded and only matrix codes centred inside one are kept. The number
        of SDK results left out is stored in ``skipped_outside_regions``.
        map_box can convert native SDK boxes to the analysis image before the region check.
        """
        frame_2d = require_frame_2d(frame)
        detector = self._get_detector()
        self.skipped_outside_regions = 0

        def analysis_box(sdk_box):
            box = _box(sdk_box)
            return box if map_box is None else map_box(box)

        def in_analysis(results):
            for result in results:
                box = analysis_box(result.bounding_box())
                if box is None or (regions is not None and not _in_regions(box, regions)):
                    self.skipped_outside_regions += 1
                else:
                    yield result, box
        try:
            candidates = list(in_analysis(detector.detect_linear_codes(frame_2d)))
            decodings = (detector.decode_linear_codes([result for result, _ in candidates], self.linear_formats)
                         if candidates else [])
            matrix_results = list(in_analysis(detector.read_matrix_codes(frame_2d, self.matrix_formats)))
        except RuntimeError as error:
            raise BarcodeScannerError(f"Zivid barcode detection failed: {error}. {LICENSE_HINT}") from error
        if len(decodings) != len(candidates):
            raise BarcodeScannerError(f"The Zivid SDK returned {len(decodings)} decoding results for "
                                      f"{len(candidates)} linear candidates.")

        observations = []
        for (_, box), decoding in zip(candidates, decodings):
            if decoding is None:
                observations.append(BarcodeObservation("1d", box))
            else:
                observations.append(BarcodeObservation("1d", box, decoding.code(),
                                                       _format_name(decoding.code_format()),
                                                       analysis_box(decoding.bounding_box()), _direction(decoding)))
        for result, box in matrix_results:
            observations.append(BarcodeObservation("2d", box, result.code(),
                                                   _format_name(result.code_format()), direction=_direction(result)))

        unique = []
        for observation in observations:
            if observation.decoded and any(_same_occurrence(observation, other) for other in unique):
                continue
            unique.append(observation)
        return unique

    def release(self):
        if self._detector is not None:
            self._detector.release()
            self._detector = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()
