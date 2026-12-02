"""Checks of the Zivid barcode API adapter with a mocked SDK detector (no camera or license needed)."""

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import zivid

from barcode_scanner import BarcodeObservation, BarcodeScanner, BarcodeScannerError, require_frame_2d

DETECTOR = "zivid.experimental.toolbox.barcode.BarcodeDetector"


def sdk_box(x, y, width, height):
    return SimpleNamespace(x=x, y=y, width=width, height=height)


def candidate(box):
    return SimpleNamespace(bounding_box=lambda: sdk_box(*box))


def decoding(text, code_format, box, direction=(1.0, 0.0)):
    return SimpleNamespace(code=lambda: text, code_format=lambda: code_format, bounding_box=lambda: sdk_box(*box),
                           orientation=lambda: SimpleNamespace(x=direction[0], y=direction[1]))


def frame_2d():
    return MagicMock(spec=zivid.Frame2D)


class BarcodeScannerTests(unittest.TestCase):
    def scan(self, candidates, decodings, matrix=()):
        with patch(DETECTOR) as detector_class:
            detector = detector_class.return_value
            detector.detect_linear_codes.return_value = candidates
            detector.decode_linear_codes.return_value = decodings
            detector.read_matrix_codes.return_value = list(matrix)
            return BarcodeScanner().scan(frame_2d()), detector

    def test_linear_candidates_are_paired_with_their_decodings_and_matrix_codes_are_added(self):
        observations, detector = self.scan(
            [candidate((10, 20, 200, 80)), candidate((400, 50, 150, 60))],
            [decoding("12345678901234567890", "code128", (12, 22, 196, 76), (-1.0, 0.0)), None],
            [decoding("PARCEL-QR-7", "qrcode", (700, 300, 90, 90), (0.0, 1.0))])
        self.assertEqual(observations, [
            BarcodeObservation("1d", (10, 20, 200, 80), "12345678901234567890", "Code128", (12, 22, 196, 76),
                               (-1.0, 0.0)),
            BarcodeObservation("1d", (400, 50, 150, 60)),
            BarcodeObservation("2d", (700, 300, 90, 90), "PARCEL-QR-7", "QRCode", direction=(0.0, 1.0)),
        ])
        self.assertFalse(observations[1].decoded)
        # SDK read direction: upside-down linear code, matrix code turned 90 deg clockwise, none if undecoded.
        self.assertEqual([o.read_angle_deg for o in observations], [180.0, None, 90.0])
        np.testing.assert_allclose(observations[0].center_px, [110, 60])
        detector.decode_linear_codes.assert_called_once()

    def test_sdk_format_names_are_mapped_and_unknown_names_kept(self):
        observations, _ = self.scan([candidate((0, 0, 50, 20)), candidate((100, 0, 50, 20))],
                                    [decoding("12345670", "ean8", (0, 0, 50, 20)),
                                     decoding("X", "futureFormat", (100, 0, 50, 20))],
                                    [decoding("DM", "dataMatrix", (300, 0, 30, 30))])
        self.assertEqual([o.format for o in observations], ["EAN8", "futureFormat", "DataMatrix"])

    def test_same_value_is_kept_at_different_places_but_deduplicated_at_the_same_place(self):
        observations, _ = self.scan(
            [candidate((10, 10, 200, 80)), candidate((12, 12, 196, 76)), candidate((900, 10, 200, 80))],
            [decoding("BG1", "code128", (10, 10, 200, 80)), decoding("BG1", "code128", (12, 12, 196, 76)),
             decoding("BG1", "code128", (900, 10, 200, 80))])
        self.assertEqual([o.box_px[0] for o in observations], [10, 900])

    def test_no_linear_candidates_skips_decoding(self):
        observations, detector = self.scan([], [])
        self.assertEqual(observations, [])
        detector.decode_linear_codes.assert_not_called()

    def test_regions_decode_only_candidates_and_keep_only_matrix_codes_centred_inside(self):
        inside, outside = candidate((10, 20, 200, 80)), candidate((400, 50, 150, 60))
        region = np.array([[0, 0], [300, 0], [300, 150], [0, 150]], np.float32)
        with patch(DETECTOR) as detector_class:
            detector = detector_class.return_value
            detector.detect_linear_codes.return_value = [inside, outside]
            detector.decode_linear_codes.return_value = [decoding("IN", "code128", (10, 20, 200, 80))]
            detector.read_matrix_codes.return_value = [decoding("QR-OUT", "qrcode", (700, 300, 90, 90))]
            scanner = BarcodeScanner()
            observations = scanner.scan(frame_2d(), regions=[region])
        detector.decode_linear_codes.assert_called_once_with([inside], None)
        self.assertEqual([o.text for o in observations], ["IN"])
        self.assertEqual(scanner.skipped_outside_regions, 2)

    def test_detector_is_created_once_and_released(self):
        with patch(DETECTOR) as detector_class:
            detector = detector_class.return_value
            detector.detect_linear_codes.return_value = []
            detector.read_matrix_codes.return_value = []
            with BarcodeScanner() as scanner:
                scanner.scan(frame_2d())
                scanner.scan(frame_2d())
            detector_class.assert_called_once_with()
            detector.release.assert_called_once_with()

    def test_mismatched_decoding_count_is_an_error(self):
        with self.assertRaises(BarcodeScannerError):
            self.scan([candidate((0, 0, 50, 20))], [])

    def test_sdk_and_license_errors_are_raised_not_hidden(self):
        with patch(DETECTOR) as detector_class:
            detector_class.return_value.detect_linear_codes.side_effect = RuntimeError(
                "A license is required to perform this action.")
            with self.assertRaisesRegex(BarcodeScannerError, "license is required.*License.yml"):
                BarcodeScanner().scan(frame_2d())
        with patch(DETECTOR, side_effect=RuntimeError("Global logger not set up")):
            with self.assertRaisesRegex(BarcodeScannerError, "Global logger"):
                BarcodeScanner().scan(frame_2d())


class RequireFrame2DTests(unittest.TestCase):
    def test_image_arrays_are_rejected(self):
        with self.assertRaisesRegex(TypeError, "PNG"):
            require_frame_2d(np.zeros((10, 10, 3), np.uint8))

    def test_frame_without_2d_image_is_rejected_and_frame_2d_is_unwrapped(self):
        frame = MagicMock(spec=zivid.Frame)
        frame.frame_2d.return_value = None
        with self.assertRaises(ValueError):
            require_frame_2d(frame)
        image = frame_2d()
        frame.frame_2d.return_value = image
        self.assertIs(require_frame_2d(frame), image)
        self.assertIs(require_frame_2d(image), image)


if __name__ == "__main__":
    unittest.main()
