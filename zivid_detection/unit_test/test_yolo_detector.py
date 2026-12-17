"""YOLO adapter and detector-option forwarding without a GPU, weights or Ultralytics."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from parcel_catalog import _forwarded_arguments, parse_arguments as catalog_arguments
from yolo_detector import detections_from_result, select


class FakeObb:
    def __init__(self, quads, classes, confidences):
        self.xyxyxyxy, self.cls, self.conf = quads, classes, confidences

    def __len__(self):
        return len(self.cls)


class YoloAdapterTests(unittest.TestCase):
    def test_catalog_forwards_hybrid_mode(self):
        with patch("importlib.util.find_spec", return_value=object()):
            options = catalog_arguments(["--dataset", "Live-Flow", "--barcode-detector", "hybrid"])
        self.assertIn("hybrid", _forwarded_arguments(options))

    def test_obb_result_becomes_class_named_quads_and_select_sorts_by_confidence(self):
        quads = np.arange(24, dtype=np.float32).reshape(3, 4, 2)
        result = SimpleNamespace(names={0: "barcode", 1: "label", 2: "parcel"},
                                 obb=FakeObb(quads, np.array([0, 1, 0]), np.array([0.4, 0.9, 0.8])))
        detections = detections_from_result(result)
        self.assertEqual([d.cls for d in detections], ["barcode", "label", "barcode"])
        np.testing.assert_array_equal(detections[1].corners_px, quads[1])
        self.assertEqual([d.confidence for d in select(detections, "barcode", 0.3)], [0.8, 0.4])
        self.assertEqual([d.confidence for d in select(detections, "barcode", 0.5)], [0.8])

    def test_catalog_forwards_only_non_default_detector_options(self):
        self.assertEqual(_forwarded_arguments(catalog_arguments(["--dataset", "A"])), [])
        with patch("importlib.util.find_spec", return_value=object()):  # Ultralytics/matplotlib are optional
            forwarded = _forwarded_arguments(catalog_arguments(["--dataset", "A", "--barcode-detector", "api",
                                                                "--label-detector", "yolo", "--yolo-device", "cpu",
                                                                "--report-figures", "figs", "--report-every", "5"]))
        self.assertEqual(forwarded[:2], ["--label-detector", "yolo"])
        self.assertIn("--yolo-weights", forwarded)
        self.assertEqual(forwarded[-6:], ["--yolo-device", "cpu", "--report-figures", "figs", "--report-every", "5"])


if __name__ == "__main__":
    unittest.main()
