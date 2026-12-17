from unittest.mock import patch
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from features.avg_color_parcel.parcel_color import getParcelColor
from features.squareness.parcel_squareness import getSquareness


def test_prototype_barcode_comparison_checks_all_codes_before_rejecting():
    path = Path(__file__).resolve().parents[2] / "Parcel Comparison" / "Parcel_Comparison.py"
    spec = importlib.util.spec_from_file_location("prototype_comparison", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def parcel(*codes):
        return SimpleNamespace(barcodes=[SimpleNamespace(decoded=code) for code in codes])
    compare = module.Parcel.compareParcelBarcodes
    assert compare(parcel("shared", "other"), parcel("shared")) == "match"
    assert compare(parcel("other", "shared"), parcel("shared")) == "match"
    assert compare(parcel("one"), parcel("two")) == "no match"
    assert compare(parcel("blank"), parcel("two")) == "unknown"


def test_parcel_color_uses_supported_opencv_conversion_constant():
    image = np.full((20, 20, 3), (40, 100, 180), dtype=np.uint8)
    contour = np.array([[[1, 1]], [[18, 1]], [[18, 18]], [[1, 18]]], dtype=np.int32)

    color = getParcelColor(contour, image, [])

    np.testing.assert_allclose(color, cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[5, 5])


def test_squareness_uses_volume_and_bounding_dimensions():
    contour = np.zeros((4, 1, 2), dtype=np.int32)
    depth = np.zeros((2, 2), dtype=np.float32)
    frame = object()

    with patch('features.squareness.parcel_squareness.getVolume', return_value=0.5) as volume, \
            patch('features.squareness.parcel_squareness.getBoundingCube', return_value=[10, 10, 5]) as bounds:
        assert getSquareness(contour, depth, frame, 1000) == 1

    volume.assert_called_once_with(contour, depth, frame, 1000)
    bounds.assert_called_once_with(contour, depth, frame, 1000)
