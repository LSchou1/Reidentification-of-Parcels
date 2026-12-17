from types import SimpleNamespace
import unittest

import numpy as np

import _feature_path
from features.label_placement import label_placement_on_parcel
from label_features import PixelMapping


class LabelPlacementTests(unittest.TestCase):
    def test_legacy_fractions_and_3d_relative_angle(self):
        contour = np.array([[[0, 0]], [[200, 0]], [[200, 100]], [[0, 100]]], dtype=np.int32)
        parcel = SimpleNamespace(contour=contour, orientation_deg=2.0)
        label = SimpleNamespace(center_px=np.array([50.0, 25.0]), orientation_deg=15.0)

        pose = label_placement_on_parcel(label, parcel, PixelMapping())

        np.testing.assert_allclose(pose["center_uv"], [0.25, 0.25])
        self.assertEqual(pose["angle_deg"], 13.0)

    def test_image_center_maps_to_cloud_pixels_before_fractional_placement(self):
        contour = np.array([[[0, 0]], [[200, 0]], [[200, 100]], [[0, 100]]], dtype=np.int32)
        parcel = SimpleNamespace(contour=contour, orientation_deg=0.0)
        label = SimpleNamespace(center_px=np.array([103.0, 51.0]), orientation_deg=0.0)
        mapping = PixelMapping(row_stride=2, col_stride=2, row_offset=0.5, col_offset=0.5)

        pose = label_placement_on_parcel(label, parcel, mapping)

        np.testing.assert_allclose(pose["center_uv"], [0.25625, 0.2525])


if __name__ == "__main__":
    unittest.main()
