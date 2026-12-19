import unittest

import numpy as np

from report_features import sticker_pose


class LabelPlacementTests(unittest.TestCase):
    def test_original_fraction_and_angle_from_obbs(self):
        parcel = np.array([[0, 0], [200, 0], [200, 100], [0, 100]])
        label = np.array([[30, 20], [70, 20], [70, 30], [30, 30]])
        pose = sticker_pose(parcel, label)
        np.testing.assert_allclose(pose["center_uv"], [0.25, 0.25])
        self.assertEqual(pose["angle_deg"], 0)

    def test_vertical_barcode_angle_is_relative_to_the_parcel(self):
        parcel = np.array([[0, 0], [200, 0], [200, 100], [0, 100]])
        barcode = np.array([[45, 5], [55, 5], [55, 45], [45, 45]])
        pose = sticker_pose(parcel, barcode)
        np.testing.assert_allclose(pose["center_uv"], [0.25, 0.25])
        self.assertEqual(pose["angle_deg"], -90.0)


if __name__ == "__main__":
    unittest.main()
