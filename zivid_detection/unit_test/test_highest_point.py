"""Camera-independent checks: python -m unittest -v."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from highest_point import describe, find_highest_point, highest_point_of_frame, main, parse_arguments, save_marked_image


class HighestPointTests(unittest.TestCase):
    def test_selects_smallest_depth_not_smallest_radial_distance(self):
        xyz = np.array([[[0, 0, 1000], [900, 0, 800]], [[0, 0, 1200], [0, 0, 900]]])
        row, column, point = find_highest_point(xyz)
        self.assertEqual((row, column), (0, 1))
        np.testing.assert_array_equal(point, [900, 0, 800])

    def test_ignores_invalid_coordinates_and_out_of_range_depths(self):
        xyz = np.array([[
            [np.nan, 0, 750], [0, np.inf, 750], [0, 0, np.nan],
            [0, 0, np.inf], [0, 0, -800], [0, 0, 0],
            [0, 0, 699], [0, 0, 1701], [10, 20, 950],
        ]])
        row, column, point = find_highest_point(xyz)
        self.assertEqual((row, column), (0, 8))
        np.testing.assert_array_equal(point, [10, 20, 950])

    def test_no_valid_points(self):
        self.assertIsNone(find_highest_point(np.full((2, 3, 3), np.nan)))
        self.assertIsNone(find_highest_point(np.zeros((2, 3, 3))))
        self.assertIsNone(find_highest_point(np.empty((0, 0, 3))))

    def test_limits_are_inclusive_and_ties_use_first_pixel(self):
        xyz = np.array([[[0, 0, 700], [0, 0, 700], [0, 0, 1700]]])
        self.assertEqual(find_highest_point(xyz)[:2], (0, 0))
        self.assertEqual(find_highest_point(xyz, min_z=800)[:2], (0, 2))

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            find_highest_point(np.zeros((4, 3)))
        for min_z, max_z in [(0, 1700), (1700, 700), (700, np.inf), (np.nan, 1700)]:
            with self.subTest(min_z=min_z, max_z=max_z), self.assertRaises(ValueError):
                find_highest_point(np.zeros((1, 1, 3)), min_z, max_z)


class MarkedImageTests(unittest.TestCase):
    def test_dot_uses_column_then_row_and_preserves_original_colors(self):
        rgba = np.full((60, 100, 4), [24, 90, 180, 255], dtype=np.uint8)
        original = rgba.copy()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "marked.png"
            save_marked_image(rgba, (12, 45, np.array([0, 0, 900])), path)
            with Image.open(path) as image:
                self.assertEqual(image.size, (100, 60))
                self.assertEqual(image.getpixel((45, 12)), (255, 0, 0))
                self.assertEqual(image.getpixel((52, 12)), (255, 255, 255))
                self.assertEqual(image.getpixel((12, 45)), (24, 90, 180))
        np.testing.assert_array_equal(rgba, original)

    def test_no_valid_point_saves_image_without_a_dot(self):
        rgba = np.full((20, 30, 4), [24, 90, 180, 255], dtype=np.uint8)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "unmarked.png"
            save_marked_image(rgba, None, path)
            with Image.open(path) as image:
                np.testing.assert_array_equal(np.asarray(image), rgba[:, :, :3])

    def test_dot_at_image_edge_is_clipped_without_moving_its_center(self):
        rgba = np.zeros((20, 30, 4), dtype=np.uint8)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "edge.png"
            save_marked_image(rgba, (0, 0, np.array([0, 0, 900])), path)
            with Image.open(path) as image:
                self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
                self.assertEqual(image.getpixel((20, 10)), (0, 0, 0))


class FrameAnalysisTests(unittest.TestCase):
    @staticmethod
    def frame(xyz, rgba):
        frame = MagicMock()
        data = {"xyz": np.asarray(xyz), "rgba_srgb": np.asarray(rgba, dtype=np.uint8)}
        frame.point_cloud.return_value.copy_data.side_effect = data.__getitem__
        return frame

    def test_frame_result_and_report_with_reference_height(self):
        frame = self.frame([[[10, 20, 850]]], [[[24, 90, 180, 255]]])
        result, rgba = highest_point_of_frame(frame)
        self.assertEqual(result[:2], (0, 0))
        self.assertEqual(rgba.shape, (1, 1, 4))
        self.assertIn("height=250.00 mm", describe(result, 700, 1700, reference_z=1100))
        self.assertIn("No valid points", describe(None, 700, 1700))

    def test_rejects_misaligned_color_and_point_cloud(self):
        frame = self.frame([[[0, 0, 900]]], np.zeros((2, 3, 4)))
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            highest_point_of_frame(frame)

    def test_main_analyses_every_zdf_in_folder_without_a_camera(self):
        frame = self.frame([[[0, 0, 900]]], [[[24, 90, 180, 255]]])
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in ["b.zdf", "a.zdf", "a.png"]:
                (folder / name).touch()
            image_dir = folder / "marked"
            with (
                patch("zivid.Application"),
                patch("zivid.Frame") as load,
                redirect_stdout(io.StringIO()) as output,
            ):
                load.return_value.__enter__.return_value = frame
                self.assertEqual(main([str(folder), "--image-dir", str(image_dir)]), 0)
            self.assertEqual([call.args[0].name for call in load.call_args_list], ["a.zdf", "b.zdf"])
            self.assertIn("a.zdf: pixel(row=0, col=0)", output.getvalue())
            self.assertEqual(sorted(p.name for p in image_dir.iterdir()), ["a_highest.png", "b_highest.png"])

    def test_rejects_invalid_command_line_values(self):
        for argv in [
            [], ["x.zdf", "--min-z", "nan"], ["x.zdf", "--max-z", "inf"],
            ["x.zdf", "--min-z", "0"], ["x.zdf", "--min-z", "1800"],
        ]:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_arguments(argv)


if __name__ == "__main__":
    unittest.main()