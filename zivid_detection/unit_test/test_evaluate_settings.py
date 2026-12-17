"""Checks for the image metrics and the verdict rule in the camera-settings evaluation."""

import importlib.util
from pathlib import Path
import unittest

import cv2
import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "camera_settings" / "evaluate_settings.py"
spec = importlib.util.spec_from_file_location("evaluate_settings", SCRIPT)
evaluate_settings = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_settings)


def text_like(size=200, seed=0):
    """Random black/white blocks: a stand-in for printed label detail."""
    blocks = np.random.default_rng(seed).integers(0, 2, (size // 8, size // 8)).astype(np.float32)
    return cv2.resize(blocks * 200 + 30, (size, size), interpolation=cv2.INTER_NEAREST)


class MetricTests(unittest.TestCase):
    def test_saturation_counts_any_clipped_channel(self):
        rgb = np.full((10, 10, 3), 100, np.uint8)
        rgb[0, :, 0] = 255  # 10 % of the pixels clip in red only
        metrics = evaluate_settings.exposure_metrics(rgb)
        self.assertAlmostEqual(metrics["saturated_pct"], 10.0)
        self.assertAlmostEqual(metrics["clipped_pct"], 10.0)
        self.assertEqual(metrics["dark_pct"], 0.0)

    def test_sharpness_drops_with_blur_but_not_with_brightness(self):
        sharp = text_like()
        value = evaluate_settings.sharpness(sharp)
        self.assertLess(evaluate_settings.sharpness(cv2.GaussianBlur(sharp, (0, 0), 2.0)), 0.5 * value)
        self.assertAlmostEqual(evaluate_settings.sharpness(sharp * 0.5), value, places=3)

    def test_channel_shift_measures_offset_along_belt(self):
        gray = text_like().astype(np.uint8)
        static = np.dstack([gray, gray, gray])
        moved = np.dstack([gray, gray, np.roll(gray, 3, axis=0)])  # blue lags 3 px along y
        dx, dy = evaluate_settings.channel_shift(static)
        self.assertLess(abs(dx) + abs(dy), 0.1)
        dx, dy = evaluate_settings.channel_shift(moved)
        self.assertAlmostEqual(abs(dy), 3.0, delta=0.3)
        self.assertLess(abs(dx), 0.3)

    def test_temporal_snr_is_mean_over_noise_on_paper(self):
        rng = np.random.default_rng(1)
        paper = np.full((3, 40, 40), 200.0)
        snr = evaluate_settings.temporal_snr(paper + rng.normal(0, 4, paper.shape))
        self.assertAlmostEqual(snr, 50.0, delta=3.0)


class VerdictTests(unittest.TestCase):
    def summary(self, case="05-exposure-down", condition="standstill", **values):
        s = {"case": case, "condition": condition, "labels_overexposed": 0, "label_rois": 7,
             "paired_sharpness_ratio": 1.0, "paired_sharpness_ratio_ci_high": 1.0,
             "barcodes_decoded_per_frame": 4.0, "barcodes_decoded_ci_high": 4.0,
             "barcode_false_candidates_per_frame": 2.0, "acquisition_ms_vs_baseline_pct": 0.0,
             "acquisition_ms_drift_pct": 0.5}
        s.update(values)
        return s

    def verdict(self, **values):
        base, repeat = self.summary(case="00-baseline"), self.summary(case="07-baseline-repeat")
        return evaluate_settings.verdict(self.summary(**values), base, repeat)

    def test_small_measurable_loss_is_a_tie(self):
        self.assertEqual(self.verdict(paired_sharpness_ratio=0.97, paired_sharpness_ratio_ci_high=0.975,
                                      acquisition_ms_vs_baseline_pct=-4.0), "not worse, faster")

    def test_relevant_loss_and_false_candidates_are_worse(self):
        result = self.verdict(paired_sharpness_ratio=0.9, paired_sharpness_ratio_ci_high=0.94,
                              barcode_false_candidates_per_frame=15.0, acquisition_ms_vs_baseline_pct=15.0)
        self.assertTrue(result.startswith("worse (slower)"), result)
        self.assertIn("label sharpness", result)
        self.assertIn("false barcode candidates", result)


class PositionRatioTests(unittest.TestCase):
    def test_moving_sharpness_is_compared_within_the_same_quadrant(self):
        def labels(case, counts):
            # left labels are twice as sharp as right labels, in every case
            return [{"case": case, "condition": "moving", "roi_kind": "label", "position": position,
                     "sharpness": 2.0 if position.endswith("L") else 1.0}
                    for position, n in counts.items() for _ in range(n)]

        rows = labels("00-baseline", {"TL": 8, "TR": 20}) + labels("04-gain-up", {"TL": 2, "TR": 20})
        ratios = evaluate_settings.position_ratios(rows, "04-gain-up")
        self.assertEqual(ratios, [1.0] * 22)

    def test_moving_verdict_uses_the_quadrant_matched_ratio(self):
        values = {"condition": "moving", "label_rb_shift_y_px_ci_low": 3.8, "label_rb_shift_y_px_ci_high": 3.9,
                  "position_sharpness_ratio": 1.0, "position_sharpness_ratio_ci_high": 1.05}
        tests = VerdictTests()
        base = tests.summary(case="00-baseline", **values)
        repeat = tests.summary(case="07-baseline-repeat", **values)
        tie = tests.summary(**{**values, "position_sharpness_ratio": 0.97, "position_sharpness_ratio_ci_high": 1.02})
        loss = tests.summary(**{**values, "position_sharpness_ratio": 0.85, "position_sharpness_ratio_ci_high": 0.9})
        self.assertEqual(evaluate_settings.verdict(tie, base, repeat), "not worse, same time")
        self.assertIn("label sharpness -15.0 % (same quadrant)", evaluate_settings.verdict(loss, base, repeat))


if __name__ == "__main__":
    unittest.main()
