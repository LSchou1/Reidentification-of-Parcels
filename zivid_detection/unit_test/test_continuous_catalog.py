"""Hardware-independent checks for the greyscale-triggered recorder."""

from contextlib import chdir, redirect_stderr, redirect_stdout
from concurrent.futures import Future
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from continuous_catalog import (Console, capture_loop, changed_fraction, load_background, main,
                                parse_arguments, run, validate_settings, wait_for_parcel, wait_for_stop)


class ContinuousCatalogTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)
        self.args = parse_arguments(["--output-dir", str(self.output), "--count", "3", "--interval", "0"])
        self.settings = SimpleNamespace(
            color=SimpleNamespace(sampling=SimpleNamespace(color="rgb")),
            sampling=SimpleNamespace(color="rgb"), save=MagicMock())
        self.reference = np.full((100, 120), 100, np.uint8)

    def test_default_live_settings_load_outside_the_module_working_directory(self):
        import zivid
        from capture_sequence import load_capture_settings

        with chdir(self.output), zivid.Application():
            args = parse_arguments([])
            validate_settings(load_capture_settings(args.settings))
            validate_settings(load_capture_settings(args.greyscale_settings), greyscale=True)

    def frame(self):
        frame = MagicMock()
        frame.__enter__.return_value = frame
        return frame

    def capture(self, frames, stop_requested=lambda: False):
        camera = MagicMock()
        camera.capture_2d_3d.side_effect = frames
        with patch("continuous_catalog.capture_mode", return_value="2D+3D"), \
                redirect_stdout(io.StringIO()) as output:
            count = capture_loop(camera, self.settings, self.args, stop_requested)
        return camera, count, output.getvalue()

    def test_background_trigger_rejects_noise_and_small_changes_but_detects_parcel(self):
        rng = np.random.default_rng(42)
        for size, expected in [(0, False), (2, False), (25, True)]:
            grey = self.reference.astype(np.int16) + rng.integers(-4, 5, self.reference.shape)
            grey = grey.astype(np.uint8)
            grey[20:20 + size, 30:30 + size] = 180
            rgba = cv2.cvtColor(grey, cv2.COLOR_GRAY2RGBA)
            with self.subTest(size=size):
                self.assertEqual(changed_fraction(self.reference, rgba) >= 0.01, expected)
        with self.assertRaisesRegex(ValueError, "does not match"):
            changed_fraction(self.reference, np.zeros((90, 120, 4), np.uint8))

    def test_trigger_needs_consecutive_frames_above_fraction(self):
        changes = [0, 30, 0, 30, 30, 30]  # side of a changed square; 30x30 = 7.5% of 100x120
        frames = [self.frame() for _ in changes]
        camera = MagicMock()
        camera.capture_2d.side_effect = frames
        for frame, size in zip(frames, changes):
            image = cv2.cvtColor(self.reference.copy(), cv2.COLOR_GRAY2RGBA)
            image[10:10 + size, 10:10 + size, :3] = 200
            frame.image_rgba_srgb.return_value.copy_data.return_value = image
        with redirect_stdout(io.StringIO()):
            self.assertTrue(wait_for_parcel(camera, "grey", self.reference, lambda: False, 0.05, 2))
        self.assertEqual(camera.capture_2d.call_count, 5)  # single spike at frame 2 is ignored

    def test_loads_latest_background_and_rejects_missing_or_unreadable_images(self):
        path = self.output / "reference.png"
        image = np.full((100, 120, 4), 100, np.uint8)
        self.assertTrue(cv2.imwrite(str(path), image))
        with redirect_stdout(io.StringIO()):
            np.testing.assert_array_equal(load_background(self.output), self.reference)
        invalid = self.output / "bad.png"
        invalid.write_bytes(b"not an image")
        for path, message in [(self.output / "missing", "not found"), (invalid, "Cannot read")]:
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, message):
                load_background(path)
        empty = self.output / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "No greyscale"):
            load_background(empty)

    def test_greyscale_frames_close_before_trigger_and_are_never_saved(self):
        frames = [self.frame(), self.frame()]
        camera = MagicMock()
        camera.capture_2d.side_effect = frames
        for index, frame in enumerate(frames):
            image = cv2.cvtColor(self.reference.copy(), cv2.COLOR_GRAY2RGBA)
            if index:
                image[20:60, 30:70, :3] = 180
            frame.image_rgba_srgb.return_value.copy_data.return_value = image
        with redirect_stdout(io.StringIO()):
            self.assertTrue(wait_for_parcel(camera, "grey", self.reference, lambda: False, 0.05, 1))
        self.assertEqual(camera.capture_2d.call_count, 2)
        for frame in frames:
            frame.__exit__.assert_called_once()
            frame.save.assert_not_called()
        camera.capture_2d_3d.assert_not_called()

    def test_enter_during_greyscale_capture_cancels_even_if_a_parcel_is_detected(self):
        frame = self.frame()
        camera = MagicMock()
        camera.capture_2d.return_value = frame
        frame.image_rgba_srgb.return_value.copy_data.return_value = np.full((100, 120, 4), 200, np.uint8)
        with redirect_stdout(io.StringIO()):
            self.assertFalse(wait_for_parcel(camera, "grey", self.reference, MagicMock(side_effect=[False, True])))
        frame.__exit__.assert_called_once()

    def test_saves_every_combined_frame_with_matching_names_and_releases_frames(self):
        frames = [self.frame() for _ in range(3)]
        camera, count, output = self.capture(frames)
        self.assertEqual(count, 3)
        self.assertEqual(camera.capture_2d_3d.call_count, 3)
        stems = set()
        for index, frame in enumerate(frames, 1):
            path = frame.save.call_args.args[0]
            self.assertTrue(path.name.endswith(f"_{index:06d}.zdf"))
            stems.add(path.stem)
            frame.frame_2d.return_value.image_rgba_srgb.return_value.save.assert_called_once_with(
                path.with_suffix(".png"))
            frame.point_cloud.assert_called_once()
            frame.__exit__.assert_called_once()
        self.assertEqual(len(stems), 3)
        self.assertIn("acquired=3, saved=3", output)

    def test_saving_does_not_block_acquisition_and_frame_remains_open(self):
        saving = Event()
        captured_all = Event()
        frames = [self.frame() for _ in range(3)]

        def capture(_settings):
            index = camera.capture_2d_3d.call_count - 1
            if index == 1:
                self.assertTrue(saving.wait(5))
            if index == 2:
                captured_all.set()
            return frames[index]

        def save(_path):
            saving.set()
            self.assertTrue(captured_all.wait(5), "Capture waited for disk saving")
            frames[0].__exit__.assert_not_called()

        frames[0].save.side_effect = save
        camera = MagicMock()
        camera.capture_2d_3d.side_effect = capture
        with patch("continuous_catalog.capture_mode", return_value="2D+3D"), redirect_stdout(io.StringIO()):
            capture_loop(camera, self.settings, self.args, lambda: False)
        for frame in frames:
            frame.__exit__.assert_called_once()

    def test_save_workers_actually_run_in_parallel(self):
        both_saving = Barrier(2, timeout=5)
        self.args.count = 2
        self.args.save_workers = 2
        frames = [self.frame(), self.frame()]
        for frame in frames:
            frame.save.side_effect = lambda _path: both_saving.wait()
        self.capture(frames)

    def test_warns_near_50_but_continues_beyond_it_without_backpressure(self):
        self.args.count = 52
        frames = [self.frame() for _ in range(52)]
        futures = []

        def submit(*_args):
            future = MagicMock()
            future.done.return_value = False
            futures.append(future)
            return future

        with patch("continuous_catalog.ThreadPoolExecutor") as executor, redirect_stderr(io.StringIO()) as errors:
            executor.return_value.__enter__.return_value.submit.side_effect = submit
            camera, count, output = self.capture(frames)
        self.assertEqual(count, 52)
        self.assertEqual(camera.capture_2d_3d.call_count, 52)
        self.assertEqual(executor.call_args.args[0], 8)
        for threshold in (40, 45, 50):
            self.assertIn(f"{threshold} unfinished saves", errors.getvalue())
        self.assertEqual(errors.getvalue().count("Warning:"), 3)
        self.assertIn("acquired=52, saved=52", output)
        for future in futures:
            future.result.assert_called_once()

    def test_reaps_completed_saves_and_resets_backlog_warning(self):
        self.args.count = 81
        futures = []

        def submit(*_args):
            if len(futures) == 40:
                for future in futures:
                    future.set_result(None)
            future = Future()
            futures.append(future)
            if len(futures) == 81:
                for pending in futures:
                    if not pending.done():
                        pending.set_result(None)
            return future

        with patch("continuous_catalog.ThreadPoolExecutor") as executor, redirect_stderr(io.StringIO()) as errors:
            executor.return_value.__enter__.return_value.submit.side_effect = submit
            self.capture([self.frame() for _ in range(81)])
        self.assertEqual(errors.getvalue().count("40 unfinished saves"), 2)
        self.assertNotIn("45 unfinished saves", errors.getvalue())

    def test_save_failure_stops_next_capture_and_no_success_is_reported(self):
        self.args.count = 2
        failed = Future()
        failed.set_exception(OSError("disk full"))
        with patch("continuous_catalog.ThreadPoolExecutor") as executor:
            executor.return_value.__enter__.return_value.submit.return_value = failed
            with self.assertRaisesRegex(OSError, "disk full"):
                self.capture([self.frame()])

    def test_actual_saver_failure_closes_frame_and_other_accepted_frames(self):
        self.args.count = 2
        frames = [self.frame(), self.frame()]
        acquired_second = Event()

        def fail(_path):
            self.assertTrue(acquired_second.wait(5))
            raise OSError("disk full")

        def captured():
            acquired_second.set()

        frames[0].save.side_effect = fail
        frames[1].point_cloud.side_effect = captured
        with self.assertRaisesRegex(OSError, "disk full"):
            self.capture(frames)
        for frame in frames:
            frame.__exit__.assert_called_once()
        frames[1].save.assert_called_once()

    def test_capture_processing_failure_closes_unsubmitted_frame_and_drains(self):
        frames = [self.frame(), self.frame()]
        frames[1].point_cloud.side_effect = RuntimeError("processing failed")
        with self.assertRaisesRegex(RuntimeError, "processing failed"):
            self.capture(frames)
        frames[0].save.assert_called_once()
        frames[1].save.assert_not_called()
        for frame in frames:
            frame.__exit__.assert_called_once()

    def test_enter_stops_after_current_capture_and_drains_before_return(self):
        self.args.count = 0
        frame = self.frame()
        stop = Event()
        frame.point_cloud.side_effect = stop.set
        camera, count, output = self.capture([frame], stop.is_set)
        self.assertEqual(count, 1)
        self.assertEqual(camera.capture_2d_3d.call_count, 1)
        frame.save.assert_called_once()
        frame.__exit__.assert_called_once()
        self.assertIn("saved=1", output)

    def test_ctrl_c_during_next_acquisition_drains_accepted_save(self):
        frame = self.frame()
        with self.assertRaises(KeyboardInterrupt):
            self.capture([frame, KeyboardInterrupt()])
        frame.save.assert_called_once()
        frame.__exit__.assert_called_once()

    def test_interval_subtracts_capture_work_and_does_not_wait_after_last_frame(self):
        self.args.interval = 0.5
        self.args.count = 2
        with patch("continuous_catalog.time.monotonic", side_effect=[0, 0.2, 0.5, 0.7, 0.8]), \
                patch("continuous_catalog.wait_for_stop", return_value=False) as wait:
            _, _, output = self.capture([self.frame(), self.frame()])
        wait.assert_called_once()
        self.assertAlmostEqual(wait.call_args.args[1], 0.3)
        self.assertIn("mean start interval=0.500s", output)

    def test_unlimited_run_continues_past_30_seconds_until_enter(self):
        self.args.count = 0
        self.args.interval = 0.5
        now = [0.0]
        acquired = [0]
        frames = [self.frame() for _ in range(65)]

        def process():
            acquired[0] += 1
            now[0] += 0.05

        def wait(stop_requested, seconds):
            now[0] += seconds
            return stop_requested()

        for frame in frames:
            frame.point_cloud.side_effect = process
        with patch("continuous_catalog.time.monotonic", side_effect=lambda: now[0]), \
                patch("continuous_catalog.wait_for_stop", side_effect=wait), redirect_stderr(io.StringIO()):
            camera, count, output = self.capture(frames, lambda: acquired[0] >= 65)
        self.assertEqual(count, 65)
        self.assertEqual(camera.capture_2d_3d.call_count, 65)
        self.assertGreaterEqual(now[0], 32)
        self.assertIn("mean start interval=0.500s", output)
        self.assertIn("acquired=65, saved=65", output)

    def test_stop_wait_checks_input_without_sleeping_the_entire_interval(self):
        with patch("continuous_catalog.time.sleep") as sleep, \
                patch("continuous_catalog.time.monotonic", side_effect=[0, 0.01]):
            self.assertTrue(wait_for_stop(MagicMock(side_effect=[False, True]), 0.5))
        sleep.assert_called_once_with(0.02)

    def test_each_triggered_run_and_cancel_requires_a_fresh_enter(self):
        console = MagicMock()
        events = []

        def enter():
            if console.wait_for_enter.call_count == 4:
                raise KeyboardInterrupt
            events.append("enter")

        def armed(*_args):
            events.append("armed")
            return arm.call_count > 1

        console.wait_for_enter.side_effect = enter
        with patch("continuous_catalog.wait_for_parcel") as arm, \
                patch("continuous_catalog.capture_loop", side_effect=lambda *args: events.append("drained")) as capture:
            arm.side_effect = armed
            with self.assertRaises(KeyboardInterrupt):
                run("camera", "rgb", "grey", self.reference, self.args, console)
        self.assertEqual(events, ["enter", "armed", "enter", "armed", "drained", "enter", "armed", "drained"])
        self.assertEqual(capture.call_count, 2)

    def test_console_discards_old_enter_before_presenting_next_ready_prompt(self):
        console = Console.__new__(Console)
        with patch.object(console, "stop_requested", side_effect=[True, False, True]) as stop, \
                patch("continuous_catalog.time.sleep") as sleep, redirect_stdout(io.StringIO()):
            console.wait_for_enter()
        self.assertEqual(stop.call_count, 3)
        sleep.assert_called_once()

    def test_two_full_triggered_runs_drain_and_use_distinct_filenames(self):
        self.args.count = 1
        self.args.trigger_frames = 1
        camera = MagicMock()
        grey_frames = [self.frame(), self.frame()]
        rgb_frames = [self.frame(), self.frame()]
        for frame in grey_frames:
            frame.image_rgba_srgb.return_value.copy_data.return_value = np.full((100, 120, 4), 200, np.uint8)
        camera.capture_2d.side_effect = grey_frames
        camera.capture_2d_3d.side_effect = rgb_frames
        console = MagicMock()
        console.stop_requested.return_value = False

        def ready():
            completed = console.wait_for_enter.call_count - 1
            self.assertEqual(camera.capture_2d.call_count, completed)
            self.assertEqual(camera.capture_2d_3d.call_count, completed)
            for frame in rgb_frames[:completed]:
                frame.save.assert_called_once()
                frame.__exit__.assert_called_once()
            if completed == 2:
                raise KeyboardInterrupt

        console.wait_for_enter.side_effect = ready
        with patch("continuous_catalog.capture_mode", return_value="2D+3D"), redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                run(camera, self.settings, "grey", self.reference, self.args, console)
        paths = [frame.save.call_args.args[0] for frame in rgb_frames]
        self.assertNotEqual(paths[0], paths[1])
        self.assertTrue(all(path.name.endswith("_000001.zdf") for path in paths))
        for frame in grey_frames:
            frame.__exit__.assert_called_once()
            frame.save.assert_not_called()

    def test_noninteractive_input_is_an_explicit_failure(self):
        with patch("continuous_catalog.sys.stdin") as stdin, redirect_stderr(io.StringIO()) as errors:
            stdin.closed = False
            stdin.isatty.return_value = False
            self.assertEqual(main([]), 1)
        self.assertIn("interactive Windows terminal", errors.getvalue())

    def test_invalid_cli_and_settings(self):
        with redirect_stderr(io.StringIO()):
            for arguments in [["--count", "-1"], ["--interval", "nan"], ["--save-workers", "0"],
                              ["--save-workers", "17"], ["--queue-size", "50"], ["--workers", "8"]]:
                with self.subTest(arguments=arguments), self.assertRaises(SystemExit):
                    parse_arguments(arguments)
        with patch("continuous_catalog.capture_mode", return_value="2D"):
            with self.assertRaisesRegex(ValueError, "combined"):
                validate_settings(self.settings)
            with self.assertRaisesRegex(ValueError, "greyscale"):
                validate_settings(self.settings, greyscale=True)
            grey = SimpleNamespace(sampling=SimpleNamespace(color="grayscale"))
            validate_settings(grey, greyscale=True)
        self.settings.color.sampling.color = "grayscale"
        with patch("continuous_catalog.capture_mode", return_value="2D+3D"):
            with self.assertRaisesRegex(ValueError, "RGB"):
                validate_settings(self.settings)


if __name__ == "__main__":
    unittest.main()
