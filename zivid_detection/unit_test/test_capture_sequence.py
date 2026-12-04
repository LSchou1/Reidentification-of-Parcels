"""Camera-independent checks for automatic capture modes and queued saving."""

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, get_ident
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import zivid

from capture_sequence import (
    capture_loop, capture_mode, choose_capture_settings, connect_camera,
    load_capture_settings, main, parse_arguments, run,
)


class CaptureSequenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output_dir = Path(self.directory.name) / "captures"
        self.camera = MagicMock()
        self.frame = self.camera.capture_2d_3d.return_value.__enter__.return_value
        self.settings = MagicMock()

    def arguments(self, *argv):
        return parse_arguments(["--output-dir", str(self.output_dir), *argv])

    def test_saves_exact_count_of_matching_png_zdf_pairs_and_settings_without_sleep(self):
        args = self.arguments("--count", "3")
        with patch("capture_sequence.time.sleep") as sleep, redirect_stdout(io.StringIO()):
            capture_loop(self.camera, self.settings, args)
        self.assertTrue(self.output_dir.is_dir())
        self.assertEqual(self.camera.capture_2d_3d.call_count, 3)
        for call in self.camera.capture_2d_3d.call_args_list:
            self.assertEqual(call.args, (self.settings,))
        self.assertEqual(self.camera.capture_2d_3d.return_value.__exit__.call_count, 3)
        zdf_paths = [call.args[0] for call in self.frame.save.call_args_list]
        png_paths = [call.args[0] for call in self.frame.frame_2d.return_value.image_rgba_srgb.return_value.save.call_args_list]
        self.assertEqual(len(set(zdf_paths)), 3)
        self.assertEqual([path.stem for path in png_paths], [path.stem for path in zdf_paths])
        self.assertEqual([path.suffix for path in png_paths], [".png"] * 3)
        for path in zdf_paths:
            self.assertEqual(path.parent, self.output_dir)
            self.assertEqual(path.suffix, ".zdf")
        settings_path = self.settings.save.call_args.args[0]
        self.assertEqual(settings_path.parent, self.output_dir)
        self.assertEqual(settings_path.suffix, ".yml")
        self.frame.settings.save.assert_called_once_with(settings_path)
        sleep.assert_not_called()

    def test_interval_accounts_for_capture_and_queue_time_without_sleeping_after_last_frame(self):
        args = self.arguments("--count", "2", "--interval", "1")
        with (
            patch("capture_sequence.time.monotonic", side_effect=[0.0, 0.25, 1.0, 2.4]),
            patch("capture_sequence.time.sleep") as sleep,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as errors,
        ):
            capture_loop(self.camera, self.settings, args)
        sleep.assert_called_once_with(0.75)
        self.assertIn("cannot maintain 1s interval", errors.getvalue())

    def test_single_mode_saves_only_its_output_and_passes_the_open_frame_to_callback(self):
        color = zivid.Settings2D(acquisitions=[zivid.Settings2D.Acquisition()])
        for settings, method, suffix in [
            (color, "capture_2d", ".png"),
            (zivid.Settings(color=color), "capture_2d", ".png"),
            (zivid.Settings(acquisitions=[zivid.Settings.Acquisition()]), "capture_3d", ".zdf"),
        ]:
            with self.subTest(method=method, settings_type=type(settings).__name__):
                camera = MagicMock()
                context = getattr(camera, method).return_value
                context.__enter__.return_value = context
                seen = []

                def on_frame(frame, path):
                    context.__exit__.assert_not_called()
                    self.assertIs(frame, context)
                    self.assertEqual(path.suffix, suffix)
                    seen.append(path)

                with redirect_stdout(io.StringIO()) as output:
                    capture_loop(camera, settings, self.arguments("--count", "1"), on_frame=on_frame)
                getattr(camera, method).assert_called_once_with(settings)
                camera.capture_2d_3d.assert_not_called()
                context.frame_2d.assert_not_called()
                context.__exit__.assert_called_once()
                self.assertEqual(len(seen), 1)
                if suffix == ".png":
                    camera.capture_3d.assert_not_called()
                    context.point_cloud.assert_not_called()
                    context.save.assert_not_called()
                    context.image_rgba_srgb.return_value.save.assert_called_once_with(seen[0])
                    self.assertIn("saved 1 PNGs", output.getvalue())
                else:
                    camera.capture_2d.assert_not_called()
                    context.point_cloud.assert_called_once_with()
                    context.save.assert_called_once_with(seen[0])
                    context.image_rgba_srgb.assert_not_called()
                    self.assertIn("saved 1 ZDFs", output.getvalue())

    def test_separate_runs_do_not_reuse_paths_even_with_same_clock_time(self):
        args = self.arguments("--count", "1")
        with patch("capture_sequence.datetime") as clock, redirect_stdout(io.StringIO()):
            clock.now.return_value = datetime(2026, 11, 13, 15, 0, 0)
            capture_loop(self.camera, self.settings, args)
            capture_loop(self.camera, self.settings, args)
        paths = [call.args[0] for call in self.frame.save.call_args_list]
        self.assertEqual(len(set(paths)), 2)

    def test_unlimited_mode_continues_until_interrupted(self):
        args = self.arguments("--count", "0")
        self.camera.capture_2d_3d.side_effect = [
            self.camera.capture_2d_3d.return_value,
            self.camera.capture_2d_3d.return_value,
            KeyboardInterrupt,
        ]
        with redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            capture_loop(self.camera, self.settings, args)
        self.assertEqual(self.frame.save.call_count, 2)

    def test_missing_color_or_save_failure_stops_without_reporting_success(self):
        args = self.arguments("--count", "2")
        for missing_color in [True, False]:
            with self.subTest(missing_color=missing_color):
                self.camera.reset_mock()
                self.frame.frame_2d.return_value = None if missing_color else MagicMock()
                self.frame.save.side_effect = OSError("Disk full")
                with redirect_stdout(io.StringIO()) as output, self.assertRaises((RuntimeError, OSError)):
                    capture_loop(self.camera, self.settings, args)
                self.assertIn(self.camera.capture_2d_3d.call_count, (1, 2))
                self.assertNotIn("Capture 1/", output.getvalue())
                self.assertNotIn("Finished", output.getvalue())
                if missing_color:
                    self.frame.save.assert_not_called()

    def test_captures_continue_while_saving_is_blocked_and_frames_stay_open(self):
        saving = Event()
        captured_all = Event()
        contexts = [MagicMock() for _ in range(3)]
        frames = [context.__enter__.return_value for context in contexts]
        capture_thread = get_ident()
        seen = []

        def capture(_settings):
            index = self.camera.capture_2d_3d.call_count - 1
            if index == 1:
                self.assertTrue(saving.wait(5), "Saver did not start")
            if index == 2:
                captured_all.set()
            return contexts[index]

        def slow_save(_path):
            saving.set()
            self.assertTrue(captured_all.wait(5), "Capture waited for saving")
            contexts[0].__exit__.assert_not_called()

        def on_frame(frame, path):
            index = len(seen)
            self.assertNotEqual(get_ident(), capture_thread)
            contexts[index].__exit__.assert_not_called()
            frame.save.assert_called_once_with(path)
            frame.frame_2d.return_value.image_rgba_srgb.return_value.save.assert_called_once()
            seen.append(frame)

        self.camera.capture_2d_3d.side_effect = capture
        frames[0].save.side_effect = slow_save
        with redirect_stdout(io.StringIO()):
            capture_loop(self.camera, self.settings, self.arguments("--count", "3"), on_frame=on_frame)
        self.assertEqual(seen, frames)
        for context in contexts:
            context.__exit__.assert_called_once()

    def test_reports_acquisition_end_before_saving_finishes(self):
        saving_started = Event()
        acquisition_reported = Event()
        contexts = [MagicMock(), MagicMock()]
        message = "All 2 captures acquired. Processing and saving may still be in progress."

        def capture(_settings):
            index = self.camera.capture_2d_3d.call_count - 1
            if index == 1:
                self.assertTrue(saving_started.wait(5), "Saver did not start")
            return contexts[index]

        def slow_save(_path):
            saving_started.set()
            self.assertTrue(acquisition_reported.wait(5), "Acquisition end was not reported before saving")

        def finish_processing():
            self.assertTrue(acquisition_reported.wait(5), "Acquisition end was not reported before processing")

        def report(*args, **kwargs):
            print(*args, **kwargs)
            if args and args[0] == message:
                acquisition_reported.set()

        self.camera.capture_2d_3d.side_effect = capture
        contexts[0].__enter__.return_value.save.side_effect = slow_save
        contexts[1].point_cloud.side_effect = finish_processing
        with (
            redirect_stdout(io.StringIO()) as output,
            patch("capture_sequence.print", side_effect=report, create=True),
        ):
            capture_loop(self.camera, self.settings, self.arguments("--count", "2"))
        text = output.getvalue()
        self.assertIn(message, text)
        self.assertLess(text.index(message), text.index("Capture 1/2: saved"))
        self.assertLess(text.index("Capture 2/2: saved"), text.index("Finished: saved"))

    def test_interrupt_drains_buffered_frames_before_propagating(self):
        acquisition_reported = Event()
        contexts = [MagicMock() for _ in range(3)]
        message = "Acquisition stopped; 3 captures queued. Saving may still be in progress."

        def capture(_settings):
            index = self.camera.capture_2d_3d.call_count - 1
            if index == len(contexts):
                raise KeyboardInterrupt
            return contexts[index]

        def slow_save(_path):
            self.assertTrue(acquisition_reported.wait(5), "Acquisition end was not reported before saving")

        def report(*args, **kwargs):
            print(*args, **kwargs)
            if args and args[0] == message:
                acquisition_reported.set()

        self.camera.capture_2d_3d.side_effect = capture
        contexts[0].__enter__.return_value.save.side_effect = slow_save
        with (
            redirect_stdout(io.StringIO()) as output,
            patch("capture_sequence.print", side_effect=report, create=True),
            self.assertRaises(KeyboardInterrupt),
        ):
            capture_loop(self.camera, self.settings, self.arguments("--count", "0"))
        for context in contexts:
            context.__enter__.return_value.save.assert_called_once()
            context.__exit__.assert_called_once()
        self.assertLess(output.getvalue().index(message), output.getvalue().index("Capture 1/unlimited: saved"))
        self.assertNotIn("Finished", output.getvalue())

    def test_save_failure_in_queued_frame_is_raised_and_frame_is_closed(self):
        contexts = [MagicMock() for _ in range(2)]
        self.camera.capture_2d_3d.side_effect = contexts
        contexts[1].__enter__.return_value.save.side_effect = OSError("Disk full")
        with redirect_stdout(io.StringIO()) as output, self.assertRaisesRegex(OSError, "Disk full"):
            capture_loop(self.camera, self.settings, self.arguments("--count", "2"))
        for context in contexts:
            context.__exit__.assert_called_once()
        self.assertNotIn("Capture 2/", output.getvalue())
        self.assertNotIn("Finished", output.getvalue())

    def test_save_workers_save_frames_in_parallel(self):
        both_saving = Barrier(2, timeout=5)
        contexts = [MagicMock() for _ in range(2)]
        for context in contexts:
            context.__enter__.return_value.save.side_effect = lambda _path: both_saving.wait()
        self.camera.capture_2d_3d.side_effect = contexts
        with redirect_stdout(io.StringIO()):
            capture_loop(self.camera, self.settings, self.arguments("--count", "2", "--save-workers", "2"))
        for context in contexts:
            context.__exit__.assert_called_once()

    def test_full_save_queue_makes_capture_wait_for_saving(self):
        events = []
        contexts = [MagicMock() for _ in range(3)]
        for index, context in enumerate(contexts):
            context.__enter__.return_value.save.side_effect = lambda _path, i=index: (
                time.sleep(0.05), events.append(f"saved {i}"))

        def capture(_settings):
            events.append(f"capture {self.camera.capture_2d_3d.call_count - 1}")
            return contexts[self.camera.capture_2d_3d.call_count - 1]

        self.camera.capture_2d_3d.side_effect = capture
        with (
            patch("capture_sequence.MAX_PENDING_FRAMES", 1),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as errors,
        ):
            capture_loop(self.camera, self.settings, self.arguments("--count", "3"))
        self.assertEqual(events, ["capture 0", "saved 0", "capture 1", "saved 1", "capture 2", "saved 2"])
        self.assertEqual(errors.getvalue().count("frames waiting to be saved"), 1)

    def test_rejects_invalid_count_interval_ip_and_save_workers(self):
        self.assertEqual(parse_arguments(["--save-workers", "16"]).save_workers, 16)
        for argv in [
            ["--count", "-1"], ["--count", "1.5"], ["--interval", "-1"],
            ["--interval", "nan"], ["--interval", "inf"], ["--ip", "not-an-ip"],
            ["--save-workers", "0"], ["--save-workers", "17"],
        ]:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_arguments(argv)


class CaptureStartupTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output_dir = Path(self.directory.name) / "captures"
        self.settings = MagicMock()
        self.settings.acquisitions = [object()]
        self.settings.color.acquisitions = [object()]
        self.camera = MagicMock()
        self.connection = MagicMock()
        self.connection.__enter__.return_value = self.camera
        for patcher in (
            patch("zivid.Application"),
            patch("zivid.Settings.load", return_value=self.settings),
            patch("capture_sequence.connect_camera", return_value=self.connection),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def arguments(self):
        return ["--settings", "unused.yml", "--output-dir", str(self.output_dir), "--count", "2"]

    def test_main_warms_up_without_saving_then_waits_for_enter(self):
        frames = [MagicMock() for _ in range(6)]
        for frame in frames:
            frame.__enter__.return_value = frame
        self.camera.capture_2d_3d.side_effect = frames

        def wait_for_enter(_prompt):
            self.assertEqual(self.camera.capture_2d_3d.call_count, 4)
            for frame in frames[:4]:
                frame.point_cloud.assert_called_once_with()
                frame.__exit__.assert_called_once()
                frame.save.assert_not_called()
                frame.frame_2d.assert_not_called()
            self.settings.save.assert_not_called()
            self.assertFalse(self.output_dir.exists())
            return ""

        with patch("builtins.input", side_effect=wait_for_enter) as prompt, redirect_stdout(io.StringIO()):
            self.assertEqual(main(self.arguments()), 0)
        prompt.assert_called_once()
        self.assertEqual(self.camera.capture_2d_3d.call_count, 6)
        for capture in self.camera.capture_2d_3d.call_args_list:
            self.assertEqual(capture.args, (self.settings,))
        for frame in frames[:4]:
            frame.save.assert_not_called()
        for frame in frames[4:]:
            frame.save.assert_called_once()
            frame.frame_2d.return_value.image_rgba_srgb.return_value.save.assert_called_once()
            frame.__exit__.assert_called_once()
        self.assertTrue(self.output_dir.is_dir())
        self.settings.save.assert_called_once()

    def test_cancel_or_closed_input_does_not_start_the_saved_sequence(self):
        for interruption, exit_code in [(KeyboardInterrupt, 130), (EOFError, 1)]:
            with self.subTest(interruption=interruption):
                self.camera.reset_mock()
                frame = self.camera.capture_2d_3d.return_value
                frame.__enter__.return_value = frame
                with (
                    patch("builtins.input", side_effect=interruption) as prompt,
                    patch("capture_sequence.capture_loop") as loop,
                    redirect_stdout(io.StringIO()),
                    redirect_stderr(io.StringIO()) as errors,
                ):
                    self.assertEqual(main(self.arguments()), exit_code)
                self.assertEqual(self.camera.capture_2d_3d.call_count, 4)
                self.assertEqual(frame.__exit__.call_count, 4)
                frame.save.assert_not_called()
                prompt.assert_called_once()
                loop.assert_not_called()
                self.assertFalse(self.output_dir.exists())
                if interruption is EOFError:
                    self.assertIn("input closed", errors.getvalue())

    def test_warmup_failure_is_reported_without_prompting_or_saving(self):
        frame = self.camera.capture_2d_3d.return_value
        frame.__enter__.return_value = frame
        frame.point_cloud.side_effect = RuntimeError("Warm-up processing failed")
        with (
            patch("builtins.input") as prompt,
            patch("capture_sequence.capture_loop") as loop,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as errors,
        ):
            self.assertEqual(main(self.arguments()), 1)
        self.assertIn("Warm-up processing failed", errors.getvalue())
        self.camera.capture_2d_3d.assert_called_once_with(self.settings)
        frame.__exit__.assert_called_once()
        frame.save.assert_not_called()
        prompt.assert_not_called()
        loop.assert_not_called()
        self.assertFalse(self.output_dir.exists())

    def test_programmatic_run_remains_noninteractive_without_warmups(self):
        callback = MagicMock()
        args = parse_arguments(self.arguments())
        with (
            patch("builtins.input") as prompt,
            patch("capture_sequence.capture_loop") as loop,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(run(args, on_frame=callback), 0)
        prompt.assert_not_called()
        self.camera.capture_2d_3d.assert_not_called()
        loop.assert_called_once_with(self.camera, self.settings, args, on_frame=callback)

    def test_single_mode_warmups_use_selected_capture_method(self):
        for settings, method in [
            (zivid.Settings2D(acquisitions=[zivid.Settings2D.Acquisition()]), "capture_2d"),
            (zivid.Settings(acquisitions=[zivid.Settings.Acquisition()]), "capture_3d"),
        ]:
            with (
                self.subTest(method=method),
                patch("capture_sequence.load_capture_settings", return_value=settings),
                patch("capture_sequence.capture_loop") as loop,
                patch("builtins.input", return_value=""),
                redirect_stdout(io.StringIO()) as output,
            ):
                self.camera.reset_mock()
                frame = getattr(self.camera, method).return_value
                frame.__enter__.return_value = frame
                self.assertEqual(main(self.arguments()), 0)
                self.assertEqual(getattr(self.camera, method).call_count, 4)
                self.camera.capture_2d_3d.assert_not_called()
                self.assertEqual(frame.__exit__.call_count, 4)
                frame.save.assert_not_called()
                if method == "capture_2d":
                    frame.point_cloud.assert_not_called()
                    self.camera.capture_3d.assert_not_called()
                    self.assertIn("Capture mode: 2D", output.getvalue())
                else:
                    self.assertEqual(frame.point_cloud.call_count, 4)
                    self.camera.capture_2d.assert_not_called()
                    self.assertIn("Capture mode: 3D", output.getvalue())
                loop.assert_called_once_with(self.camera, settings, unittest.mock.ANY, on_frame=None)


class CaptureSettingsTests(unittest.TestCase):
    def test_loads_sdk_serialized_files_and_detects_all_modes(self):
        color = zivid.Settings2D(acquisitions=[zivid.Settings2D.Acquisition()])
        acquisition = zivid.Settings.Acquisition()
        with TemporaryDirectory() as directory, zivid.Application():
            path = Path(directory) / "settings.yml"
            for settings, expected_mode in [
                (color, "2D"),
                (zivid.Settings(color=color), "2D"),
                (zivid.Settings(acquisitions=[acquisition]), "3D"),
                (zivid.Settings(acquisitions=[acquisition], color=color), "2D+3D"),
            ]:
                with self.subTest(mode=expected_mode, settings_type=type(settings).__name__):
                    settings.save(path)
                    loaded = load_capture_settings(path)
                    self.assertEqual(capture_mode(loaded), expected_mode)
                    self.assertEqual(loaded, settings)

    def test_unloadable_file_reports_both_sdk_errors(self):
        with (
            patch("zivid.Settings.load", side_effect=RuntimeError("Invalid Settings")),
            patch("zivid.Settings2D.load", side_effect=RuntimeError("Invalid Settings2D")),
            self.assertRaisesRegex(ValueError, "Invalid Settings") as error,
        ):
            load_capture_settings(Path("invalid.yml"))
        self.assertIn("Invalid Settings2D", str(error.exception))

    def test_loads_default_or_custom_file_without_overriding_settings(self):
        settings = zivid.Settings(
            acquisitions=[zivid.Settings.Acquisition()],
            color=zivid.Settings2D(acquisitions=[zivid.Settings2D.Acquisition()]),
        )
        settings.processing.filters.outlier.removal.threshold = 20.0
        default_path = Path(__file__).resolve().parents[1] / "configs" / "Fast-Optimized-Defaults.yml"
        for argv, expected_path in [
            ([], default_path),
            (["--settings", "custom.yml"], Path("custom.yml")),
        ]:
            with (
                self.subTest(argv=argv),
                patch("zivid.Application"),
                patch("zivid.Settings.load", return_value=settings) as load,
                patch("capture_sequence.connect_camera"),
                patch("capture_sequence.choose_capture_settings") as choose,
                patch("capture_sequence.capture_loop") as loop,
                patch("builtins.input", return_value=""),
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(main(argv), 0)
                load.assert_called_once_with(expected_path)
                choose.assert_not_called()
                loop.assert_called_once()
                self.assertIs(loop.call_args.args[1], settings)
                self.assertEqual(settings.processing.filters.outlier.removal.threshold, 20.0)

    def test_auto_settings_is_explicit_and_skips_file_loading(self):
        with (
            patch("zivid.Application"),
            patch("zivid.Settings.load") as load,
            patch("capture_sequence.connect_camera") as connect,
            patch("capture_sequence.choose_capture_settings") as choose,
            patch("capture_sequence.capture_loop") as loop,
            patch("builtins.input", return_value=""),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["--auto-settings"]), 0)
            load.assert_not_called()
            choose.assert_called_once_with(connect.return_value.__enter__.return_value)
            self.assertIs(loop.call_args.args[1], choose.return_value)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_arguments(["--auto-settings", "--settings", "custom.yml"])

    def test_invalid_settings_fail_before_connecting_without_auto_fallback(self):
        cases = [
            (None, RuntimeError("Invalid YAML"), "Invalid YAML"),
            (None, OSError("File missing"), "File missing"),
            (zivid.Settings(), None, "at least one 3D acquisition"),
            (
                zivid.Settings(acquisitions=[zivid.Settings.Acquisition()], color=zivid.Settings2D()),
                None, "2D color settings",
            ),
        ]
        for settings, error, message in cases:
            with (
                self.subTest(message=message),
                patch("zivid.Application"),
                patch("zivid.Settings.load", return_value=settings, side_effect=error),
                patch("capture_sequence.connect_camera") as connect,
                patch("capture_sequence.choose_capture_settings") as choose,
                patch("capture_sequence.capture_loop") as loop,
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()) as errors,
            ):
                self.assertEqual(main([]), 1)
                self.assertIn(message, errors.getvalue())
                connect.assert_not_called()
                choose.assert_not_called()
                loop.assert_not_called()

    def test_empty_2d_settings_fail_before_connecting(self):
        with (
            patch("zivid.Application"),
            patch("capture_sequence.load_capture_settings", return_value=zivid.Settings2D()),
            patch("capture_sequence.connect_camera") as connect,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as errors,
        ):
            self.assertEqual(main(["--settings", "empty.yml"]), 1)
        connect.assert_not_called()
        self.assertIn("at least one 2D acquisition", errors.getvalue())

    def test_shared_policy_preserves_suggested_color_or_adds_default_color(self):
        for has_color in [False, True]:
            with self.subTest(has_color=has_color):
                suggested = zivid.Settings()
                if has_color:
                    suggested.color = zivid.Settings2D(
                        acquisitions=[zivid.Settings2D.Acquisition(exposure_time=timedelta(microseconds=5000))]
                    )
                camera = MagicMock()
                with patch("zivid.capture_assistant.suggest_settings", return_value=suggested) as suggest:
                    settings = choose_capture_settings(camera)
                self.assertIs(settings, suggested)
                self.assertIs(suggest.call_args.args[0], camera)
                self.assertEqual(suggest.call_args.args[1].max_capture_time, timedelta(milliseconds=300))
                self.assertTrue(settings.processing.filters.outlier.removal.enabled)
                self.assertEqual(settings.processing.filters.outlier.removal.threshold, 5.0)
                self.assertIsNotNone(settings.color)
                self.assertEqual(len(settings.color.acquisitions), 1)
                if has_color:
                    self.assertEqual(settings.color.acquisitions[0].exposure_time, timedelta(microseconds=5000))

    def test_default_settings_file_is_valid_2d_3d(self):
        with zivid.Application():
            settings = zivid.Settings.load(parse_arguments([]).settings)
        self.assertTrue(settings.acquisitions)
        self.assertTrue(settings.color.acquisitions)


class ConnectCameraTests(unittest.TestCase):
    def test_connects_only_to_discovered_camera_with_requested_ip(self):
        app = MagicMock()
        other_camera, target_camera = MagicMock(), MagicMock()
        other_camera.state.network.ipv4.address = "172.28.60.6"
        target_camera.state.network.ipv4.address = "172.28.60.5"
        app.cameras.return_value = [other_camera, target_camera]
        result = connect_camera(app, SimpleNamespace(value="172.28.60.5"))
        self.assertIs(result, target_camera.connect.return_value)
        target_camera.connect.assert_called_once_with()
        other_camera.connect.assert_not_called()
        app.connect_camera.assert_not_called()

    def test_uses_direct_ip_when_discovery_has_no_match(self):
        app = MagicMock()
        other_camera = MagicMock()
        other_camera.state.network.ipv4.address = "172.28.60.6"
        app.cameras.return_value = [other_camera]
        address = SimpleNamespace(value="172.28.60.5")
        self.assertIs(connect_camera(app, address), app.connect_camera.return_value)
        app.connect_camera.assert_called_once_with(address=address)
        other_camera.connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
