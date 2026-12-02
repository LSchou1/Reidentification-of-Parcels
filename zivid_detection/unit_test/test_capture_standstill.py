"""Camera-independent checks for the relocated camera-settings experiment scripts."""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import zivid

SCRIPTS = Path(__file__).resolve().parents[1] / "experiments" / "camera_settings"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # capture_moving must import this same capture_standstill
    spec.loader.exec_module(module)
    return module


capture_standstill = load_script("capture_standstill")
capture_moving = load_script("capture_moving")


class CaptureStandstillTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def run_script(self, main):
        """Run main with a mocked camera; return the ordered enter/warm/save events."""
        events = []
        connection = MagicMock()
        app = zivid.Application()  # loading the real settings files needs a live Application
        self.addCleanup(app.release)
        with (
            patch("zivid.Application"),
            patch.object(capture_standstill, "connect_camera", return_value=connection),
            patch.object(capture_standstill, "warm_up",
                         side_effect=lambda _c, settings, _m: events.append(("warm", settings))),
            patch.object(capture_standstill, "capture_loop",
                         side_effect=lambda _c, settings, args: events.append(("save", settings, args))),
            patch("builtins.input", side_effect=lambda _p: events.append(("enter",)) or ""),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["--output-root", str(self.root)]), 0)
        return events

    def check_cases(self, saves, condition, count):
        cases = [args.output_dir.parent.name for _, _, args in saves]
        self.assertEqual(cases[0], "00-baseline")
        self.assertEqual(cases[-1], "07-baseline-repeat")
        self.assertEqual(sorted(cases[1:-1]), [path.stem for path in sorted(capture_standstill.SETTINGS_DIR.glob("0[1-6]*.yml"))])
        for case, (_, _, args) in zip(cases, saves):
            self.assertEqual(args.output_dir, self.root / case / condition)
            self.assertEqual((args.count, args.interval, args.save_workers), (count, 0.5, 4))
        self.assertEqual(saves[0][1].color.acquisitions[0].exposure_time,
                         saves[-1][1].color.acquisitions[0].exposure_time)

    def test_standstill_waits_once_then_warms_up_and_captures_each_case(self):
        events = self.run_script(capture_standstill.main)
        self.assertEqual(events[0], ("enter",))
        saves = events[2::2]
        for warm, save in zip(events[1::2], saves):
            self.assertEqual(warm, ("warm", save[1]))
        self.assertEqual(len(events), 1 + 2 * 8)
        self.check_cases(saves, "standstill", 3)

    def test_moving_waits_for_enter_after_each_warm_up(self):
        events = self.run_script(capture_moving.main)
        saves = events[2::3]
        for index, save in enumerate(saves):
            self.assertEqual(events[3 * index:3 * index + 2], [("warm", save[1]), ("enter",)])
        self.assertEqual(len(events), 3 * 8)
        self.check_cases(saves, "moving", 30)

    def test_refuses_to_mix_with_existing_captures_before_connecting(self):
        old = self.root / "05-exposure-down" / "standstill"
        old.mkdir(parents=True)
        (old / "old.png").touch()
        with (
            patch.object(capture_standstill, "connect_camera") as connect,
            redirect_stderr(io.StringIO()) as errors,
        ):
            self.assertEqual(capture_standstill.main(["--output-root", str(self.root)]), 1)
        connect.assert_not_called()
        self.assertIn("already contains files", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
