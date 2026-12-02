"""Capture every standstill case of the camera-settings test in one run.

Mirrors capture_sequence.py with only the settings changing between cases:
connect once and wait for Enter, then for each case load its settings, take
four unsaved warm-up captures and save --count PNG/ZDF pairs in
<output-root>\\<case>\\standstill. Order: baseline, the six variants in random
order, then the baseline repeat. Keep the scene completely still throughout.
"""

import argparse
from ipaddress import IPv4Address
from pathlib import Path
import random
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from capture_sequence import (  # noqa: E402
    MAX_SAVE_WORKERS, capture_loop, capture_mode, connect_camera, load_capture_settings,
    nonnegative_number, warm_up,
)

SETTINGS_DIR = HERE / "settings"
BASELINE = "00-baseline"
REPEAT = "07-baseline-repeat"


def run_order(rng=random):
    """(case name, settings file) pairs: baseline, shuffled variants, baseline repeat."""
    variants = sorted(path.stem for path in SETTINGS_DIR.glob("*.yml") if path.stem != BASELINE)
    shuffled = rng.sample(variants, len(variants))
    cases = [BASELINE, *shuffled, REPEAT]
    return [(case, SETTINGS_DIR / f"{BASELINE if case == REPEAT else case}.yml") for case in cases]


def parse_arguments(argv=None, *, description=__doc__, default_count=3):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", type=IPv4Address, default="172.28.60.5", help="Camera IPv4 address")
    parser.add_argument(
        "--count", type=int, default=default_count, help=f"Saved captures per case (default: {default_count})",
    )
    parser.add_argument(
        "--interval", type=nonnegative_number, default=0.2,
        help="Target seconds between capture starts (default: 0.2)",
    )
    parser.add_argument(
        "--save-workers", type=int, default=4,
        help=f"Parallel save threads, 1-{MAX_SAVE_WORKERS} (default: 4)",
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=HERE.parents[2] / "data" / "zivid" / "experiments" / "camera_settings" / "captures",
        help="Folder holding cases (default: data/zivid/experiments/camera_settings/captures in the repository)",
    )
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error("--count must be at least 1")
    if not 1 <= args.save_workers <= MAX_SAVE_WORKERS:
        parser.error(f"--save-workers must be between 1 and {MAX_SAVE_WORKERS}")
    return args


def wait_for_enter(prompt):
    """Return False (after explaining) when stdin is closed instead of an Enter press."""
    try:
        input(prompt)
    except EOFError:
        print("\nCannot start: input closed before Enter. Run in an interactive terminal.", file=sys.stderr)
        return False
    return True


def main(argv=None):
    return run_cases(parse_arguments(argv), condition="standstill", prompt_each_case=False)


def run_cases(args, *, condition, prompt_each_case):
    """Capture every case into <output-root>/<case>/<condition>.

    With prompt_each_case, Enter is awaited after each case's warm-up (moving
    scene); otherwise once before the first warm-up (still scene).
    """
    order = run_order()
    outputs = {case: args.output_root / case / condition for case, _ in order}
    used = [path for path in outputs.values() if path.is_dir() and any(path.iterdir())]
    if used:
        print(
            f"Output folder already contains files: {used[0]}\n"
            "Use a fresh --output-root (e.g. data\\zivid\\experiments\\camera_settings\\captures\\rerun-01) to avoid mixing runs.",
            file=sys.stderr,
        )
        return 1

    try:
        import zivid
    except ImportError as error:
        print(f"Cannot load Zivid: {error}. Install matching Zivid SDK/Python versions; see README.md.", file=sys.stderr)
        return 1

    print("Run order (record in results.csv): " + ", ".join(case for case, _ in order), flush=True)
    try:
        with zivid.Application() as app:
            cases = []
            for case, path in order:
                settings = load_capture_settings(path)
                cases.append((case, path, settings, capture_mode(settings)))
            print(f"Connecting to {args.ip}...", flush=True)
            with connect_camera(app, zivid.CameraAddress(str(args.ip))) as camera:
                print(camera.info, flush=True)
                if not prompt_each_case and not wait_for_enter(
                    "Position the scene and keep it still. Press Enter to start (Ctrl+C to cancel): "
                ):
                    return 1
                for number, (case, path, settings, mode) in enumerate(cases, start=1):
                    print(f"\n=== Case {number}/{len(cases)}: {case} ({path.name}, {mode}) ===", flush=True)
                    warm_up(camera, settings, mode)
                    if prompt_each_case and not wait_for_enter(
                        f"Reset the scene and start the conveyor. Press Enter to capture {case} (Ctrl+C to cancel): "
                    ):
                        return 1
                    capture_loop(camera, settings, SimpleNamespace(
                        count=args.count, interval=args.interval,
                        save_workers=args.save_workers, output_dir=outputs[case],
                    ))
    except KeyboardInterrupt:
        print("\nStopped. Completed files are kept; the current case may be incomplete.")
        return 130
    except (RuntimeError, OSError, ValueError) as error:
        print(f"Capture failed: {error}", file=sys.stderr)
        print("Check the settings files, disk space, power/network, and close Zivid Studio.", file=sys.stderr)
        return 1
    print(f"\nAll {condition} cases saved. Run order: " + ", ".join(case for case, _ in order), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
