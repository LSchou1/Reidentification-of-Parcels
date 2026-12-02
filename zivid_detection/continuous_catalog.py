"""Record PNG/ZDF pairs after a greyscale background-change trigger.

Enter arms unsaved greyscale monitoring. A parcel starts combined RGB/3D capture;
Enter stops acquisition and drains saves. A fresh Enter arms the next run.
Ctrl+C exits, draining accepted saves. No analysis or cataloging runs here.

Eight background savers run by default. Pending saves are intentionally unlimited:
warnings start at 40 unfinished frames, but acquisition continues even past 50.
Each unfinished frame can retain ~250 MB GPU memory; warnings do not prevent exhaustion.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from ipaddress import IPv4Address
from pathlib import Path
import sys
import time
from uuid import uuid4

import cv2
import numpy as np

from capture_sequence import (MAX_SAVE_WORKERS, _save_capture, capture_frame, capture_mode,
                              choose_capture_settings, connect_camera, load_capture_settings,
                              nonnegative_number, validate_arguments)

TRIGGER_PIXEL_DIFFERENCE = 20
PENDING_WARNING_START = 40
PENDING_WARNING_STEP = 5


def parse_arguments(argv=None):
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", type=IPv4Address, default="172.28.60.5", help="Camera IPv4 address")
    parser.add_argument("--count", type=int, default=0,
                        help="Saved captures per triggered run; 0 records until Enter (default)")
    parser.add_argument("--interval", type=nonnegative_number, default=0.5,
                        help="Target seconds between RGB/3D capture starts (default: 0.5); 0 = back-to-back")
    parser.add_argument("--output-dir", type=Path, default=root.parent / "data" / "zivid" / "raw" / "Results-Live",
                        help="Capture folder (default: data/zivid/raw/Results-Live in the repository)")
    settings = parser.add_mutually_exclusive_group()
    settings.add_argument("--settings", type=Path, default=root / "configs" / "Fast-Optimized-Defaults.yml",
                          help="Combined RGB/3D settings (default: configs/Fast-Optimized-Defaults.yml)")
    settings.add_argument("--auto-settings", dest="settings", action="store_const", const=None,
                          help="Use Capture Assistant instead of the combined settings file")
    parser.add_argument("--greyscale-settings", type=Path, default=root / "configs" / "Grey-Scale-Fast-Capture.yml",
                        help="Greyscale Settings2D file (default: configs/Grey-Scale-Fast-Capture.yml)")
    parser.add_argument("--background", type=Path,
                        default=root.parent / "data" / "zivid" / "raw" / "Test-Captures-EmptyConveyor-Greyscale",
                        help="Empty-belt PNG or folder whose newest PNG is used (default: existing greyscale folder)")
    parser.add_argument("--save-workers", type=int, default=8,
                        help=f"Parallel PNG/ZDF save threads, 1-{MAX_SAVE_WORKERS} (default: 8)")
    parser.add_argument("--trigger-fraction", type=float, default=0.05,
                        help="Share of the image that must differ from the background, 0-1 (default: 0.05 = 5%%)")
    parser.add_argument("--trigger-frames", type=int, default=2,
                        help="Consecutive greyscale frames above --trigger-fraction before recording (default: 2)")
    args = validate_arguments(parser, parser.parse_args(argv))
    if not 1 <= args.save_workers <= MAX_SAVE_WORKERS:
        parser.error(f"--save-workers must be between 1 and {MAX_SAVE_WORKERS}")
    if not 0 < args.trigger_fraction <= 1:
        parser.error("--trigger-fraction must be above 0 and at most 1")
    if args.trigger_frames < 1:
        parser.error("--trigger-frames must be at least 1")
    return args


def load_background(path):
    if path.is_dir():
        candidates = list(path.glob("*.png"))
        if not candidates:
            raise ValueError(f"No greyscale background PNG found in {path}")
        path = max(candidates, key=lambda candidate: candidate.stat().st_mtime)
    if not path.is_file():
        raise ValueError(f"Greyscale background not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read greyscale background: {path}")
    print(f"Greyscale background: {path.resolve()}", flush=True)
    return cv2.GaussianBlur(image, (5, 5), 0)


def changed_fraction(reference, rgba):
    grey = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)
    if grey.shape != reference.shape:
        raise ValueError(f"Greyscale image shape {grey.shape} does not match background {reference.shape}; "
                         "record a reference with the same placement and greyscale settings")
    difference = cv2.absdiff(cv2.GaussianBlur(grey, (5, 5), 0), reference)
    return np.count_nonzero(difference > TRIGGER_PIXEL_DIFFERENCE) / difference.size


def validate_settings(settings, *, greyscale=False):
    if greyscale:
        if capture_mode(settings) != "2D" or settings.sampling.color != "grayscale":
            raise ValueError("The trigger requires greyscale 2D settings")
    else:
        if capture_mode(settings) != "2D+3D":
            raise ValueError("Continuous recording requires combined 2D+3D RGB settings")
        if settings.color.sampling.color not in (None, "rgb") or settings.sampling.color not in (None, "rgb"):
            raise ValueError("Continuous recording requires RGB colour for both 2D and 3D")


class Console:
    def __init__(self):
        if sys.stdin.closed or not sys.stdin.isatty():
            raise ValueError("Run in an interactive Windows terminal; Enter controls require console input")
        import msvcrt

        self.keyboard = msvcrt

    def stop_requested(self):
        enter = False
        while self.keyboard.kbhit():
            key = self.keyboard.getwch()
            if key == "\x03":
                raise KeyboardInterrupt
            if key in ("\x00", "\xe0"):
                self.keyboard.getwch()
            elif key in ("\r", "\n"):
                enter = True
        return enter

    def wait_for_enter(self):
        self.stop_requested()  # Discard Enter pressed while the previous run was draining.
        print("Ready. Press Enter to arm greyscale monitoring (Ctrl+C exits).", flush=True)
        while not self.stop_requested():
            time.sleep(0.02)


def wait_for_stop(stop_requested, seconds):
    deadline = time.monotonic() + seconds
    while True:
        if stop_requested():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.02, remaining))


def wait_for_parcel(camera, settings, reference, stop_requested, threshold=0.05, frames_needed=2):
    print(f"Greyscale armed. Trigger: {threshold:.1%} changed in {frames_needed} consecutive frame(s); "
          "Enter cancels.", flush=True)
    above = 0
    while not stop_requested():
        with capture_frame(camera, settings, "2D") as frame:
            fraction = changed_fraction(reference, frame.image_rgba_srgb().copy_data())
        if stop_requested():
            print(flush=True)
            return False
        above = above + 1 if fraction >= threshold else 0
        # Live readout on one line so the threshold can be tuned against the real belt.
        print(f"\rChanged: {fraction:6.1%} ({above}/{frames_needed})   ", end="", flush=True)
        if above >= frames_needed:
            print(f"\nParcel trigger: {fraction:.1%} changed. Starting RGB/3D capture.", flush=True)
            return True
    print(flush=True)
    return False


def capture_loop(camera, settings, args, stop_requested):
    """Acquire independently of saving; unfinished frames have no configured limit."""
    validate_settings(settings)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex}"
    settings_path = args.output_dir / f"{run_id}_settings.yml"
    settings.save(settings_path)
    pending = set()
    sequence = saved = high_water = overruns = 0
    next_warning = PENDING_WARNING_START
    first_started = last_started = None
    max_interval = 0.0
    print(f"Recording: {args.output_dir.resolve()}, {args.save_workers} save workers. "
          "Enter stops and drains saves; Ctrl+C exits. Pending saves are UNLIMITED.", flush=True)
    with ThreadPoolExecutor(args.save_workers, thread_name_prefix="continuous-save") as saver:
        try:
            while args.count == 0 or sequence < args.count:
                for future in [future for future in pending if future.done()]:
                    pending.remove(future)
                    future.result()
                    saved += 1
                if len(pending) < PENDING_WARNING_START:
                    next_warning = PENDING_WARNING_START
                if stop_requested():
                    break
                started = time.monotonic()
                frame = capture_frame(camera, settings, "2D+3D")
                path = args.output_dir / f"{run_id}_{sequence + 1:06d}.zdf"
                try:
                    # Preserve the shared capture script's acquisition/processing constraint.
                    frame.point_cloud()
                    future = saver.submit(
                        _save_capture, frame, path.with_suffix(".png"), path, settings_path,
                        sequence + 1, args.count, None, "2D+3D", None,
                    )
                except BaseException:
                    with frame:
                        pass
                    raise
                pending.add(future)
                sequence += 1
                if first_started is None:
                    first_started = started
                if last_started is not None:
                    gap = started - last_started
                    max_interval = max(max_interval, gap)
                    overruns += bool(args.interval and gap > args.interval + 0.01)
                last_started = started
                unfinished = sum(not future.done() for future in pending)
                high_water = max(high_water, unfinished)
                if unfinished >= next_warning:
                    print(
                        f"Warning: {unfinished} unfinished saves. Acquisition continues without a limit; "
                        "~50 frames can retain ~12 GB GPU memory. Risk of memory exhaustion. "
                        "50 is NOT a stop threshold.",
                        file=sys.stderr, flush=True,
                    )
                    next_warning = (unfinished // PENDING_WARNING_STEP + 1) * PENDING_WARNING_STEP
                if args.count and sequence >= args.count:
                    break
                if wait_for_stop(stop_requested, max(0.0, args.interval - (time.monotonic() - started))):
                    break
        finally:
            print(f"Acquisition stopped: {sequence} captures accepted, {len(pending)} saves to check. "
                  "Draining; wait for the fresh Enter prompt.", flush=True)
            drain_started = time.monotonic()
            for future in pending:
                future.result()
                saved += 1
            print(f"Saves drained in {time.monotonic() - drain_started:.2f}s.", flush=True)
    average = (last_started - first_started) / (sequence - 1) if sequence > 1 else 0.0
    print(f"Run finished: acquired={sequence}, saved={saved}, "
          f"mean start interval={average:.3f}s, max={max_interval:.3f}s, "
          f"interval overruns (>target+10ms)={overruns}, pending high-water={high_water}.", flush=True)
    return sequence


def run(camera, settings, greyscale_settings, reference, args, console):
    while True:
        console.wait_for_enter()
        if wait_for_parcel(camera, greyscale_settings, reference, console.stop_requested,
                           args.trigger_fraction, args.trigger_frames):
            capture_loop(camera, settings, args, console.stop_requested)


def main(argv=None):
    args = parse_arguments(argv)
    try:
        import zivid

        console = Console()
        reference = load_background(args.background)
        print(f"Saving PNG/ZDF pairs to: {args.output_dir.resolve()}", flush=True)
        with zivid.Application() as app:
            greyscale = load_capture_settings(args.greyscale_settings)
            validate_settings(greyscale, greyscale=True)
            settings = load_capture_settings(args.settings) if args.settings is not None else None
            if settings is not None:
                validate_settings(settings)
            with connect_camera(app, zivid.CameraAddress(str(args.ip))) as camera:
                if settings is None:
                    settings = choose_capture_settings(camera)
                    validate_settings(settings)
                run(camera, settings, greyscale, reference, args, console)
    except KeyboardInterrupt:
        print("\nStopped; accepted saves drained. An interrupted acquisition may be incomplete.", flush=True)
        return 130
    except (ImportError, RuntimeError, OSError, ValueError, cv2.error) as error:
        print(f"Continuous capture failed: {error}. Accepted saves were drained where possible; "
              "the last PNG/ZDF pair may be incomplete.", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
