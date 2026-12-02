"""Save consecutive Zivid captures, detecting the mode from the settings.

Settings2D files produce 2D PNG images. Settings files with 3D acquisitions
produce ZDF frames, plus matching PNG images when Color settings are present.
Settings files with only Color acquisitions produce 2D PNG images.
--auto-settings uses Capture Assistant for combined 2D+3D captures.

Camera helpers here are also reused by continuous_catalog.py. Analysis modules
(highest_point.py, label_features.py) work on saved ZDF files or captured frames.

When run directly, four unsaved warm-up captures are taken before waiting for
Enter. The requested --count applies only to the subsequent saved captures.

Saving runs on --save-workers background threads (default 1), so capture does not
wait for disk writes. Each waiting frame holds ~240 MB GPU memory; at most
MAX_PENDING_FRAMES wait, after which capture pauses until a save finishes.
Stopping (including Ctrl+C) waits for queued frames to be saved.

For 3D captures, the thread waits for point-cloud processing before starting the next
acquisition. This prioritizes short individual acquisition times over maximum
capture throughput; acquisition time alone is not the time between captures.
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from ipaddress import IPv4Address
import math
from pathlib import Path
import sys
from threading import Lock
import time
from uuid import uuid4

MAX_SAVE_WORKERS = 16
MAX_PENDING_FRAMES = 50  # ~240 MB GPU memory each (measured), ~12 GB of the 16 GB GPU


def connect_camera(app, address):
    """Prefer SDK discovery, matching the actual IP, then try a direct connection."""
    for camera in app.cameras():
        if camera.state.network.ipv4.address == address.value:
            return camera.connect()
    return app.connect_camera(address=address)


def choose_capture_settings(camera):
    """Let Capture Assistant choose settings for the current scene (used with --auto-settings)."""
    import zivid

    parameters = zivid.capture_assistant.SuggestSettingsParameters(
        max_capture_time=timedelta(milliseconds=300)
    )
    settings = zivid.capture_assistant.suggest_settings(camera, parameters)
    if settings.color is None:
        settings.color = zivid.Settings2D(acquisitions=[zivid.Settings2D.Acquisition()])
    settings.processing.filters.outlier.removal.enabled = True
    settings.processing.filters.outlier.removal.threshold = 5.0
    return settings


def load_capture_settings(path):
    """Use the SDK to load either a Settings or Settings2D file."""
    import zivid

    try:
        return zivid.Settings.load(path)
    except RuntimeError as settings_error:
        try:
            return zivid.Settings2D.load(path)
        except RuntimeError as settings_2d_error:
            raise ValueError(
                f"Cannot load capture settings as Settings or Settings2D:\n"
                f"3D/combined: {settings_error}\n2D: {settings_2d_error}"
            ) from settings_2d_error


def capture_mode(settings):
    """Validate acquisitions and determine which SDK capture method to use."""
    import zivid

    if isinstance(settings, zivid.Settings2D):
        if not settings.acquisitions:
            raise ValueError("The settings file must contain at least one 2D acquisition.")
        return "2D"
    if settings.color is not None and not settings.color.acquisitions:
        raise ValueError("The 2D color settings must contain at least one acquisition.")
    if settings.acquisitions:
        return "3D" if settings.color is None else "2D+3D"
    if settings.color is not None:
        return "2D"
    raise ValueError("The settings file must contain at least one 3D acquisition or 2D color acquisition.")


def capture_frame(camera, settings, mode):
    if mode == "2D":
        return camera.capture_2d(settings)
    if mode == "3D":
        return camera.capture_3d(settings)
    return camera.capture_2d_3d(settings)


def warm_up(camera, settings, mode, count=4):
    """Take unsaved captures so the camera settles on these settings before saving."""
    print(f"Warming up with {count} unsaved captures...", flush=True)
    for index in range(count):
        with capture_frame(camera, settings, mode) as frame:
            if mode != "2D":
                frame.point_cloud()
        print(f"Warm-up {index + 1}/{count} complete.", flush=True)


def nonnegative_number(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("Use a finite number greater than or equal to zero.")
    return number


def build_parser(description=__doc__, default_count=10):
    """Capture options; reused by other scripts (e.g. parcel_pipeline.py) that capture through this module."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", type=IPv4Address, default="172.28.60.5", help="Camera IPv4 address")
    parser.add_argument(
        "--count", type=int, default=default_count,
        help=f"Number of captures (default: {default_count}); 0 runs until Ctrl+C",
    )
    parser.add_argument(
        "--interval", type=nonnegative_number, default=0.0,
        help="Target seconds between capture starts; 0 captures back-to-back (default)",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "zivid" / "raw" / "Test-Captures1",
        help="Output folder (default: data/zivid/raw/Test-Captures1 in the repository)",
    )
    settings_group = parser.add_mutually_exclusive_group()
    settings_group.add_argument(
        "--settings", type=Path,
        default=Path(__file__).resolve().parent / "configs" / "Standstill-Defaults.yml",
        help="2D, 3D, or combined settings YAML; mode is detected automatically "
             "(default: configs/Standstill-Defaults.yml; supply --settings if unavailable)",
    )
    settings_group.add_argument(
        "--auto-settings", dest="settings", action="store_const", const=None,
        help="Use Capture Assistant instead of a settings file",
    )
    return parser


def validate_arguments(parser, args):
    if args.count < 0:
        parser.error("--count cannot be negative")
    return args


def parse_arguments(argv=None):
    parser = build_parser()
    parser.add_argument(
        "--save-workers", type=int, default=1,
        help=f"Parallel save threads, 1-{MAX_SAVE_WORKERS} (default: 1); each saves ~1.4 s/frame",
    )
    args = validate_arguments(parser, parser.parse_args(argv))
    if not 1 <= args.save_workers <= MAX_SAVE_WORKERS:
        parser.error(f"--save-workers must be between 1 and {MAX_SAVE_WORKERS}")
    return args


def _save_capture(frame_context, image_path, frame_path, settings_path, sequence, count, on_frame, mode, lock):
    with frame_context as frame:
        saved_paths = []
        if mode == "2D+3D":
            frame_2d = frame.frame_2d()
            if frame_2d is None:
                raise RuntimeError("The capture did not contain a 2D image; no PNG/ZDF pair was saved.")
        elif mode == "2D":
            frame_2d = frame
        else:
            frame_2d = None
        if mode != "2D":
            frame.save(frame_path)
            saved_paths.append(frame_path)
        if frame_2d is not None:
            frame_2d.image_rgba_srgb().save(image_path)
            saved_paths.append(image_path)
        if sequence == 1:
            frame.settings.save(settings_path)
            print(f"Settings reported by the first frame:\n{frame.settings}", flush=True)
        total = str(count) if count else "unlimited"
        print(
            f"Capture {sequence}/{total}: saved {' and '.join(path.name for path in saved_paths)}",
            flush=True,
        )
        if on_frame is not None:
            with lock:
                on_frame(frame, image_path if mode == "2D" else frame_path)


def capture_loop(camera, settings, args, on_frame=None):
    """Queue mode-specific PNG/ZDF saves without waiting for disk I/O.

    The saver owns each frame until saving and ``on_frame(frame, path)``
    finish. Callbacks receive Frame2D/PNG for 2D, or Frame/ZDF otherwise.
    They run one at a time on a saver thread, after saving and while the frame
    is open (in capture order only with one save worker). Queued work is
    drained before returning/raising.
    Point-cloud processing, unlike disk saving, is awaited on the capture thread.
    """
    mode = capture_mode(settings)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex}"
    settings_path = args.output_dir / f"{run_id}_settings.yml"
    settings.save(settings_path)
    print(f"Requested capture settings:\n{settings}", flush=True)
    print(f"Settings: {settings_path}", flush=True)

    sequence = 0
    acquisitions_reported = False
    pending = deque()
    callback_lock = Lock()
    queue_full_reported = False
    # Scripts reusing build_parser (parcel_pipeline.py) have no --save-workers and keep one saver.
    workers = getattr(args, "save_workers", 1)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="capture-saver") as saver:
        try:
            while args.count == 0 or sequence < args.count:
                while pending and pending[0].done():
                    pending.popleft().result()
                started = time.monotonic()
                if len(pending) >= MAX_PENDING_FRAMES:
                    if not queue_full_reported:
                        print(
                            f"Warning: {MAX_PENDING_FRAMES} frames waiting to be saved; capture now waits for "
                            "saving. Add --save-workers or raise --interval.",
                            file=sys.stderr, flush=True,
                        )
                        queue_full_reported = True
                    pending.popleft().result()
                basename = f"{run_id}_{sequence + 1:06d}"
                image_path = args.output_dir / f"{basename}.png"
                frame_path = args.output_dir / f"{basename}.zdf"

                frame = capture_frame(camera, settings, mode)
                if args.count and sequence + 1 == args.count:
                    print(
                        f"All {args.count} captures acquired. Processing and saving may still be in progress.",
                        flush=True,
                    )
                    acquisitions_reported = True
                # Avoid overlapping acquisition with the previous frame's processing. VERY IMPORTANT: DO NOT REMOVE
                if mode != "2D":
                    frame.point_cloud()
                pending.append(saver.submit(
                    _save_capture, frame, image_path, frame_path, settings_path,
                    sequence + 1, args.count, on_frame, mode, callback_lock,
                ))
                sequence += 1

                elapsed = time.monotonic() - started
                if args.interval and elapsed > args.interval:
                    print(
                        f"Warning: capture and queueing took {elapsed:.2f}s; "
                        f"cannot maintain {args.interval:g}s interval.",
                        file=sys.stderr, flush=True,
                    )
                if args.count and sequence >= args.count:
                    break
                if args.interval:
                    time.sleep(max(0.0, args.interval - elapsed))
        finally:
            if not acquisitions_reported:
                print(
                    f"Acquisition stopped; {sequence} captures queued. Saving may still be in progress.",
                    flush=True,
                )
            for future in pending:
                future.result()

    output_kind = {"2D": "PNGs", "3D": "ZDFs", "2D+3D": "PNG/ZDF pairs"}[mode]
    print(f"Finished: saved {sequence} {output_kind} in {args.output_dir.resolve()}.", flush=True)


def main(argv=None):
    return run(parse_arguments(argv), interactive=True)


def run(args, on_frame=None, *, interactive=False):
    """Run the capture sequence; interactive mode warms up and waits for Enter first."""
    try:
        import zivid
    except ImportError as error:
        print(f"Cannot load Zivid: {error}. Install matching Zivid SDK/Python versions; see README.md.", file=sys.stderr)
        return 1

    try:
        with zivid.Application() as app:
            settings = None
            if args.settings is not None:
                print(f"Loading capture settings: {args.settings.resolve()}", flush=True)
                settings = load_capture_settings(args.settings)
                capture_mode(settings)
            print(f"Connecting to {args.ip}...", flush=True)
            with connect_camera(app, zivid.CameraAddress(str(args.ip))) as camera:
                print(camera.info, flush=True)
                if settings is None:
                    print("Choosing capture settings for the current scene...", flush=True)
                    settings = choose_capture_settings(camera)
                mode = capture_mode(settings)
                print(f"Capture mode: {mode}", flush=True)
                if interactive:
                    warm_up(camera, settings, mode)
                    try:
                        input("Warm-up complete. Press Enter to start capturing (Ctrl+C to cancel): ")
                    except EOFError:
                        print(
                            "\nCannot start capture: input closed before Enter. Run in an interactive terminal.",
                            file=sys.stderr, flush=True,
                        )
                        return 1
                output_kind = {"2D": "PNG images", "3D": "ZDF frames", "2D+3D": "unmarked PNG images and ZDF frames"}[mode]
                print(
                    f"Saving {output_kind} in {args.output_dir.resolve()}.\n"
                    "Press Ctrl+C to stop. Keep the camera and scene still during each acquisition.",
                    flush=True,
                )
                capture_loop(camera, settings, args, on_frame=on_frame)
    except KeyboardInterrupt:
        print("\nStopped. Completed files are kept; the last capture may be incomplete.")
        return 130
    except (RuntimeError, OSError, ValueError) as error:
        print(f"Capture failed: {error}", file=sys.stderr)
        print(
            "The last capture may be incomplete. Check the settings file, disk space, power/network, SDK compatibility, "
            "and close Zivid Studio. See README.md.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
