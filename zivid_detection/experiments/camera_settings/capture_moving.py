"""Capture every moving case of the camera-settings test in one run.

Mirrors capture_standstill.py for a moving conveyor: connect once, then for
each case load its settings, take four unsaved warm-up captures and wait for
Enter. Reset the scene, start the conveyor and press Enter as the parcels
approach; --count PNG/ZDF pairs are then saved in <output-root>\\<case>\\moving.
Order: baseline, the six variants in random order, then the baseline repeat.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capture_standstill import parse_arguments, run_cases  # noqa: E402


def main(argv=None):
    args = parse_arguments(argv, description=__doc__, default_count=30)
    return run_cases(args, condition="moving", prompt_each_case=True)


if __name__ == "__main__":
    sys.exit(main())
