"""Print average Lab8 colours from a Zivid capture or saved 2D contours."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import cv2

from . import average_colors, average_from_zivid


def from_zdf(path, empty_conveyor):
    import zivid

    # Zivid's executable modules import their siblings by name.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'zivid_detection'))
    try:
        from parcel_pipeline import make_analyzer

        # Keep the pipeline's console messages separate from the JSON.
        with redirect_stdout(sys.stderr), zivid.Application():
            analyzer = make_analyzer(empty_conveyor)
            try:
                with zivid.Frame(path) as frame:
                    return [{'image': str(path), 'parcels': average_from_zivid(analyzer.analyze(frame))}]
            finally:
                analyzer.release()
    finally:
        sys.path.pop(0)


def from_json(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    frames = data['images'] if isinstance(data, dict) else data
    results = []
    for frame in frames:
        image = cv2.imread(frame['image'])
        if image is None:
            raise ValueError(f"Cannot read image: {frame['image']}")
        results.append({'image': frame['image'], 'parcels': average_colors(image, frame)})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Zivid 2D+3D .zdf or contour .json')
    parser.add_argument('--empty-conveyor', type=Path, help='Matching empty-belt .zdf for Zivid input')
    args = parser.parse_args()
    try:
        if args.input.suffix.lower() == '.zdf':
            if args.empty_conveyor is None:
                parser.error("--empty-conveyor is required for ZDF input.")
            results = from_zdf(args.input, args.empty_conveyor)
        else:
            results = from_json(args.input)
    except (ValueError, ModuleNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
