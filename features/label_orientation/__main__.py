"""Print orientations from the JSON produced by features.label_placement."""
import argparse
import json
from pathlib import Path

from . import relative_angle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('placements', type=Path)
    args = parser.parse_args()
    images = json.loads(args.placements.read_text())['images']
    for image in images:
        for parcel in image['parcels']:
            for item in parcel['items']:
                angle = relative_angle(parcel['points'], item['points'])
                print(f"{image['image']} | parcel {parcel['detection_index']} | "
                      f"{item['class']} {item['detection_index']} | {angle:+.1f}°")


if __name__ == '__main__':
    main()
