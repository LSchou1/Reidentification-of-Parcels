"""Run the existing OBB model and save parcel-relative positions as JSON."""
import argparse
import json
from pathlib import Path

from .placement import placements_from_yolo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='One image or a folder of images')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[2]
                        / 'tmp/label_placement/placements.json', help='New JSON file')
    parser.add_argument('--weights', type=Path, default=Path(__file__).resolve().parents[2]
                        / 'model_training/models/batch16-best.pt')
    parser.add_argument('--confidence', type=float, default=0.35)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists. Choose a new JSON filename.')
    if not args.source.exists() or not args.weights.is_file():
        parser.error('Source and local weights must exist.')
    if not 0 <= args.confidence <= 1:
        parser.error('Confidence must be between 0 and 1.')

    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    if model.task != 'obb' or not {'parcel', 'label', 'barcode'}.issubset(model.names.values()):
        parser.error('Choose an OBB model trained on parcel, label and barcode.')
    images = []
    results = model.predict(source=str(args.source), conf=args.confidence, imgsz=1280,
                            device=args.device, stream=True, verbose=False)
    for result in results:
        images.append({'image': str(result.path), **placements_from_yolo(result)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump({'weights': str(args.weights.resolve()), 'confidence': args.confidence,
                   'images': images}, stream, indent=2)
    print(f'Saved placements for {len(images)} images in {args.output}')


if __name__ == '__main__':
    main()
