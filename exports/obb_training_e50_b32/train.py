"""Portable training entry point. Run python train.py --help."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parent


def verify_files():
    expected = json.loads((ROOT / 'checksums.json').read_text())
    for name, digest in expected.items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Missing or changed package file: {name}')
    print(f'OK: verified {len(expected)} package files.', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Original YOLOv8s-OBB: 50 epochs, batch 32, imgsz 1280.')
    parser.add_argument('--device', default='0', help='CUDA GPU index, default 0. Use cpu or mps only deliberately.')
    parser.add_argument('--check-data', action='store_true', help='Verify package integrity without training or GPU imports.')
    args = parser.parse_args()
    verify_files()
    if args.check_data:
        return

    import torch
    import ultralytics
    import yaml
    from ultralytics import YOLO

    if args.device.isdigit() and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Install CUDA-enabled PyTorch for your GPU before training.')
    config = yaml.safe_load((ROOT / 'training.yaml').read_text())
    data = yaml.safe_load((ROOT / 'dataset/data.yaml').read_text())
    data['path'] = str(ROOT / 'dataset')
    local_data = ROOT / 'dataset.local.yaml'
    local_data.write_text(yaml.safe_dump(data, sort_keys=False))
    output = ROOT / 'results' / 'original_e50_b32'
    if output.exists():
        raise FileExistsError(f'Move the previous results folder before starting a new run: {output}')
    model = YOLO(str(ROOT / 'models/yolov8s-obb.pt'))
    model.train(data=str(local_data), device=args.device, project=str(output.parent),
                name=output.name, exist_ok=False, **config)

    with (output / 'results.csv').open(newline='', encoding='utf-8-sig') as stream:
        rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(stream)]
    best = max(rows, key=lambda row: float(row['metrics/mAP50-95(B)']))
    summary = {
        'epochs_completed': len(rows),
        'best_epoch': int(best['epoch']),
        'best_validation_map50_95': float(best['metrics/mAP50-95(B)']),
        'map50_at_best_epoch': float(best['metrics/mAP50(B)']),
        'settings': config,
        'device': args.device,
        'python': platform.python_version(),
        'torch': torch.__version__,
        'ultralytics': ultralytics.__version__,
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(int(args.device)) if args.device.isdigit() else args.device,
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    print(f'Send back the entire folder: {output}')


if __name__ == '__main__':
    main()
