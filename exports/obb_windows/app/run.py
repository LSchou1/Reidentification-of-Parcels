"""Portable offline OBB inference."""
from pathlib import Path
import argparse
import csv
import hashlib
import html
import json
import os
import sys
import time
import traceback
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
(ROOT / 'runtime_config').mkdir(exist_ok=True)
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'runtime_config'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'runtime_config' / 'matplotlib'))
os.environ.setdefault('YOLO_OFFLINE', 'true')
os.environ.setdefault('MPLBACKEND', 'Agg')
CLASSES = ['barcode', 'label', 'parcel']
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings():
    cfg = json.loads((ROOT / 'settings.json').read_text(encoding='utf-8-sig'))
    if not 0 < float(cfg['confidence']) < 1:
        raise ValueError('confidence skal vaere mellem 0 og 1.')
    if not isinstance(cfg['imgsz'], int) or not 32 <= cfg['imgsz'] <= 4096:
        raise ValueError('imgsz skal vaere et heltal mellem 32 og 4096.')
    return cfg


def inputs():
    paths = sorted(p for p in (ROOT / 'input').iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError('Ingen billeder i input. Kopier billeder til input-mappen og start igen.')
    # Windows file names are case insensitive. Reject ambiguous file names.
    if len({p.name.casefold() for p in paths}) != len(paths):
        raise ValueError('Billednavne skal vaere entydige.')
    return paths


def new_output(mode):
    folder = ROOT / 'output' / (time.strftime('%Y%m%d_%H%M%S') + '_' + mode + '_' + str(time.time_ns() % 1000000))
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def read_image(path):
    from PIL import Image, ImageOps
    import numpy as np
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert('RGB'))[:, :, ::-1].copy()


def write_image(path, pixels):
    import cv2
    ok, encoded = cv2.imencode(path.suffix, pixels)
    if not ok:
        raise ValueError('Kunne ikke gemme billede: ' + str(path))
    path.write_bytes(encoded.tobytes())


def load_model():
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    path = ROOT / 'model' / 'best.pt'
    manifest = json.loads((ROOT / 'model' / 'provenance.json').read_text(encoding='utf-8'))
    if digest(path) != manifest['sha256']:
        raise ValueError('Modelfilen matcher ikke den pakkede batch 16-model. Pak ZIP ud igen.')
    model = YOLO(str(path))
    if model.task != 'obb' or list(model.names.values()) != CLASSES:
        raise ValueError('Forkert model eller klasser.')
    return model


def snapshot(paths, folder):
    """Normalize EXIF orientation and names for reproducible, Unicode-safe inference."""
    images = folder / 'images'
    images.mkdir()
    records = []
    for i, path in enumerate(paths):
        pixels = read_image(path)
        name = f'{i:05d}.png'
        write_image(images / name, pixels)
        h, w = pixels.shape[:2]
        records.append({'file': name, 'original': path.name, 'sha256': digest(path), 'width': w, 'height': h})
    (folder / 'input_manifest.json').write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding='utf-8')
    return records


def predict(cfg, paths, output):
    import cv2
    import numpy as np
    model = load_model()
    records = snapshot(paths, output)
    pictures = output / 'pictures'
    pictures.mkdir()
    rows, details, cards = [], [], []
    colors = {'barcode': (255, 170, 0), 'label': (40, 180, 40), 'parcel': (30, 60, 230)}
    for n, record in enumerate(records, 1):
        print(f"[{n}/{len(records)}] {record['original']}", flush=True)
        pixels = read_image(output / 'images' / record['file'])
        start = time.perf_counter()
        result = model.predict(pixels, conf=cfg['confidence'], imgsz=cfg['imgsz'], device='cpu', verbose=False)[0]
        seconds = time.perf_counter() - start
        boxes = []
        if result.obb is not None:
            for points, cls, conf in zip(result.obb.xyxyxyxy.cpu().tolist(), result.obb.cls.cpu().tolist(), result.obb.conf.cpu().tolist()):
                name = result.names[int(cls)]
                flat = [v for point in points for v in point]
                box = {'class': name, 'confidence': conf, 'points': flat}
                boxes.append(box)
                rows.append({'image': record['original'], 'class': name, 'confidence': conf, **dict(zip(['x1','y1','x2','y2','x3','y3','x4','y4'], flat))})
                pts = np.asarray(points, dtype=np.int32)
                cv2.polylines(pixels, [pts], True, colors[name], max(2, round(max(pixels.shape[:2]) / 700)))
                cv2.putText(pixels, f'{name} {conf:.2f}', tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, .7, colors[name], 2)
        picture = Path(record['file']).with_suffix('.jpg').name
        write_image(pictures / picture, pixels)
        counts = {name: sum(b['class'] == name for b in boxes) for name in CLASSES}
        details.append({**record, 'counts': counts, 'inference_seconds': seconds, 'predictions': boxes})
        cards.append(f"<h2>{html.escape(record['original'])}</h2><p>{html.escape(str(counts))} | {seconds:.2f} s</p><a href='images/{record['file']}'>Original</a><br><img loading='lazy' src='pictures/{picture}'>")
    with (output / 'detections.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['image','class','confidence','x1','y1','x2','y2','x3','y3','x4','y4'])
        writer.writeheader(); writer.writerows(rows)
    (output / 'detections.json').write_text(json.dumps({'settings': cfg, 'images': details}, indent=2, ensure_ascii=False), encoding='utf-8')
    page = "<!doctype html><meta charset='utf-8'><title>OBB resultater</title><style>body{font:16px system-ui;max-width:1200px;margin:auto;padding:24px}img{max-width:100%}h2{margin-top:40px}</style>"
    page += f"<h1>Parcel, label og barcode</h1><p>Batch 16, epoke 40. Confidence {cfg['confidence']}. {len(records)} billeder.</p>"
    page += "<p>Dette er detektioner, ikke afkodning af stregkoder.</p><p><a href='detections.csv'>CSV</a> | <a href='detections.json'>JSON</a></p>" + ''.join(cards)
    (output / 'index.html').write_text(page, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-open', action='store_true')
    args = parser.parse_args()
    cfg, paths = settings(), inputs()
    output = new_output('detektion')
    predict(cfg, paths, output)
    print('\nFaerdig: ' + str(output), flush=True)
    if not args.no_open: webbrowser.open((output / 'index.html').as_uri())


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        (ROOT / 'output').mkdir(exist_ok=True)
        (ROOT / 'output' / 'seneste_fejl.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('\nFEJL: ' + str(exc) + '\nDetaljer: output/seneste_fejl.txt', file=sys.stderr)
        sys.exit(1)
