"""Build a separate, editable rotated-box gallery from existing annotations."""
from __future__ import annotations
import argparse
import copy
import hashlib
import html
import json
import os
from urllib.parse import quote
from pathlib import Path

CLASSES = ('barcode', 'label', 'parcel')


def build_gallery(images: Path, annotations: Path, output: Path, annotated_output: Path | None = None):
    source = json.loads(annotations.read_text(encoding="utf-8"))
    records = copy.deepcopy(source)
    legacy = any(len(box) == 4 for record in source.values() for name in CLASSES for box in record.get(name, []))
    for filename, record in records.items():
        path = (images / filename).resolve()
        if not path.is_relative_to(images.resolve()) or not path.is_file():
            raise ValueError(f'Image missing or outside image folder: {filename}')
        for name in CLASSES:
            converted = []
            for box in record.get(name, []):
                if len(box) == 4:
                    x1, y1, x2, y2 = box
                    if not (0 <= x1 < x2 <= record['width'] and 0 <= y1 < y2 <= record['height']):
                        raise ValueError(f'Invalid box in {filename}: {box}')
                    converted.append([x1, y1, x2, y1, x2, y2, x1, y2])
                elif len(box) == 8:
                    converted.append(box)
                else:
                    raise ValueError(f'Expected 4 or 8 coordinates in {filename}: {box}')
            record[name] = converted
        # Straight boxes provide no information about an object's real orientation.
        if legacy:
            record['reviewed'] = False
            record['human_review'] = 'pending'
    if annotated_output is not None:
        from PIL import Image, ImageDraw, ImageOps
        annotated_output.mkdir(parents=True, exist_ok=True)
        colors = {'barcode': '#25b9ff', 'label': '#39d879', 'parcel': '#ff5757'}
        used_names = set()
        for filename, record in records.items():
            target = Path(filename).with_suffix('.jpg').as_posix().replace('/', '__')
            if target in used_names:
                raise ValueError(f'Preview image filename collision: {target}')
            used_names.add(target)
            with Image.open(images / filename) as image:
                image = ImageOps.exif_transpose(image).convert('RGB')
                if image.size != (record['width'], record['height']):
                    raise ValueError(f'Image dimensions differ from annotations: {filename}')
                draw = ImageDraw.Draw(image)
                for name in CLASSES:
                    for box in record[name]:
                        points = list(zip(box[::2], box[1::2]))
                        draw.line(points + points[:1], fill=colors[name], width=7)
                        draw.text(points[0], name, fill=colors[name], stroke_width=2, stroke_fill='black')
                image.save(annotated_output / target, quality=92)
    output.mkdir(parents=True, exist_ok=True)
    urls = {name: quote(Path(os.path.relpath(images / name, output)).as_posix()) for name in records}
    embedded = json.dumps({'records': records, 'urls': urls}, ensure_ascii=True).replace('</', '<\\/')
    revision = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:16]
    script = Path(__file__).with_name('obb_editor.js').read_text(encoding="utf-8")
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Rotated box review</title>
<style>
body{font:15px system-ui;margin:0;background:#111923;color:#edf4f7;height:100vh;display:flex;flex-direction:column}button,select,input{font:inherit}button,select{padding:7px;background:#293c4d;color:white;border:1px solid #789;border-radius:5px;cursor:pointer}header{padding:10px 16px;background:#1b2935}h1{font-size:19px;margin:0 0 6px}.controls{display:flex;gap:7px;align-items:center;flex-wrap:wrap}.hint{font-size:13px;color:#c1d5df;margin:7px 0}.workspace{flex:1;min-height:0;display:grid;grid-template-columns:minmax(0,1fr) 230px}.stage{min-width:0;min-height:0;display:flex;align-items:center;justify-content:center;overflow:hidden;padding:8px}.frame{position:relative;line-height:0;flex:none}.frame img,.frame canvas{width:100%;height:100%;display:block}.frame canvas{position:absolute;inset:0;touch-action:none;cursor:crosshair}.sidebar{overflow:auto;padding:10px;background:#1b2935}.row{padding:5px;cursor:pointer;border:1px solid transparent}.row.selected{border-color:white;background:#35495b}.status{color:#a7e9b9}button.active{background:#17669b}@media(max-width:750px){.workspace{grid-template-columns:minmax(0,1fr) 150px}}
</style></head><body><header><h1>Rotated box review</h1><div class="controls"><button id="prev">← Previous</button><select id="images" aria-label="Choose image"></select><button id="next" aria-keyshortcuts="ArrowRight">Next →</button><button id="select" class="active">Select / move</button><button id="rotate-left" title="Rotate selected box 5 degrees left">⟲ Rotate left</button><button id="rotate-right" title="Rotate selected box 5 degrees right">⟳ Rotate right</button><button id="draw">Draw box</button><select id="class"><option>barcode</option><option>label</option><option>parcel</option></select><button id="delete">Delete</button><button id="undo">Undo</button><button id="export">Export JSON</button><label>Import JSON <input id="import" type="file" accept=".json,application/json"></label></div><div class="controls"><label>Earlier browser draft <select id="old-drafts" aria-label="Earlier browser draft"><option value="">Choose a draft</option></select></label><button id="restore-draft">Restore selected draft</button></div><p class="hint">Select a box, then use Rotate left/right (5° per click), or drag its white circle. Drag inside to move and a corner to resize. A box at the image edge may move or shrink when rotated. Drafts are saved in this browser.</p></header><div class="workspace"><div class="stage" id="stage"><div class="frame" id="frame"><img id="image" draggable="false" alt="Image to annotate"><canvas id="canvas"></canvas></div></div><aside class="sidebar"><p id="name"></p><label><input type="checkbox" id="reviewed" aria-keyshortcuts="R"> Image reviewed (R → next)</label><p id="status" class="status"></p><div id="list"></div></aside></div><script>const initial=__DATA__; const revision=__REVISION__;</script><script>__SCRIPT__</script></body></html>'''
    page = page.replace('__DATA__', embedded).replace('__REVISION__', json.dumps(revision)).replace('__SCRIPT__', script)
    (output / 'index.html').write_text(page, encoding='utf-8')
    print(f'Built rotated-box review for {len(records)} images: {output / "index.html"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--annotated-output', type=Path, help='Optional folder for copies with rotated boxes drawn')
    args = parser.parse_args()
    build_gallery(args.images, args.annotations, args.output, args.annotated_output)

if __name__ == '__main__':
    main()
