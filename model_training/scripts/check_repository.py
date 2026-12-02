"""Fail if Git tracks private assets or generated bundles; reads the Git index."""
from pathlib import PurePosixPath
import subprocess


def main():
    paths = subprocess.check_output(['git', 'ls-files', '--full-name', '-z']).decode().split('\0')
    forbidden = []
    published = {'models/yolov8s-obb.pt', 'models/batch16-best.pt', 'models/batch24-best.pt',
                 'models/checksums.json', 'models/README.md'}
    for name in filter(None, paths):
        path = PurePosixPath(name)
        if path.parts[0] != 'model_training':
            if path.parts[0] in {'data', 'models', 'weights', 'exports', 'outputs', 'tmp', '.venv'}:
                forbidden.append(name)
            continue
        name = path.relative_to('model_training').as_posix()
        path = PurePosixPath(name)
        private = path.parts[0] in {'data', 'models', 'weights', 'exports', 'outputs', 'tmp', '.venv'}
        placeholder = name in {'data/README.md', 'data/raw/.gitkeep', 'data/annotated/.gitkeep',
                               'data/output/.gitkeep', 'models/.gitkeep'}
        binary_asset = path.suffix.lower() in {'.pt', '.onnx', '.zip', '.jpg', '.jpeg', '.png', '.tif', '.tiff'}
        if name not in published and ((private and not placeholder) or binary_asset):
            forbidden.append(name)
    if forbidden:
        raise SystemExit('Private/generated files in Git index:\n' + '\n'.join(forbidden))
    print('Git index contains source, documentation and explicitly published models; no private datasets or bundles.')


if __name__ == '__main__':
    main()
