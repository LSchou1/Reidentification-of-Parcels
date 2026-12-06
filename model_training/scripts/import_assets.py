"""Copy private assets from a separately shared project folder. Never downloads/uploads."""
import argparse
import hashlib
from pathlib import Path
import shutil

BATCHES = ('Single_label_up', 'Single_label_down', 'Overlap')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def import_assets(source, destination, results=False):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    paths = []  # Model checkpoints are supplied with the code, independently of private data.
    for batch in BATCHES:
        paths += [Path('data/raw') / batch, Path('data/annotated') / batch / 'obb/annotations.json']
    if results:
        paths.append(Path('data/output/obb'))
    files = []
    for relative in paths:
        original = source / relative
        if not original.exists():
            raise ValueError(f'Missing source asset: {original}')
        for path in sorted(original.rglob('*')) if original.is_dir() else [original]:
            if not path.is_file() or path.name == '.DS_Store':
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(source):
                raise ValueError(f'Asset must be inside the source folder: {path}')
            target = destination / path.relative_to(source)
            if target.exists() and digest(path) != digest(target):
                raise ValueError(f'Refusing to overwrite different existing asset: {target}')
            files.append((path, target))
    copied = 0
    for original, target in files:
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
        if digest(original) != digest(target):
            raise ValueError(f'Copy verification failed: {target}')
        copied += 1
    print(f'Imported and verified {copied} files; {len(files) - copied} identical files already present.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from', dest='source', type=Path, required=True)
    parser.add_argument('--to', type=Path, default=Path(__file__).resolve().parents[2],
                        help='Destination containing data/ (default: repository root)')
    parser.add_argument('--include-results', action='store_true', help='Also copy frozen datasets, checkpoints and reports')
    args = parser.parse_args()
    import_assets(args.source, args.to, args.include_results)


if __name__ == '__main__':
    main()
