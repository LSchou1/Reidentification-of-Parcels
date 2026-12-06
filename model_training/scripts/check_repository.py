"""Reject private assets and saved notebook output in the repository Git index."""
import json
from pathlib import PurePosixPath
import subprocess


def forbidden_paths(paths, read_blob):
    forbidden = []
    placeholders = {
        'model_training/data/README.md', 'model_training/data/raw/.gitkeep',
        'model_training/data/annotated/.gitkeep', 'model_training/data/output/.gitkeep',
        'model_training/models/.gitkeep', 'model_training/models/checksums.json',
        'model_training/models/README.md',
        # Aggregate tables required by the two report Live Scripts.
        'model_training/analysis/matlab/results/batch16/training/results.csv',
        'model_training/analysis/matlab/results/batch16/training/matlab_training_map.csv',
        'model_training/analysis/matlab/results/batch16/val/threshold_grid.csv',
        'model_training/analysis/matlab/results/batch16/val/matlab_iou_curve.csv',
        'model_training/analysis/matlab/results/batch24/training/results.csv',
        'model_training/analysis/matlab/results/batch24/training/matlab_training_map.csv',
        'zivid_detection/experiments/camera_settings/results-template.csv',
        # Figures explicitly included in the bachelor report.
        'rapport_analyse/F1-score-3xIOU.png',
        'rapport_analyse/F1-score.png',
        'rapport_analyse/mAP50-95_validering.png',
        'rapport_analyse/ml_test_metrics.png',
        'rapport_analyse/obb_loss.png',
    }
    private_dirs = {'data', 'raw', 'annotated', 'captures', 'outputs', 'exports', 'tmp',
                    'private', 'licenses', 'secrets', '.venv', 'venv', '__pycache__',
                    '.pytest_cache', '.ipynb_checkpoints'}
    asset_suffixes = {'.zdf', '.ply', '.pcd', '.zip', '.7z', '.jpg', '.jpeg', '.png',
                      '.tif', '.tiff', '.npy', '.npz', '.jsonl', '.csv', '.pem', '.key'}
    weight_suffixes = {'.pt', '.pth', '.onnx', '.safetensors', '.ckpt'}
    for name in filter(None, paths):
        path = PurePosixPath(name)
        if name in placeholders:
            continue
        parts = tuple(part.lower() for part in path.parts)
        secret = path.name.lower() in {'license.yml', 'license.yaml', '.env'} or path.name.lower().startswith('.env.')
        private = any(part in private_dirs or part.startswith(('results-', 'test-captures')) for part in parts)
        synthetic = '/fixtures/synthetic/' in '/' + name and path.suffix.lower() in {
            '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.npy', '.npz', '.jsonl', '.csv'}
        asset = path.suffix.lower() in asset_suffixes and not synthetic
        weight = path.suffix.lower() in weight_suffixes
        approved_weight = len(parts) >= 3 and parts[0] in {'model_training', 'zivid_detection'} and parts[1] == 'models'
        if secret or private or asset or (weight and not approved_weight):
            forbidden.append(name)
            continue
        if path.suffix.lower() == '.ipynb':
            notebook = json.loads(read_blob(name))
            if any(cell.get('outputs') or cell.get('attachments') for cell in notebook.get('cells', [])):
                forbidden.append(name)
    return forbidden


def main():
    root = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], text=True).strip()
    paths = subprocess.check_output(['git', '-C', root, 'ls-files', '-z']).decode().split('\0')
    forbidden = forbidden_paths(paths, lambda name: subprocess.check_output(['git', '-C', root, 'show', ':' + name]))
    if forbidden:
        raise SystemExit('Private/generated files in Git index:\n' + '\n'.join(forbidden))
    print('Git index contains source, documentation and published models; no private assets or notebook outputs.')


if __name__ == '__main__':
    main()
