import csv
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

import obb
from src.obb_analysis import analyze_runs
from src.obb_workflow import dataset_hashes, source_identity, split_dataset, training_yaml, verify_dataset
from scripts.import_assets import import_assets
from scripts.check_repository import forbidden_paths


def test_repository_check_covers_both_modules_and_private_license_paths():
    paths = ['data/private/licenses/License.yml', 'zivid_detection/configs/License.yaml',
             'zivid_detection/Results-Debug/frame.json', 'examples/recording.zdf',
             'zivid_detection/unit_test/fixture.png', 'model_training/data/raw/photo.png',
             'zivid_detection/.env', 'zivid_detection/parcel_catalog.py',
             'model_training/models/batch16-best.pt', 'zivid_detection/models/detector.onnx',
             'model_training/data/README.md', 'zivid_detection/configs/camera.yml']
    assert forbidden_paths(paths, lambda _: b'') == paths[:7]


def test_repository_check_reads_notebook_outputs_and_attachments():
    notebooks = {
        'examples/clean.ipynb': {'cells': [{'cell_type': 'code', 'outputs': []}]},
        'examples/output.ipynb': {'cells': [{'outputs': [{'text': 'private'}]}]},
        'examples/attachment.ipynb': {'cells': [{'attachments': {'photo.png': {}}}]},
    }
    assert forbidden_paths(notebooks, lambda name: json.dumps(notebooks[name])) == [
        'examples/output.ipynb', 'examples/attachment.ipynb']


def test_frozen_dataset_can_move_without_changing_provenance(tmp_path):
    original = tmp_path / 'old machine'
    raw = original / 'raw' / 'batch'
    raw.mkdir(parents=True)
    records = {}
    for i in range(5):
        name = f'{i}.png'
        cv2.imwrite(str(raw / name), np.full((32, 32, 3), 20 * i, np.uint8))
        records[name] = dict(width=32, height=32, reviewed=True, barcode=[], label=[], parcel=[])
    annotations = original / 'annotations.json'
    annotations.write_text(json.dumps(records))
    dataset = original / 'dataset'
    split_dataset(raw, annotations, dataset)
    # Exercise already-existing manifests containing absolute paths, not only new splits.
    cfg = yaml.safe_load((dataset / 'data.yaml').read_text())
    cfg['path'] = str(dataset)
    (dataset / 'data.yaml').write_text(yaml.safe_dump(cfg))
    (dataset / 'manifest.json').write_text(json.dumps(dataset_hashes(dataset)))
    before = (dataset / 'manifest.json').read_bytes()
    moved = tmp_path / 'new machine' / 'dataset'
    shutil.copytree(dataset, moved)
    shutil.rmtree(original)
    verify_dataset(moved)
    with training_yaml(moved) as resolved:
        data = yaml.safe_load(resolved.read_text())
        assert Path(data['path']) == moved
        assert (Path(data['path']) / data['train']).is_dir()
    assert (moved / 'manifest.json').read_bytes() == before
    verify_dataset(moved)


@pytest.mark.parametrize('old_path', ['/old/mac/data/raw/batch', r'C:\old\data\raw\batch'])
def test_source_identity_accepts_old_machine_paths(old_path):
    assert source_identity({'raw': old_path, 'annotation_sha256': 'abc'}) == {
        'batch': 'batch', 'annotation_sha256': 'abc'}


def test_cli_accepts_moved_sources_but_rejects_changed_annotations(tmp_path, monkeypatch):
    cfg = yaml.safe_load((obb.ROOT / 'obb.yaml').read_text())
    cfg['batches'] = ['batch']
    config = tmp_path / 'custom.yaml'
    config.write_text(yaml.safe_dump(cfg))
    annotation = tmp_path / 'data/annotated/batch/obb/annotations.json'
    annotation.parent.mkdir(parents=True)
    annotation.write_text('{}')
    dataset = tmp_path / 'data/output/obb/datasets' / cfg['dataset_name']
    dataset.mkdir(parents=True)
    (dataset / 'split.json').write_text(json.dumps({'classes': cfg['classes'], 'sources': [
        {'raw': '/old/mac/batch', 'annotations': '/old/mac/annotations.json',
         'annotation_sha256': hashlib.sha256(annotation.read_bytes()).hexdigest()}]}))
    monkeypatch.setattr('sys.argv', ['obb.py', 'validate', '--config', str(config), '--data-root', str(tmp_path)])
    calls = []
    monkeypatch.setattr(obb.subprocess, 'run', lambda command, **kw: calls.append(command) or SimpleNamespace(returncode=0))
    obb.main()
    assert len(calls) == 1
    annotation.write_text('{"changed":true}')
    with pytest.raises(ValueError, match='changed after splitting'):
        obb.main()
    assert len(calls) == 1


def test_analysis_selects_best_epoch_not_last_and_keeps_source(tmp_path):
    runs = []
    for name, scores in [('batch16', [.4, .7, .6]), ('batch24', [.5, .65, .64])]:
        run = tmp_path / name
        (run / 'training').mkdir(parents=True)
        with (run / 'training/results.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['epoch', 'time', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)',
                             'train/box_loss', 'val/box_loss', 'train/cls_loss', 'val/cls_loss'])
            for i, score in enumerate(scores, 1):
                writer.writerow([i, i * 10, .8, score, 1 / i, 2 / i, 1 / i, 2 / i])
        runs.append(run)
    before = [(run / 'training/results.csv').read_bytes() for run in runs]
    result = analyze_runs(runs, tmp_path / 'analysis')
    assert result[0]['best_epoch'] == 2
    assert result[0]['best_val_map50_95'] == .7
    assert result[0]['total_seconds'] == 30
    assert json.loads((tmp_path / 'analysis/training_summary.json').read_text())['selected_by_validation'] == 'batch16'
    assert (tmp_path / 'analysis/box_classification_loss.pdf').is_file()
    assert before == [(run / 'training/results.csv').read_bytes() for run in runs]


def test_importer_refuses_overwriting_existing_assets(tmp_path):
    source, target = tmp_path / 'source', tmp_path / 'target'
    image = Path('data/raw/Single_label_up/image.png')
    (source / image).parent.mkdir(parents=True)
    (target / image).parent.mkdir(parents=True)
    (source / image).write_bytes(b'new')
    (target / image).write_bytes(b'keep')
    with pytest.raises(ValueError, match='Refusing to overwrite'):
        import_assets(source, target)
    assert (target / image).read_bytes() == b'keep'


@pytest.mark.parametrize('batch', [16, 24])
def test_fresh_clone_prediction_uses_bundled_checkpoint(tmp_path, monkeypatch, batch):
    monkeypatch.setattr('sys.argv', ['obb.py', 'predict', '--config', str(obb.ROOT / f'configs/batch{batch}.yaml'),
                                    '--data-root', str(tmp_path), '--source', str(tmp_path)])
    calls = []
    monkeypatch.setattr(obb.subprocess, 'run', lambda command, **kw: calls.append(command) or SimpleNamespace(returncode=0))
    obb.main()
    command = calls[0]
    assert Path(command[command.index('--weights') + 1]) == obb.ROOT / f'models/batch{batch}-best.pt'
