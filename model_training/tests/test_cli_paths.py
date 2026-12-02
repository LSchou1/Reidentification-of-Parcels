import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import obb
from scripts.import_assets import BATCHES, import_assets


def invoke(monkeypatch, args):
    calls = []
    monkeypatch.setattr('sys.argv', ['obb.py', *args])
    monkeypatch.setattr(obb.subprocess, 'run', lambda command, **kw: calls.append(command) or SimpleNamespace(returncode=0))
    obb.main()
    return calls


def value(command, option):
    return Path(command[command.index(option) + 1])


@pytest.mark.parametrize('command', ['predict', 'validate', 'test'])
def test_model_resolution_is_shared_and_override_wins(tmp_path, monkeypatch, command):
    config = obb.ROOT / 'configs/batch16.yaml'
    args = [command, '--config', str(config), '--data-root', str(tmp_path)]
    if command == 'predict':
        args += ['--source', str(tmp_path)]
    assert value(invoke(monkeypatch, args)[0], '--weights') == obb.ROOT / 'models/batch16-best.pt'
    local = tmp_path / 'data/output/obb/obb_original_e50_b16_20261126/training/weights/best.pt'
    local.parent.mkdir(parents=True)
    local.write_bytes(b'local experiment')
    assert value(invoke(monkeypatch, args)[0], '--weights') == local
    explicit = tmp_path / 'chosen.pt'
    explicit.write_bytes(b'explicit')
    assert value(invoke(monkeypatch, args + ['--weights', str(explicit)])[0], '--weights') == explicit


def test_training_model_path_does_not_follow_data_root(tmp_path, monkeypatch):
    calls = invoke(monkeypatch, ['train', '--data-root', str(tmp_path)])
    assert value(calls[0], '--weights') == obb.ROOT / 'models/yolov8s-obb.pt'
    assert value(calls[1], '--weights') == value(calls[0], '--output') / 'weights/best.pt'
    assert value(calls[2], '--weights') == value(calls[1], '--weights')
    explicit = tmp_path / 'initial.pt'
    calls = invoke(monkeypatch, ['train', '--data-root', str(tmp_path), '--weights', str(explicit)])
    assert value(calls[0], '--weights') == explicit
    assert value(calls[1], '--weights') != explicit


@pytest.mark.parametrize('command', ['validate', 'test'])
def test_evaluation_accepts_frozen_dataset_without_source_annotations(tmp_path, monkeypatch, command):
    config = yaml.safe_load((obb.ROOT / 'obb.yaml').read_text())
    dataset = tmp_path / 'independent dataset'
    dataset.mkdir()
    (dataset / 'split.json').write_text(json.dumps({
        'classes': config['classes'], 'sources': [
            {'batch': batch, 'annotation_sha256': 'original'} for batch in config['batches']]}))
    destination = tmp_path / 'new report'
    args = [command, '--dataset', str(dataset), '--data-root', str(tmp_path), '--output', str(destination)]
    threshold = tmp_path / 'validation/analysis.json'
    if command == 'test':
        args += ['--threshold-from', str(threshold)]
    call = invoke(monkeypatch, args)[0]
    assert value(call, '--dataset') == dataset
    assert value(call, '--output') == destination
    assert value(call, '--weights') == obb.ROOT / 'models/batch16-best.pt'
    if command == 'test':
        assert value(call, '--threshold-from') == threshold


def test_prediction_runs_are_separate_and_explicit_existing_output_is_protected(tmp_path, monkeypatch):
    args = ['predict', '--data-root', str(tmp_path), '--source', str(tmp_path)]
    first = value(invoke(monkeypatch, args)[0], '--output')
    first.mkdir(parents=True)
    marker = first / 'keep.txt'
    marker.write_text('previous result')
    second = value(invoke(monkeypatch, args)[0], '--output')
    assert second != first and second.parent == first.parent
    assert marker.read_text() == 'previous result'
    explicit = tmp_path / 'explicit'
    assert value(invoke(monkeypatch, args + ['--output', str(explicit)])[0], '--output') == explicit
    with pytest.raises(SystemExit) as exc:
        invoke(monkeypatch, args + ['--output', str(first)])
    assert exc.value.code == 2
    assert marker.read_text() == 'previous result'


def test_import_private_data_without_a_models_folder(tmp_path):
    source, target = tmp_path / 'source', tmp_path / 'target'
    for batch in BATCHES:
        raw = source / 'data/raw' / batch
        raw.mkdir(parents=True)
        (raw / 'image.png').write_bytes(b'image')
        annotation = source / 'data/annotated' / batch / 'obb/annotations.json'
        annotation.parent.mkdir(parents=True)
        annotation.write_text('{}')
    import_assets(source, target)
    assert not (target / 'models').exists()
    for batch in BATCHES:
        assert (target / 'data/raw' / batch / 'image.png').read_bytes() == b'image'
        assert (target / 'data/annotated' / batch / 'obb/annotations.json').read_text() == '{}'


@pytest.mark.parametrize('field', ['run_name', 'dataset_name', 'batches'])
@pytest.mark.parametrize('invalid', ['', '.', '..', '../report', '/absolute'])
def test_invalid_folder_names_stop_before_running_a_stage(tmp_path, monkeypatch, field, invalid):
    config = yaml.safe_load((obb.ROOT / 'obb.yaml').read_text())
    config[field] = [invalid] if field == 'batches' else invalid
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit) as exc:
        invoke(monkeypatch, ['train', '--config', str(path), '--data-root', str(tmp_path)])
    assert exc.value.code == 2
    assert not (tmp_path / 'data').exists()


def test_compare_reports_keeps_metrics_and_handles_empty_classes(tmp_path, monkeypatch):
    report = {'split': 'test', 'provenance': {'dataset_sha256': 'same-dataset'},
              'iou': 0.5, 'confidence': 0.35,
              'classes': {'parcel': {'tp': 3, 'fp': 1, 'fn': 2},
                          'barcode': {'tp': 0, 'fp': 0, 'fn': 0}}}
    for name in ('first', 'second'):
        folder = tmp_path / 'data/output/obb' / name / 'test'
        folder.mkdir(parents=True)
        (folder / 'analysis.json').write_text(json.dumps(report))
    invoke(monkeypatch, ['compare', '--run-name', 'first', '--against', 'second',
                        '--data-root', str(tmp_path)])
    html = (tmp_path / 'data/output/obb/first/comparison_second/index.html').read_text()
    assert '<td>0.750</td><td>0.600</td><td>0.667</td>' in html
    assert '<td>0.000</td><td>0.000</td><td>0.000</td>' in html
