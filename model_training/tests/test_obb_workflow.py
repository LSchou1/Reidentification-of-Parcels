import csv
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import obb
from src.obb_workflow import read_samples, split_dataset, open_obb_model, verify_dataset, main
from src.obb_evaluation import polygon_iou, match, make_report


def make_data(tmp_path):
    raw = tmp_path / 'raw'
    raw.mkdir()
    records = {}
    # a and b are pixel-identical, even though they have different filenames.
    for name, shade in [('a', 10), ('b', 10), ('c', 20), ('d', 30), ('e', 40)]:
        cv2.imwrite(str(raw / f'{name}.png'), np.full((80, 100, 3), shade, np.uint8))
        records[f'{name}.png'] = {'width': 100, 'height': 80, 'reviewed': True,
                                 'barcode': [[10, 10, 30, 20, 25, 30, 5, 20]],
                                 'label': [], 'parcel': []}
    annotations = tmp_path / 'annotations.json'
    annotations.write_text(json.dumps(records))
    return raw, annotations, records


def test_split_exports_rotated_points_and_keeps_identical_photos_together(tmp_path):
    raw, annotations, _ = make_data(tmp_path)
    dataset = tmp_path / 'dataset'
    mapping = split_dataset(raw, annotations, dataset)
    assert mapping['a.png']['split'] == mapping['b.png']['split']
    assert set(x['split'] for x in mapping.values()) == {'train', 'val', 'test'}
    entry = mapping['a.png']
    label = dataset / 'labels' / entry['split'] / (Path(entry['file']).stem + '.txt')
    values = [float(x) for x in label.read_text().split()]
    assert values == pytest.approx([0, .1, .125, .3, .25, .25, .375, .05, .25])
    with pytest.raises(ValueError, match='already exists'):
        split_dataset(raw, annotations, dataset)


def test_unreviewed_and_bad_rectangles_are_rejected(tmp_path):
    raw, annotations, records = make_data(tmp_path)
    records['a.png']['reviewed'] = False
    annotations.write_text(json.dumps(records))
    with pytest.raises(ValueError, match='Review'):
        read_samples(raw, annotations)
    records['a.png']['reviewed'] = True
    records['a.png']['barcode'] = [[1, 1, 20, 1, 19, 18, 3, 15]]
    annotations.write_text(json.dumps(records))
    with pytest.raises(ValueError, match='rectangular'):
        read_samples(raw, annotations)


def test_oriented_iou_does_not_use_enclosing_axis_aligned_boxes():
    first = [0, 5, 5, 0, 10, 5, 5, 10]
    same_envelope_different_shape = [0, 0, 10, 0, 10, 10, 0, 10]
    assert polygon_iou(first, first) == pytest.approx(1)
    assert polygon_iou(first, same_envelope_different_shape) == pytest.approx(.5)
    pred = [{'class': 'parcel', 'points': first, 'confidence': .9},
            {'class': 'parcel', 'points': first, 'confidence': .8}]
    refs = [{'class': 'parcel', 'points': same_envelope_different_shape}]
    assert len(match(pred, refs, threshold=.75)) == 0
    assert len(match(pred, refs, threshold=.5)) == 1


def test_missing_weights_do_not_download(tmp_path):
    with pytest.raises(ValueError, match='Local OBB weights not found'):
        open_obb_model(tmp_path / 'does_not_exist.pt')


def test_multiple_batches_keep_duplicate_pixels_together(tmp_path):
    first = tmp_path / 'first'
    second = tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    raw_a, annotations_a, _ = make_data(first)
    raw_b, annotations_b, _ = make_data(second)
    mapping = split_dataset(None, None, tmp_path / 'combined', batches=[(raw_a, annotations_a), (raw_b, annotations_b)])
    assert len(mapping) == 10
    assert len({mapping[k]['split'] for k in ('batch_1/a.png', 'batch_1/b.png', 'batch_2/a.png', 'batch_2/b.png')}) == 1
    assert len({mapping[k]['file'] for k in ('batch_1/a.png', 'batch_1/b.png', 'batch_2/a.png', 'batch_2/b.png')}) == 4


def test_recording_split_holds_out_one_recording_from_every_batch(tmp_path):
    batches = []
    for batch_index in range(2):
        raw = tmp_path / f'batch_{batch_index}'
        raw.mkdir()
        records = {}
        for recording in range(4):
            for frame in range(2):
                name = f'capture_{batch_index}_{recording}_{frame:06d}.png'
                shade = 10 * batch_index + 2 * recording + frame
                cv2.imwrite(str(raw / name), np.full((16, 16, 3), shade, np.uint8))
                records[name] = {'width': 16, 'height': 16, 'reviewed': True,
                                 'barcode': [], 'label': [], 'parcel': []}
        annotations = raw.with_suffix('.json')
        annotations.write_text(json.dumps(records))
        batches.append((raw, annotations))
    dataset = tmp_path / 'combined'
    mapping = split_dataset(None, None, dataset, batches=batches, split_by_recording=True)
    for raw, _ in batches:
        entries = [entry for entry in mapping.values() if entry['batch'] == raw.name]
        assert {entry['split'] for entry in entries} == {'train', 'val', 'test'}
        for recording in {entry['recording'] for entry in entries}:
            assert len({e['split'] for e in entries if e['recording'] == recording}) == 1
    verify_dataset(dataset)


def test_generated_ultralytics_caches_do_not_hide_dataset_tampering(tmp_path):
    raw, annotations, _ = make_data(tmp_path)
    dataset = tmp_path / 'dataset'
    mapping = split_dataset(raw, annotations, dataset)
    for split in ('train', 'val', 'test'):
        (dataset / 'labels' / f'{split}.cache').write_bytes(b'generated cache')
    verify_dataset(dataset)
    image = next(iter(mapping.values()))
    label = dataset / 'labels' / image['split'] / (Path(image['file']).stem + '.txt')
    label.write_text('0 0 0 0 0 0 0 0 0\n')
    with pytest.raises(ValueError, match='changed or is incomplete'):
        verify_dataset(dataset)


@pytest.mark.parametrize(('split', 'automatic'), [('val', False), ('val', True), ('test', False)])
def test_html_counts_correct_matches_not_all_predictions(tmp_path, split, automatic):
    raw, annotations, _ = make_data(tmp_path)
    dataset = tmp_path / 'dataset'
    split_dataset(raw, annotations, dataset, classes=['barcode'])

    class Values:
        def __init__(self, value): self.value = value
        def cpu(self): return self
        def tolist(self): return self.value

    class Model:
        def __init__(self):
            self.confidences = []

        def predict(self, **kwargs):
            self.confidences.append(kwargs['conf'])
            class Box:
                xyxyxyxy = Values([[[13, 10], [33, 20], [28, 30], [8, 20]],
                                   [[50, 40], [70, 40], [70, 60], [50, 60]]])
                cls = Values([0, 0])
                conf = Values([.9, .8])
            class Result:
                names = {0: 'barcode'}
                obb = Box()
            return [Result()]

    output = tmp_path / 'report'
    model = Model()
    make_report(model, dataset, split, output, select_confidence=automatic)
    result = json.loads((output / 'analysis.json').read_text())
    image_count = len(list((dataset / 'images' / split).iterdir()))
    expected_false = 0 if automatic else 1
    assert model.confidences == [0.001 if automatic else 0.25] * image_count
    assert result['classes']['barcode'] == {'tp': image_count, 'fp': expected_false * image_count, 'fn': 0}
    assert result['batches']['raw'] == result['classes']
    assert result['confusion']['barcode']['barcode'] == image_count
    assert result['confusion']['background']['barcode'] == expected_false * image_count
    assert f'barcode: 1/1 correct; false {expected_false}; missed 0' in (output / 'index.html').read_text()
    assert cv2.imread(str(output / 'pictures/0000.jpg')).shape[:2] == (80, 200)
    by_iou = {row['iou']: row['tp'] for row in result['iou_sensitivity']}
    assert by_iou == {.50: image_count, .75: 0, .95: 0}
    if split == 'test':
        with (output / 'test_iou_scores.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert [float(row['iou']) for row in rows] == [.50, .75, .95]
        assert {float(row['confidence']) for row in rows} == {.25}
        assert [int(row['tp']) for row in rows] == [image_count, 0, 0]
        assert not (output / 'threshold_grid.csv').exists()
        return
    assert (output / 'iou_curve.png').is_file()
    assert (output / 'iou_curve.pdf').is_file()
    if automatic:
        assert result['confidence'] == .8
        assert len(result['confidence_sweep']) == 20
        assert (output / 'confidence_curve.png').is_file()
        assert (output / 'confidence_curve.pdf').is_file()
        grid = {(row['iou'], row['confidence']): row for row in result['threshold_grid']}
        assert len(grid) == 3 * 20
        assert [grid[pair]['tp'] for pair in ((.50, .25), (.50, .8), (.75, .8))] == [1, 1, 0]
        assert [grid[pair]['fp'] for pair in ((.50, .25), (.50, .8), (.75, .8))] == [1, 0, 1]
        best = {row['iou']: row['confidence'] for row in result['best_confidence_by_iou']}
        assert best[.50] == .8 and best[.75] == .25
        assert (output / 'threshold_grid.pdf').is_file()
        assert len((output / 'threshold_grid.csv').read_text().splitlines()) == 61
        highest_f1 = max(row['f1'] for row in grid.values())
        peak_iou = max(row['iou'] for row in grid.values() if row['f1'] == highest_f1)
        peak_confidence = min(row['confidence'] for row in grid.values()
                              if row['iou'] == peak_iou and row['f1'] == highest_f1)
        for filename, key, fixed, count in (('matlab_confidence_curve.csv', 'iou', peak_iou, 20),
                                             ('matlab_iou_curve.csv', 'confidence', peak_confidence, 3)):
            with (output / filename).open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == count
            assert {float(row[key]) for row in rows} == {fixed}
            for row in rows:
                assert float(row['f1']) == grid[float(row['iou']), float(row['confidence'])]['f1']


@pytest.mark.parametrize('validation_exit', [0, 7])
def test_train_runs_validation_before_test(tmp_path, monkeypatch, validation_exit):
    (tmp_path / 'obb.yaml').write_text((obb.ROOT / 'obb.yaml').read_text())
    monkeypatch.setattr(obb, 'ROOT', tmp_path)
    monkeypatch.setattr('sys.argv', ['obb.py', 'train'])
    calls = []

    def run(command, **kwargs):
        calls.append(command[3:])
        return SimpleNamespace(returncode=validation_exit if command[3] == 'val' else 0)

    monkeypatch.setattr(obb.subprocess, 'run', run)
    if validation_exit:
        with pytest.raises(SystemExit) as error:
            obb.main()
        assert error.value.code == validation_exit
    else:
        obb.main()
    assert [call[0] for call in calls] == (['train', 'val'] if validation_exit else ['train', 'val', 'test'])
    validation = calls[1]
    assert '--select-confidence' in validation
    assert Path(validation[validation.index('--weights') + 1]).name == 'best.pt'
    if not validation_exit:
        test = calls[2]
        assert test[test.index('--weights') + 1] == validation[validation.index('--weights') + 1]
        assert Path(test[test.index('--threshold-from') + 1]).parent == Path(validation[validation.index('--output') + 1])


def test_train_exports_validation_map_for_matlab(tmp_path, monkeypatch):
    raw, annotations, _ = make_data(tmp_path)
    dataset = tmp_path / 'dataset'
    split_dataset(raw, annotations, dataset, classes=['barcode'])
    output = tmp_path / 'training'

    class Model:
        def train(self, **kwargs):
            output.mkdir()
            (output / 'results.csv').write_text(
                '  epoch , time, metrics/mAP50(B) , metrics/mAP50-95(B)\n'
                '1,10,0.61074,0.38285\n2,17,0.79729,0.52057\n'
            )

    monkeypatch.setattr('src.obb_workflow.open_obb_model', lambda path: Model())
    main(['train', '--weights', 'weights.pt', '--dataset', str(dataset), '--output', str(output)])

    with (output / 'matlab_training_map.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [
        {'epoch': '1', 'map50': '0.61074', 'map50_95': '0.38285'},
        {'epoch': '2', 'map50': '0.79729', 'map50_95': '0.52057'},
    ]


def test_test_rejects_threshold_from_another_model(tmp_path, monkeypatch):
    raw, annotations, _ = make_data(tmp_path)
    dataset = tmp_path / 'dataset'
    split_dataset(raw, annotations, dataset)
    weights = tmp_path / 'weights.pt'
    weights.write_bytes(b'model')
    val = tmp_path / 'validation.json'
    val.write_text(json.dumps({'split': 'val', 'provenance': {'model_sha256': 'other'}}))

    class Model:
        names = {0: 'barcode', 1: 'label', 2: 'parcel'}
        def val(self, **kwargs):
            pytest.fail('Test must stop before evaluation when provenance differs')

    monkeypatch.setattr('src.obb_workflow.open_obb_model', lambda path: Model())
    with pytest.raises(ValueError, match='exact weights and dataset'):
        main(['test', '--weights', str(weights), '--dataset', str(dataset),
              '--output', str(tmp_path / 'output'), '--threshold-from', str(val)])
