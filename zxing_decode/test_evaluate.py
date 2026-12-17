import csv
import json

import cv2
import numpy as np
import pytest

from zxing_decode import evaluate
from zxing_decode.evaluate import validate_output_directory


def test_output_directory_must_be_new_and_within_root(tmp_path):
    root = tmp_path / 'reports'
    root.mkdir()
    output = root / 'pilot'

    assert validate_output_directory(output, root) == output.resolve()
    with pytest.raises(ValueError, match='new folder below'):
        validate_output_directory(root, root)
    with pytest.raises(ValueError, match='new folder below'):
        validate_output_directory(tmp_path / 'outside', root)
    output.mkdir()
    with pytest.raises(ValueError, match='new folder below'):
        validate_output_directory(output, root)


def test_output_directory_rejects_parent_traversal(tmp_path):
    root = tmp_path / 'reports'
    root.mkdir()

    with pytest.raises(ValueError, match='new folder below'):
        validate_output_directory(root / '..' / 'outside', root)


def test_comparison_picture_shows_both_methods_and_decoded_values(monkeypatch):
    image = np.full((160, 240, 3), 100, dtype=np.uint8)
    original = image.copy()
    methods = {
        'yolo_zxing': {'predictions': [
            {'points': [20, 30, 80, 20, 90, 70, 30, 80], 'status': 'unread', 'confidence': 0.9, 'text': None},
        ]},
        'zivid_api': {'predictions': [
            {'points': [100, 30, 180, 30, 180, 90, 100, 90], 'status': 'decoded',
             'kind': '1d', 'format': 'Code128', 'text': '123456'},
        ]},
    }
    labels = []
    put_text = cv2.putText

    def capture_text(canvas, text, *args):
        labels.append(text)
        return put_text(canvas, text, *args)

    monkeypatch.setattr(cv2, 'putText', capture_text)
    picture = evaluate.draw_comparison(image, methods)

    assert np.array_equal(image, original)
    assert picture.shape[1] == 1920
    assert any('YOLO + ZXing' in label for label in labels)
    assert any('Zivid API' in label for label in labels)
    assert any('#1 | unread' in label for label in labels)
    assert any('#1 | decoded | 1d | Code128 |' in label and '123456' in label for label in labels)
    assert np.any((picture[:, :960, 2] > 200) & (picture[:, :960, 1] < 90))
    assert np.any((picture[:, 960:, 1] > 200) & (picture[:, 960:, 2] < 90))


def test_comparison_picture_clips_boxes_to_photo():
    image = np.full((100, 960, 3), 100, dtype=np.uint8)
    methods = {'yolo_zxing': {'predictions': [
        {'points': [800, -10, 900, -10, 900, 20, 800, 20],
         'status': 'unread', 'confidence': 0.9, 'text': None},
    ]}}

    picture = evaluate.draw_comparison(image, methods)
    header = picture[:int(82 * 0.8), 800:901]
    photo = picture[int(82 * 0.8):int(82 * 0.8) + 100, 800:901]

    assert not np.any((header[:, :, 2] > 200) & (header[:, :, 1] < 90))
    assert np.any((photo[:, :, 2] > 200) & (photo[:, :, 1] < 90))


@pytest.mark.parametrize('preprocessing', [False, True])
def test_evaluation_writes_image_when_only_zxing_is_run(tmp_path, monkeypatch, preprocessing):
    image_path = tmp_path / 'frame.png'
    assert cv2.imwrite(str(image_path), np.full((160, 240, 3), 100, dtype=np.uint8))
    report_path = tmp_path / 'report.json'
    report_path.write_text('{}', encoding='utf-8')
    points = [20, 30, 80, 20, 90, 70, 30, 80]
    sample = {
        'file': image_path, 'scenario': 'test', 'references': [{'points': points}],
        'predictions': [{'points': points, 'confidence': 0.9}],
    }
    monkeypatch.setattr(evaluate, 'validate_output_directory', lambda path: path)
    monkeypatch.setattr(evaluate, 'load_test', lambda *_: ({'frame.png': sample}, {'dataset_sha256': 'test'}))
    output = tmp_path / 'result'

    args = ['--mode', 'yolo-zxing', '--ml-report', str(report_path), '--output', str(output)]
    if preprocessing:
        args.append('--compare-preprocessing')
    evaluate.main(args)

    methods = {'yolo_zxing'}
    if preprocessing:
        methods.update({'yolo_zxing_padded', 'yolo_zxing_deskew', 'yolo_zxing_sharpen', 'yolo_zxing_combined'})
    with (output / 'summary.csv').open(encoding='utf-8', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['scenario'] == row['kind'] == 'all']
    assert {row['method'] for row in rows} == methods
    assert all((row['tp'], row['decoded_matched']) == ('1', '0') for row in rows)
    results = json.loads((output / 'details.json').read_text(encoding='utf-8'))['frames']['frame.png']['methods']
    assert all(result['predictions'][0]['points'] == points for result in results.values())
    picture = evaluate.read_pixels(output / 'images' / 'frame.jpg')
    assert picture.shape[1] == 960
