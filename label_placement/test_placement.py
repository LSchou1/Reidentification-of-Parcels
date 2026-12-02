import numpy as np
import pytest

from label_placement import extract_placements, placements_from_yolo


def detection(category, x, y, width, height):
    return {'class': category, 'points': [[x, y], [x + width, y],
            [x + width, y + height], [x, y + height]], 'confidence': .9}


def scene():
    return [detection('parcel', 0, 0, 200, 100), detection('label', 40, 20, 20, 10),
            detection('barcode', 42, 22, 10, 4)]


@pytest.mark.parametrize('angle', [0, 25, -40, 90, 180])
def test_position_with_translation_scale_and_rotation(angle):
    detections = scene()
    theta = np.radians(angle)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    for item in detections:
        item['points'] = (np.asarray(item['points']) @ rotation.T * 3 + [400, 200]).tolist()
    result = extract_placements(detections)
    expected = [.75, .75] if angle == 180 else [.25, .25]
    assert result['parcels'][0]['items'][0]['center_uv'] == pytest.approx(expected)
    assert len(result['parcels'][0]['items']) == 2
    assert result['unassigned'] == []


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('offset', range(4))
def test_corner_order_does_not_change_position(reverse, offset):
    detections = scene()
    points = np.roll(detections[0]['points'], offset, axis=0)
    detections[0]['points'] = points[::-1] if reverse else points
    result = extract_placements(detections)
    assert result['parcels'][0]['items'][0]['center_uv'] == pytest.approx([.25, .25])


def test_multiple_parcels_and_ambiguous_objects():
    detections = [detection('parcel', 0, 0, 200, 100),
                  detection('parcel', 150, 0, 200, 100),
                  detection('label', 20, 20, 10, 10),
                  detection('barcode', 250, 20, 10, 10),
                  detection('label', 170, 20, 10, 10),
                  detection('barcode', 500, 20, 10, 10)]
    result = extract_placements(detections)
    assert [p['items'][0]['detection_index'] for p in result['parcels']] == [2, 3]
    assert [item['reason'] for item in result['unassigned']] == ['overlapping_parcels', 'no_parcel']
    assert result['unassigned'][0]['candidate_parcel_indices'] == [0, 1]


def test_empty_and_missing_parcel():
    assert extract_placements([]) == {'parcels': [], 'unassigned': []}
    result = extract_placements([detection('label', 0, 0, 10, 10)])
    assert result['unassigned'][0]['reason'] == 'no_parcel'


@pytest.mark.parametrize('points', [[0]*8, [0]*7, [float('nan')]*8,
                                   [0, 0, 10, 10, 10, 0, 0, 10]])
def test_invalid_boxes_are_rejected(points):
    with pytest.raises(ValueError):
        extract_placements([{'class': 'parcel', 'points': points}])


def test_actual_ultralytics_result_adapter():
    import torch
    from ultralytics.engine.results import Results
    result = Results(np.zeros((100, 200, 3), dtype=np.uint8), path='example.png',
                     names={0: 'barcode', 1: 'label', 2: 'parcel'},
                     obb=torch.tensor([[100, 50, 200, 100, 0, .9, 2],
                                       [50, 25, 20, 10, 0, .8, 1]]))
    features = placements_from_yolo(result)
    assert features['parcels'][0]['items'][0]['center_uv'] == pytest.approx([.25, .25])
