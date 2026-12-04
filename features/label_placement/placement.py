"""Describe labels and barcodes in a parcel's local 2D coordinate system."""
import numpy as np


def box_points(values):
    """Accept four consecutive OBB corners, either flat or as four [x, y] pairs."""
    points = np.asarray(values, dtype=float)
    if points.size != 8 or not np.isfinite(points).all():
        raise ValueError('An OBB must contain eight finite coordinates.')
    points = points.reshape(4, 2)
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    tolerance = 1e-4 * max(lengths)
    if (min(lengths) <= 1e-8
            or not np.allclose(edges[0], -edges[2], atol=tolerance)
            or not np.allclose(edges[1], -edges[3], atol=tolerance)
            or abs(np.dot(edges[0], edges[1])) > 1e-4 * lengths[0] * lengths[1]):
        raise ValueError('Expected rectangular OBB corners in clockwise or counterclockwise order.')
    return points


def parcel_frame(points):
    """Choose the long side as u, and its perpendicular as v (image y points down)."""
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    directions = []
    for edge, length in zip(edges, lengths):
        if not np.isclose(length, max(lengths), rtol=1e-6):
            continue
        direction = edge / length
        # Fix the sign independently of which corner YOLO lists first.
        if direction[0] < -1e-8 or (abs(direction[0]) <= 1e-8 and direction[1] < 0):
            direction = -direction
        directions.append(direction)
    # For equal-length sides, choose the one pointing most towards image-right.
    u_axis = max(directions, key=lambda direction: (round(float(direction[0]), 8),
                                                   round(float(direction[1]), 8)))
    v_axis = np.array([-u_axis[1], u_axis[0]])
    axes = np.column_stack((u_axis, v_axis))
    projected = points @ axes
    minimum = projected.min(axis=0)
    size = projected.max(axis=0) - minimum
    return axes, minimum, size


def _relative_coordinates(points, frame):
    axes, minimum, size = frame
    return (points @ axes - minimum) / size


def position_on_parcel(parcel_points, object_points):
    """Return the centre of one label or barcode as [u, v] within a parcel OBB."""
    frame = parcel_frame(box_points(parcel_points))
    centre = box_points(object_points).mean(axis=0)
    return _relative_coordinates(centre, frame).tolist()


def extract_placements(detections):
    """Return per-parcel positions plus objects without an unambiguous owner.

    Input: dictionaries with class, points (pixel corners), and optional confidence.
    Detection indices identify objects in this image only, not across frames.
    An object belongs to a parcel when its centre lies inside exactly one parcel.
    """
    parcels = []
    objects = []
    parcel_frames = []
    for index, detection in enumerate(detections):
        category = detection['class']
        if category not in ('parcel', 'label', 'barcode'):
            continue
        points = box_points(detection['points'])
        item = {'detection_index': index, 'class': category, 'points': points.tolist(),
                'confidence': detection.get('confidence')}
        if category == 'parcel':
            item['items'] = []
            parcels.append(item)
            parcel_frames.append((item, parcel_frame(points)))
        else:
            objects.append((item, points))

    unassigned = []
    for item, points in objects:
        centre = points.mean(axis=0)
        candidates = []
        for parcel, frame in parcel_frames:
            centre_uv = _relative_coordinates(centre, frame)
            if np.all(centre_uv >= -1e-8) and np.all(centre_uv <= 1 + 1e-8):
                candidates.append((parcel, frame, centre_uv))
        if len(candidates) != 1:
            item['reason'] = 'no_parcel' if not candidates else 'overlapping_parcels'
            item['candidate_parcel_indices'] = [parcel['detection_index']
                                                for parcel, _, _ in candidates]
            unassigned.append(item)
            continue
        parcel, frame, centre_uv = candidates[0]
        item['center_uv'] = centre_uv.tolist()
        item['corners_uv'] = _relative_coordinates(points, frame).tolist()
        parcel['items'].append(item)
    return {'parcels': parcels, 'unassigned': unassigned}


def placements_from_yolo(result):
    """Convert one Ultralytics OBB Results object to placement features."""
    if result.obb is None:
        raise ValueError('Expected an OBB result, not axis-aligned object detection.')
    corners = result.obb.xyxyxyxy.cpu().tolist()
    classes = result.obb.cls.cpu().tolist()
    confidences = result.obb.conf.cpu().tolist()
    detections = []
    for points, class_id, confidence in zip(corners, classes, confidences):
        detections.append({'class': result.names[int(class_id)], 'points': points,
                           'confidence': confidence})
    return extract_placements(detections)
