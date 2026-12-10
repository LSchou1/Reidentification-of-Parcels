"""Describe labels and barcodes in a parcel's local 2D coordinate system."""
import numpy as np

from ..helpers import box_points


def extract_placements(detections):
    """Place labels and barcodes whose centre is inside exactly one parcel.

    Each detection has a class, four pixel corners, and optional confidence.
    Detection indices refer to the current image.
    """
    parcels = []
    objects = []

    # Store parcel boxes with their axes and collect the labels and barcodes.
    for index, detection in enumerate(detections):
        category = detection['class']
        if category not in ('parcel', 'label', 'barcode'):
            continue
        points = box_points(detection['points'])
        item = {'detection_index': index, 'class': category, 'points': points.tolist(),
                'confidence': detection.get('confidence')}
        if category == 'parcel':
            item['items'] = []
            parcels.append((item, parcel_frame(points)))
        else:
            objects.append((item, points))

    # An object belongs to a parcel when its centre is inside that parcel alone.
    unassigned = []
    edge_tolerance = 1e-8
    for item, corners in objects:
        centre_px = corners.mean(axis=0)
        matching_parcels = []
        for parcel, frame in parcels:
            centre_uv = _parcel_coordinates(centre_px, frame)
            u, v = centre_uv
            # A centre inside the box is between 0 and 1 on both axes.
            u_inside = -edge_tolerance <= u <= 1 + edge_tolerance
            v_inside = -edge_tolerance <= v <= 1 + edge_tolerance
            if u_inside and v_inside:
                matching_parcels.append((parcel, frame, centre_uv))

        if len(matching_parcels) == 1:
            parcel, frame, centre_uv = matching_parcels[0]
            item['center_uv'] = centre_uv.tolist()
            item['corners_uv'] = _parcel_coordinates(corners, frame).tolist()
            parcel['items'].append(item)
        else:
            item['reason'] = 'overlapping_parcels' if matching_parcels else 'no_parcel'
            item['candidate_parcel_indices'] = [
                parcel['detection_index'] for parcel, _, _ in matching_parcels
            ]
            unassigned.append(item)

    parcel_results = [parcel for parcel, _ in parcels]
    return {'parcels': parcel_results, 'unassigned': unassigned}


def parcel_frame(points):
    """Build the parcel's coordinate system from its long and short sides."""
    # Pair A, B, C, D with B, C, D, A to include the edge from D back to A.
    next_corners = np.concatenate((points[1:], points[:1]), axis=0)
    edges = next_corners - points
    edge_lengths = np.linalg.norm(edges, axis=1)
    longest_length = edge_lengths.max()

    # Find the longest edges. Opposite edges describe the same axis.
    directions = []
    for edge, length in zip(edges, edge_lengths):
        if not np.isclose(length, longest_length, rtol=1e-6):
            continue
        direction = edge / length
        x, y = direction
        if x < -1e-8 or (abs(x) <= 1e-8 and y < 0):
            direction = -direction
        directions.append(direction)

    # Point u to the right (down if vertical). On a square, prefer the more horizontal axis.
    u_axis = max(directions, key=lambda axis: (round(float(axis[0]), 8), round(float(axis[1]), 8)))
    # Turning the u direction 90 degrees gives the short side direction.
    v_axis = np.array([-u_axis[1], u_axis[0]])
    axes = np.column_stack((u_axis, v_axis))

    corners_along_axes = points @ axes
    origin_on_axes = corners_along_axes.min(axis=0)
    side_lengths = corners_along_axes.max(axis=0) - origin_on_axes
    return axes, origin_on_axes, side_lengths


def position_on_parcel(parcel_points, object_points):
    """Return the centre of one label or barcode as [u, v] within a parcel OBB."""
    frame = parcel_frame(box_points(parcel_points))
    centre_px = box_points(object_points).mean(axis=0)
    return _parcel_coordinates(centre_px, frame).tolist()


def _parcel_coordinates(pixel_points, frame):
    """Express pixel positions as fractions of the long and short sides."""
    axes, origin_on_axes, side_lengths = frame
    # Each column in axes gives a direction to measure along.
    points_along_axes = pixel_points @ axes
    distance_from_corner = points_along_axes - origin_on_axes

    # For example, 50 pixels along a 200-pixel side gives 0.25.
    return distance_from_corner / side_lengths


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
