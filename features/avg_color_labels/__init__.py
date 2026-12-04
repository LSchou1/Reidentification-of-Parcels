"""Average parcel and label colours in the OpenCV 8-bit Lab encoding."""
import cv2
import numpy as np


def contour(points):
    """Make an OpenCV contour from image-pixel vertices in boundary order."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("A contour needs at least three finite (x, y) points.")
    return np.rint(points).astype(np.int32).reshape(-1, 1, 2)


def sticker_contour(points):
    # getParcelColor truncates fractional sticker coordinates before filling.
    return cv2.convexHull(contour(np.trunc(points)))


def _filled_mask(image_shape, boundaries):
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    for boundary in boundaries:
        cv2.drawContours(mask, [boundary], -1, 1, cv2.FILLED)
    return mask


def _lab_stats(lab_image, boundary, excluded):
    mask = _filled_mask(lab_image.shape, [boundary])
    box_pixels = cv2.countNonZero(mask)
    mask[excluded != 0] = 0
    used_pixels = cv2.countNonZero(mask)
    return {
        'box_pixels': box_pixels,
        'used_pixels': used_pixels,
        'mean_lab': list(cv2.mean(lab_image, mask=mask)[:3]) if used_pixels else None,
    }


def _to_lab8(image):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a uint8 BGR image with three channels.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)


def average_lab(image, boundary, excluded=()):
    """Return the Lab8 mean of one region after masking the supplied sticker polygons."""
    lab_image = _to_lab8(image)
    excluded_mask = _filled_mask(image.shape, map(sticker_contour, excluded))
    return _lab_stats(lab_image, contour(boundary), excluded_mask)['mean_lab']


def average_colors(image, detections):
    """Measure a BGR uint8 image using contours and sticker polygons in image pixels."""
    lab_image = _to_lab8(image)
    parcels = detections['parcels']
    for parcel in parcels:
        if 'contour_px' not in parcel:
            raise ValueError("A parcel needs contour_px in the 2D image. "
                             "YOLO box points alone are not a parcel contour.")

    items = [item for parcel in parcels for item in parcel['items']]
    items.extend(detections.get('unassigned', []))
    barcode_regions = [sticker_contour(item['points']) for item in items if item['class'] == 'barcode']
    label_regions = [sticker_contour(item['points']) for item in items if item['class'] == 'label']
    barcode_mask = _filled_mask(image.shape, barcode_regions)
    markings_mask = _filled_mask(image.shape, label_regions) | barcode_mask

    def describe(category, item, boundary, excluded_mask):
        return {'class': category, 'detection_index': item['detection_index'],
                **_lab_stats(lab_image, boundary, excluded_mask)}

    results = []
    for parcel in parcels:
        entry = describe('parcel', parcel, contour(parcel['contour_px']), markings_mask)
        entry['labels'] = [
            describe('label', label, sticker_contour(label['points']), barcode_mask)
            for label in parcel['items'] if label['class'] == 'label'
        ]
        results.append(entry)
    return results


def average_from_zivid(analysis):
    """Measure a Zivid FrameAnalysis using its original 2D view."""
    mapping = analysis.mapping
    scale = [mapping.col_stride, mapping.row_stride]
    offset = [mapping.col_offset, mapping.row_offset]

    def sticker_items(labels, first_label_index):
        items = []
        for index, label in enumerate(labels, start=first_label_index):
            # Only actual label regions contribute a paper colour.
            if label.boundary != 'barcode_only':
                items.append({'class': 'label', 'points': label.corners_px, 'detection_index': index})
            items.extend({'class': 'barcode', 'points': barcode.corners_px} for barcode in label.barcodes)
        return items

    parcels = []
    label_index = 0
    for index, observation in enumerate(analysis.parcels):
        points = observation.parcel.contour.reshape(-1, 2)
        parcels.append({
            'contour_px': points * scale + offset,
            'detection_index': index,
            'items': sticker_items(observation.labels, label_index),
        })
        label_index += len(observation.labels)
    detections = {'parcels': parcels, 'unassigned': sticker_items(analysis.unassigned_labels, label_index)}
    return average_colors(analysis.bgr, detections)
