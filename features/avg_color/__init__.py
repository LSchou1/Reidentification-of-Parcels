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


def measure(lab_image, boundary, excluded, category, detection_index):
    mask = np.zeros(lab_image.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [boundary], -1, 1, cv2.FILLED)
    region_pixels = cv2.countNonZero(mask)
    mask[excluded != 0] = 0
    used_pixels = cv2.countNonZero(mask)
    return {
        'class': category,
        'detection_index': detection_index,
        'box_pixels': region_pixels,
        'used_pixels': used_pixels,
        'mean_lab': list(cv2.mean(lab_image, mask=mask)[:3]) if used_pixels else None,
    }


def average_colors(image, detections):
    """Measure a BGR uint8 image using contours and sticker polygons in image pixels."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a uint8 BGR image with three channels.")

    parcels = detections['parcels']
    for parcel in parcels:
        if 'contour_px' not in parcel:
            raise ValueError("A parcel needs contour_px in the 2D image. "
                             "YOLO box points alone are not a parcel contour.")

    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    items = [item for parcel in parcels for item in parcel['items']]
    items.extend(detections.get('unassigned', []))
    barcodes = np.zeros(image.shape[:2], dtype=np.uint8)
    markings = np.zeros_like(barcodes)
    for item in items:
        if item['class'] == 'barcode':
            cv2.drawContours(barcodes, [sticker_contour(item['points'])], -1, 1, cv2.FILLED)
        elif item['class'] == 'label':
            cv2.drawContours(markings, [sticker_contour(item['points'])], -1, 1, cv2.FILLED)
    markings |= barcodes

    results = []
    for parcel in parcels:
        entry = measure(lab_image, contour(parcel['contour_px']), markings,
                        'parcel', parcel['detection_index'])
        entry['labels'] = [
            measure(lab_image, sticker_contour(item['points']), barcodes,
                    'label', item['detection_index'])
            for item in parcel['items'] if item['class'] == 'label'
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
