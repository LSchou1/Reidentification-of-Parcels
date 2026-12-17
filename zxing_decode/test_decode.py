import cv2
import numpy as np
import zxingcpp

from zxing_decode.decode import decode_barcode, decode_preprocessing


def test_decodes_barcode_inside_its_oriented_box():
    barcode = zxingcpp.create_barcode('123456789012', zxingcpp.BarcodeFormat.Code128)
    bitmap = np.asarray(zxingcpp.write_barcode_to_image(barcode, scale=3))
    image = np.full((bitmap.shape[0] + 40, bitmap.shape[1] + 40), 255, dtype=np.uint8)
    image[20:20 + bitmap.shape[0], 20:20 + bitmap.shape[1]] = bitmap
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    corners = [
        [15, 15], [25 + bitmap.shape[1], 15],
        [25 + bitmap.shape[1], 25 + bitmap.shape[0]], [15, 25 + bitmap.shape[0]],
    ]

    result = decode_barcode(image, corners)

    assert (result.status, result.text) == ('decoded', '123456789012')


def test_rejects_non_convex_barcode_boxes():
    image = np.zeros((20, 20, 3), dtype=np.uint8)

    assert decode_barcode(image, [[1, 1], [10, 10], [10, 1], [1, 10]]).status == 'unread'


def test_preprocessing_recovers_a_slanted_code_without_counting_it_twice():
    barcode = zxingcpp.create_barcode('123456789012', zxingcpp.BarcodeFormat.Code128)
    bitmap = np.asarray(zxingcpp.write_barcode_to_image(barcode, scale=3))
    h, w = bitmap.shape
    gray = cv2.copyMakeBorder(bitmap, 30, 30, 80, 80, cv2.BORDER_CONSTANT, value=255)
    rotation = cv2.getRotationMatrix2D((gray.shape[1] / 2, gray.shape[0] / 2), 37, 1)
    rotated = cv2.warpAffine(gray, rotation, (gray.shape[1] + 100, gray.shape[0] + 120), borderValue=255)
    corners = cv2.transform(np.float32([[[78, 28], [82 + w, 28], [82 + w, 32 + h], [78, 32 + h]]]), rotation)[0]
    image = cv2.cvtColor(rotated, cv2.COLOR_GRAY2BGR)

    assert decode_barcode(image, corners).status == 'unread'
    results = decode_preprocessing(image, corners)
    assert results['deskew'] == results['sharpen'] == results['combined']
    assert (results['combined'].status, results['combined'].text) == ('decoded', '123456789012')


def test_preprocessing_marks_two_different_in_box_reads_ambiguous():
    bitmaps = [
        np.asarray(zxingcpp.write_barcode_to_image(
            zxingcpp.create_barcode(text, zxingcpp.BarcodeFormat.Code128), scale=3,
        ))
        for text in ('123456789012', '876543210987')
    ]
    gray = np.vstack([bitmaps[0], np.full((40, bitmaps[0].shape[1]), 255, dtype=np.uint8), bitmaps[1]])
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    height, width = gray.shape
    corners = [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]

    result = decode_preprocessing(image, corners)['combined']

    assert (result.status, result.text) == ('ambiguous', None)
