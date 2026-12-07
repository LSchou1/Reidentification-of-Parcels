import cv2
import numpy as np
import zxingcpp

from zxing_decode.decode import decode_barcode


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
