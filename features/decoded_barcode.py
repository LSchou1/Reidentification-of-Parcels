"""Decoded values collected from the scanner observations."""


def label_barcode_values(barcodes):
    return sorted({barcode.text for barcode in barcodes if barcode.decoded})


def parcel_barcode_values(labels):
    return sorted({text for label in labels for text in label.texts})
