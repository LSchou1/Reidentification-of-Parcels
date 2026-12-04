"""Barcode dimensions on the label plane."""

from .helpers import _quad_sides


def measure_barcode_size(barcode, code_uv):
    if barcode.geometry in ("refined", "yolo"):
        barcode.length_mm, barcode.height_mm = _quad_sides(code_uv)
