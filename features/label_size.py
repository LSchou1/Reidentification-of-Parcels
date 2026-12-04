"""Label side lengths from its corners on the fitted plane."""

from .helpers import _quad_sides


def measure_label_size(label, corners_uv):
    label.length_mm, label.width_mm = _quad_sides(corners_uv)
