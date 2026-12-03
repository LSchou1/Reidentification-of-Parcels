"""Parcel-relative label and barcode positions from OBB detections."""
from .placement import extract_placements, placements_from_yolo

__all__ = ['extract_placements', 'placements_from_yolo']
