"""Parcel volume from the footprint and heights."""

import numpy as np


def measure_parcel_volume(parcel, footprint, cell_heights, parcel_heights, cell):
    # Empty cells inside the outline (holes in the point cloud) get the median parcel height.
    footprint_heights = np.where(cell_heights > 0, cell_heights, np.median(parcel_heights))[footprint.astype(bool)]
    parcel.volume_cm3 = float(footprint_heights.sum() * cell * cell / 1000.0)
