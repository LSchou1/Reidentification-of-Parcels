"""Height statistics above the belt."""

import numpy as np


def measure_parcel_height(parcel, parcel_heights):
    parcel.max_height_mm = float(np.percentile(parcel_heights, 99))
    parcel.mean_height_mm = float(parcel_heights.mean())
