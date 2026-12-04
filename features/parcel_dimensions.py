"""Length and width of the parcel footprint."""


def measure_parcel_dimensions(parcel, rect, cell):
    (w, h) = rect[1]
    parcel.length_mm, parcel.width_mm = float(max(w, h) * cell), float(min(w, h) * cell)
