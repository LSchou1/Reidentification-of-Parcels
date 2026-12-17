"""Mean LAB colour of all label pixels.

Includes the label print; no print removal is applied.
"""

import numpy as np


def measure_label_color(label, lab):
    if label.mask.any():
        label.paper_lab = np.mean(lab[label.mask], axis=0).tolist()
