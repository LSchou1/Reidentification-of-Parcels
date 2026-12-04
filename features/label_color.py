"""Lab colour of the label paper."""

import numpy as np


def measure_label_color(label, paper_lab, ink):
    paper = label.mask & ~ink
    if paper.any():
        label.paper_lab = np.median(paper_lab[paper], axis=0).tolist()
