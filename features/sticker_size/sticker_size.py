from math import dist
import sys
import os
import glob
import re
from matplotlib import pyplot as plt
from pathlib import Path

import random as rd
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
zivid_bin = r"C:\Program Files\Zivid\bin"
if os.path.exists(zivid_bin):
    os.add_dll_directory(zivid_bin)
import zivid
from zivid.experimental.calibration import estimate_intrinsics

#corners skulle gerne være en liste af 4 (x,y) tuples.
def getStickerSize(corners, depthMap, frameForIntrinsics, distanceToConveyorInmm):
    intrinsics = estimate_intrinsics(frameForIntrinsics)
    matrix = intrinsics.camera_matrix

    # Calculate average height at the four corners
    heights = [
        depthMap[int(y), int(x)]
        for x, y in corners
    ]
    meanHeight = float(np.mean(heights))

    # Calculate distance from camera to sticker
    distanceToSticker = distanceToConveyorInmm - meanHeight

    # Calculate convex hull around input points
    points = np.array(corners, dtype=np.float32)
    contour = cv2.convexHull(points)

    # Calculate minimum-area bounding rectangle
    boundingBox = cv2.minAreaRect(contour)
    pixelDimension1, pixelDimension2 = boundingBox[1]

    # Convert pixel dimensions to mm
    dimension1 = pixelDimension1 * distanceToSticker / matrix.fx
    dimension2 = pixelDimension2 * distanceToSticker / matrix.fy

    return dimension1, dimension2
