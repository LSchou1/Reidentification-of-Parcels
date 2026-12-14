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

def getVolume(parcelContour, depthMap, frameForIntrinsics, distanceToConveyorInmm):
    # Get camera intrinsics
    intrinsics = estimate_intrinsics(frameForIntrinsics)
    matrix = intrinsics.camera_matrix
    focalX = matrix.fx
    focalY = matrix.fy

    # Create mask for pixels inside contour
    mask = np.zeros(depthMap.shape, dtype=np.uint8)
    cv2.drawContours(mask, [parcelContour], -1, 1, thickness=cv2.FILLED)

    # Get valid heights
    heights = depthMap[(mask == 1) & np.isfinite(depthMap)]

    # Calculate median height
    medianHeight = np.median(heights)

    # Calculate pixel area at median height
    pixelDistance = distanceToConveyorInmm - medianHeight
    pixelArea = pixelDistance**2 / (focalX * focalY)

    # Calculate parcel area
    areaInmm2 = cv2.contourArea(parcelContour) * pixelArea

    # Calculate volume
    volumeInmm3 = areaInmm2 * medianHeight
    volumeIncm3 = volumeInmm3 / 1000.0

    return volumeIncm3
