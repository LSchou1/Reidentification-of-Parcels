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

from ..bounding_cube.parcel_bounding_cube import getBoundingCube
from ..volume.parcel_volume import getVolume


def getSquareness(parcelContour, depthMap, frameForIntrinsics, distanceToConveyorInmm):
    parcelVolume = getVolume(parcelContour, depthMap, frameForIntrinsics, distanceToConveyorInmm)
    d1, d2, d3 = getBoundingCube(parcelContour, depthMap, frameForIntrinsics, distanceToConveyorInmm)

    boundingBoxVolume = (d1*d2*d3) / 1000
    squareness = parcelVolume/boundingBoxVolume

    return squareness
