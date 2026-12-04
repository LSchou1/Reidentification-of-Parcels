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



def getParcelColor(parcelContour, image2D, listOfStickerCorners):
    # Convert image to LAB color space
    imageLAB = cv2.cvtColor(image2D, cv2.cv2.COLOR_BGR2LAB)

    # Create mask for parcel
    parcelMask = np.zeros(image2D.shape[:2], dtype=np.uint8)
    cv2.drawContours(parcelMask, [parcelContour], -1, 255, thickness=cv2.FILLED)

    # Remove sticker areas from parcel mask
    for stickerCorners in listOfStickerCorners:
        points = np.array(stickerCorners, dtype=np.int32)
        stickerContour = cv2.convexHull(points)

        stickerMask = np.zeros(image2D.shape[:2], dtype=np.uint8)
        cv2.drawContours(stickerMask, [stickerContour], -1, 255, thickness=cv2.FILLED)

        parcelMask[stickerMask == 255] = 0

    # Get LAB pixels inside parcel, excluding stickers
    parcelPixels = imageLAB[parcelMask == 255]

    averageColor = np.mean(parcelPixels, axis=0)

    return averageColor.tolist()
