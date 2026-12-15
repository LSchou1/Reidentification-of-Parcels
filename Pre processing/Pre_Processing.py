import argparse
import os
from pathlib import Path

import cv2
import numpy as np

zivid_bin = Path(r"C:\Program Files\Zivid\bin")
if zivid_bin.is_dir() and hasattr(os, "add_dll_directory"):
    _zivid_dll_directory = os.add_dll_directory(str(zivid_bin))

import zivid
from zivid.experimental.calibration import estimate_intrinsics


DEFAULT_CONVEYOR_SPEED_MM_S = 200.0
DEFAULT_COLOR_DELAY_S = 0.09

#finder bælte normal vektoren i camera frame
def conveyor_direction_in_camera_frame(camera_to_conveyor):
    belt_normal = camera_to_conveyor[2, :3]
    image_down = np.array([0.0, 1.0, 0.0])
    direction = image_down - np.dot(image_down, belt_normal) * belt_normal
    return direction / np.linalg.norm(direction)

#tror den får pixelsne i den der "ideal kamera" med 0,1 whatever settings, så man kan rykke rundt på det uden at bekymre sig om distortion
def project(points, intrinsics):
    matrix = intrinsics.camera_matrix
    distortion = intrinsics.distortion
    x = points[:, 0] / points[:, 2]
    y = points[:, 1] / points[:, 2]
    r2 = x * x + y * y
    radial = 1 + distortion.k1 * r2 + distortion.k2 * r2**2 + distortion.k3 * r2**3
    x_distorted = x * radial + 2 * distortion.p1 * x * y + distortion.p2 * (r2 + 2 * x * x)
    y_distorted = y * radial + distortion.p1 * (r2 + 2 * y * y) + 2 * distortion.p2 * x * y
    return matrix.fx * x_distorted + matrix.cx, matrix.fy * y_distorted + matrix.cy

#bilinear sampling, så man kan få farven på et punkt der ikke er præcis på en pixel
def sample_bilinear(image, u, v):
    u0 = np.floor(u).astype(int)
    v0 = np.floor(v).astype(int)
    u1 = np.minimum(u0 + 1, image.shape[1] - 1)
    v1 = np.minimum(v0 + 1, image.shape[0] - 1)
    wu = (u - u0)[:, None]
    wv = (v - v0)[:, None]
    top = image[v0, u0] * (1 - wu) + image[v0, u1] * wu
    bottom = image[v1, u0] * (1 - wu) + image[v1, u1] * wu
    return np.rint(top * (1 - wv) + bottom * wv).astype(np.uint8)

def resample_colors(xyz, image, shift_mm, direction, intrinsics):
    colors = image.copy()
    points = xyz.reshape(-1, 3)
    indices = np.flatnonzero(~np.isnan(points[:, 2]))
    height, width = image.shape[:2]
    inside = np.zeros((height, width), bool)
    flat_colors = colors.reshape(-1, image.shape[2])
    flat_inside = inside.ravel()
    u, v = project(points[indices] - shift_mm * direction, intrinsics)
    keep = (u >= -0.5) & (u <= width - 0.5) & (v >= -0.5) & (v <= height - 0.5)
    selected = indices[keep]
    flat_colors[selected] = sample_bilinear(
        image, np.clip(u[keep], 0, width - 1), np.clip(v[keep], 0, height - 1)
    )
    flat_inside[selected] = True
    return colors, inside

def correctConveyorColors(frame, conveyorSpeedInmmPerS, cameraToConveyor, delayInS):
    pointCloud = frame.point_cloud()
    xyzCamera = pointCloud.copy_data("xyz")
    cloudBgr = cv2.cvtColor(pointCloud.copy_data("bgra_srgb"), cv2.COLOR_BGRA2BGR)

    shiftMm = conveyorSpeedInmmPerS * delayInS
    direction = conveyor_direction_in_camera_frame(cameraToConveyor)
    correctedImage, inside = resample_colors(xyzCamera, cloudBgr, shiftMm, direction, estimate_intrinsics(frame)) 
    validPoints = int(np.count_nonzero(~np.isnan(xyzCamera[:, :, 2])))

    print(
        f"Color correction: delay {delayInS * 1000:.2f} ms, shift {shiftMm:.2f} mm; "
        f"sampled {int(inside.sum())}/{validPoints} valid 3D points."
    )


    xyzConveyor = xyzCamera @ cameraToConveyor[:3, :3].T + cameraToConveyor[:3, 3]
    depthMap = xyzConveyor[:, :, 2].astype(np.float32)
    return depthMap, correctedImage

#note at vores 3d image er i float32, ikke uint8, da der godt kan være pakker over 255mm
def framePreProcessing(frame, transformationMatrixFilepath, conveyorSpeedInmmPerS, delayInS=DEFAULT_COLOR_DELAY_S):
    cameraToConveyor = np.array(zivid.Matrix4x4(transformationMatrixFilepath), dtype=np.float32)
    return correctConveyorColors(frame, conveyorSpeedInmmPerS, cameraToConveyor, delayInS)


