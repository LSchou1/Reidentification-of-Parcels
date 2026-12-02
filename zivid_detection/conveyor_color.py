"""
Moving-conveyor color correction: give each 3D point the color it had in the 2D image.

In a 2D+3D capture the color image is acquired before the 3D. When the scene moves on a conveyor, the objects have
moved by the time the 3D is acquired, so the raw colors land on the wrong points. Each 3D point is shifted back along
the conveyor by speed x delay, projected into the color image, and its color is sampled there.

The delay is the time from the color image to the middle of the 3D images, built from the capture timeline:
    The capture starts with the 2D, and the color image is exposed first.
    The 3D comes last and ends at the acquisition time stored in the ZDF.
    The 3D duration is estimated from the capture settings in the ZDF with the timing model behind the Zivid
    acquisition speed calculator: https://support.zivid.com/en/latest/camera/reference-articles/calculate-3d-capture-speed.html
    Anything between the 2D and the 3D, such as reconfiguring the camera, falls in the gap and adds to the delay.
The capture must have a single 2D acquisition and a single 3D acquisition.

Assumptions:
    The conveyor moves objects from the top to the bottom of the image.
    The transform maps the camera frame to a conveyor frame whose XY plane is the belt plane.
    Everything in the scene moves with the belt. Static parts, such as side rails, get colors shifted by the same
    amount.

Use a negative speed if the color image is acquired after the 3D.
"""

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
import zivid
from zivid.experimental.calibration import estimate_intrinsics


@dataclass(frozen=True)
class _TimingModel:
    frame_overhead_us: float
    readout_us: dict
    patterns: dict


_ZIVID_2_TIMING = _TimingModel(
    202,
    {"all": 3600, "blueSubsample2x2": 3600, "redSubsample2x2": 3600},
    {"phase": 13, "stripe": 32},
)
_ZIVID_2_PLUS_TIMING = _TimingModel(
    202,
    {
        "all": 5950,
        "blueSubsample2x2": 5950,
        "redSubsample2x2": 5950,
        "blueSubsample4x4": 3100,
        "redSubsample4x4": 3100,
    },
    {"phase": 13, "stripe": 26, "omni": 42},
)
_ZIVID_2_PLUS_R_TIMING = _TimingModel(
    202,
    {"all": 3641, "by2x2": 1002, "by4x4": 1002},
    {"phase": 13, "stripe": 26, "omni": 42, "sage": 78},
)
_ZIVID_3_TIMING = _TimingModel(
    202,
    {"all": 5164, "by2x2": 1618, "by4x4": 1618},
    {"phase": 13, "stripe": 26},
)
_TIMING_MODELS = {
    "M70": _ZIVID_2_TIMING,
    "L100": _ZIVID_2_TIMING,
    "M130": _ZIVID_2_PLUS_TIMING,
    "M60": _ZIVID_2_PLUS_TIMING,
    "L110": _ZIVID_2_PLUS_TIMING,
    "MR130": _ZIVID_2_PLUS_R_TIMING,
    "MR60": _ZIVID_2_PLUS_R_TIMING,
    "LR110": _ZIVID_2_PLUS_R_TIMING,
    "XL250": _ZIVID_3_TIMING,
}


@dataclass(frozen=True)
class CaptureTimeline:
    acquisition_ms: float
    color_image_ms: float
    start_3d_ms: float
    middle_3d_ms: float

    @property
    def delay_ms(self) -> float:
        return self.middle_3d_ms - self.color_image_ms


def _microseconds(duration: timedelta) -> float:
    return duration / timedelta(microseconds=1)


def _single_acquisition(acquisitions: list, name: str):
    if len(acquisitions) != 1:
        raise RuntimeError(f"Expected a single {name} acquisition, found {len(acquisitions)}")
    return acquisitions[0]


def capture_timeline(frame: zivid.Frame) -> CaptureTimeline:
    model_name = frame.camera_info.model_name.split()[-1]
    if model_name not in _TIMING_MODELS:
        raise RuntimeError(f"No timing model for {frame.camera_info.model_name}")
    model = _TIMING_MODELS[model_name]
    settings = frame.settings

    exposure_2d_us = _microseconds(_single_acquisition(settings.color.acquisitions, "2D").exposure_time)
    exposure_3d_us = _microseconds(_single_acquisition(settings.acquisitions, "3D").exposure_time)
    image_period_3d_us = max(model.frame_overhead_us + exposure_3d_us, model.readout_us[str(settings.sampling.pixel)])
    pattern_count = model.patterns[str(settings.engine)]

    acquisition_us = _microseconds(frame.info.metrics.acquisition_time)
    start_3d_us = acquisition_us - pattern_count * image_period_3d_us
    middle_3d_us = start_3d_us + (pattern_count - 1) / 2 * image_period_3d_us + exposure_3d_us / 2
    color_image_us = exposure_2d_us / 2
    if start_3d_us < exposure_2d_us:
        raise RuntimeError(
            f"The estimated 3D duration ({pattern_count * image_period_3d_us / 1000:.1f} ms) does not fit after the "
            f"color image within the acquisition time in the ZDF ({acquisition_us / 1000:.1f} ms)"
        )
    return CaptureTimeline(acquisition_us / 1000, color_image_us / 1000, start_3d_us / 1000, middle_3d_us / 1000)


def load_transform(path: str | Path) -> np.ndarray:
    """Camera-to-conveyor 4x4 transform exported from Zivid Studio (.yml)."""
    return np.array(zivid.Matrix4x4(str(path)))


def conveyor_direction_in_camera_frame(camera_to_conveyor: np.ndarray) -> np.ndarray:
    belt_normal = camera_to_conveyor[2, :3]
    image_down = np.array([0.0, 1.0, 0.0])
    direction = image_down - np.dot(image_down, belt_normal) * belt_normal
    return direction / np.linalg.norm(direction)


def project(points: np.ndarray, intrinsics) -> tuple:
    matrix = intrinsics.camera_matrix
    distortion = intrinsics.distortion
    x = points[:, 0] / points[:, 2]
    y = points[:, 1] / points[:, 2]
    r2 = x * x + y * y
    radial = 1 + distortion.k1 * r2 + distortion.k2 * r2**2 + distortion.k3 * r2**3
    x_distorted = x * radial + 2 * distortion.p1 * x * y + distortion.p2 * (r2 + 2 * x * x)
    y_distorted = y * radial + distortion.p1 * (r2 + 2 * y * y) + 2 * distortion.p2 * x * y
    return matrix.fx * x_distorted + matrix.cx, matrix.fy * y_distorted + matrix.cy


def sample_bilinear(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u0 = np.floor(u).astype(int)
    v0 = np.floor(v).astype(int)
    u1 = np.minimum(u0 + 1, image.shape[1] - 1)
    v1 = np.minimum(v0 + 1, image.shape[0] - 1)
    wu = (u - u0)[:, None]
    wv = (v - v0)[:, None]
    top = image[v0, u0] * (1 - wu) + image[v0, u1] * wu
    bottom = image[v1, u0] * (1 - wu) + image[v1, u1] * wu
    return np.rint(top * (1 - wv) + bottom * wv).astype(np.uint8)


def resample_colors(xyz, image, shift_mm, direction, intrinsics, chunk_size=4096):
    """Recolor an organized cloud: per pixel, sample `image` where the point was when the color was taken.

    Returns (colors, inside): colors has the image's shape; pixels that are NaN or shift outside the image keep
    their original color, and `inside` marks the pixels that were resampled. Projection and sampling use
    bounded chunks with unchanged precision/rounding; only gathered pixels participate in float arithmetic.
    """
    colors = image.copy()
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    points = xyz.reshape(-1, 3)
    valid_indices = np.flatnonzero(~np.isnan(points[:, 2]))
    height, width = image.shape[:2]
    inside = np.zeros((height, width), bool)
    flat_colors = colors.reshape(-1, image.shape[2])
    flat_inside = inside.ravel()
    for start in range(0, len(valid_indices), chunk_size):
        indices = valid_indices[start:start + chunk_size]
        u, v = project(points[indices] - shift_mm * direction, intrinsics)
        keep = (u >= -0.5) & (u <= width - 0.5) & (v >= -0.5) & (v <= height - 0.5)
        selected = indices[keep]
        flat_colors[selected] = sample_bilinear(
            image, np.clip(u[keep], 0, width - 1), np.clip(v[keep], 0, height - 1))
        flat_inside[selected] = True
    return colors, inside


def corrected_cloud_bgr(frame, speed_mm_s: float, camera_to_conveyor: np.ndarray, bgr: np.ndarray, xyz=None):
    """Color-correct the cloud-aligned BGR image of `frame` for a belt moving at `speed_mm_s`.

    Returns (bgr, info) where info is a JSON-friendly summary. At speed 0 the image is returned unchanged.
    """
    if not speed_mm_s:
        return bgr, {"applied": False, "speed_mm_s": 0.0, "reason": "speed is 0"}
    timeline = capture_timeline(frame)
    shift_mm = speed_mm_s * timeline.delay_ms / 1000
    direction = conveyor_direction_in_camera_frame(camera_to_conveyor)
    if xyz is None:
        xyz = frame.point_cloud().copy_data("xyz")
    colors, inside = resample_colors(xyz, bgr, shift_mm, direction, estimate_intrinsics(frame))
    valid = int(np.count_nonzero(~np.isnan(xyz[:, :, 2])))
    return colors, {
        "applied": True,
        "speed_mm_s": float(speed_mm_s),
        "delay_ms": round(timeline.delay_ms, 2),
        "shift_mm": round(shift_mm, 2),
        "points_outside": valid - int(inside.sum()),
    }
