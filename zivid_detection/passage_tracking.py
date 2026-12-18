"""Short-term passage continuity at one calibrated recirculating station."""

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
import math

import numpy as np


@dataclass(frozen=True)
class TemporalConfig:
    min_lap_s: float
    max_gap_s: float
    position_tolerance_mm: float
    velocity_plane_mm_s: tuple[float, float]

    # Offline image estimates are a separate coordinate system from calibrated plane centres.
    frame_interval_s: float | None = None
    image_mm_per_px: float | None = None

    def __post_init__(self):
        if self.frame_interval_s is None and self.image_mm_per_px is None:
            fields = ("min_lap_s", "max_gap_s", "position_tolerance_mm")
        else:
            if self.min_lap_s != 0 or self.frame_interval_s is None or self.image_mm_per_px is None:
                raise ValueError("Image tracking requires frame_interval_s, image_mm_per_px and min_lap_s=0")
            fields = ("frame_interval_s", "image_mm_per_px", "max_gap_s", "position_tolerance_mm")
        for name in fields:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.min_lap_s and self.max_gap_s >= self.min_lap_s:
            raise ValueError("max_gap_s must be smaller than min_lap_s")
        if len(self.velocity_plane_mm_s) != 2 or not all(math.isfinite(v) for v in self.velocity_plane_mm_s):
            raise ValueError("velocity_plane_mm_s must contain two finite measured components")
        if math.hypot(*self.velocity_plane_mm_s) == 0:
            raise ValueError("Temporal circulation requires a nonzero measured velocity")

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v is not None}


class PassageTracker:
    def __init__(self, config):
        self.config = config
        self.tracks = {}
        self.next_id = 1
        self.last_timestamp = None
        self.recording = None

    def assign(self, observations, file=None, timestamp=None):
        if self.config.frame_interval_s is not None:
            return self._assign_image_frame(file, observations)
        if not observations and timestamp is None:
            return []
        stamps = []
        centers = []
        for observation in observations:
            stamp = observation.get("timestamp")
            if not stamp:
                raise ValueError("Temporal matching requires a capture timestamp on every parcel")
            stamps.append(datetime.fromisoformat(stamp))
            center = observation.get("center_plane_mm")
            if center is None or len(center) != 2 or not np.isfinite(center).all():
                raise ValueError("Temporal matching requires a finite center_plane_mm on every parcel")
            centers.append(np.asarray(center, dtype=float))
        if not stamps:
            stamps.append(datetime.fromisoformat(timestamp))
        if any(stamp != stamps[0] for stamp in stamps):
            raise ValueError("Parcels in one frame must share its capture timestamp")
        now = stamps[0]
        if self.last_timestamp is not None:
            if (now.utcoffset() is None) != (self.last_timestamp.utcoffset() is None):
                raise ValueError("Temporal frames must have timezone-consistent timestamps")
            if now <= self.last_timestamp:
                raise ValueError("Temporal frames must have strictly increasing timestamps")
        self.last_timestamp = now
        return self._associate(centers, now)

    def finish(self):
        """Close remaining tracks at end-of-input without creating observations."""
        self.tracks.clear()

    def _assign_image_frame(self, file, observations):
        series, _, suffix = Path(str(file)).stem.rpartition("_")
        if not series or not suffix.isdigit():
            raise ValueError(f"Expected a capture name ending in _<frame number>: {file}")
        now = timedelta(seconds=int(suffix) * self.config.frame_interval_s)
        if series == self.recording and now <= self.last_timestamp:
            raise ValueError("Frame numbers must increase within a recording")
        centers = []
        for observation in observations:
            box = observation.get("image_bbox_px")
            if box is None or len(box) != 4 or not np.isfinite(box).all() or min(box[2:]) <= 0:
                raise ValueError("Image tracking requires a valid image_bbox_px on every parcel")
            x, y, w, h = box
            centers.append(np.array([x + w / 2, y + h / 2]) * self.config.image_mm_per_px)
        if series != self.recording:
            self.tracks.clear()
            self.recording = series
        self.last_timestamp = now
        return self._associate(centers, now)

    def _associate(self, centers, now):
        from scipy.optimize import linear_sum_assignment

        self.tracks = {key: track for key, track in self.tracks.items()
                       if (now - track["last"]).total_seconds() <= self.config.max_gap_s}
        keys = list(self.tracks)
        distances = np.full((len(centers), len(keys)), np.inf)
        for j, key in enumerate(keys):
            track = self.tracks[key]
            dt = (now - track["last"]).total_seconds()
            predicted = track["center"] + np.asarray(self.config.velocity_plane_mm_s) * dt
            distances[:, j] = [np.linalg.norm(center - predicted) for center in centers]
        eligible = distances <= self.config.position_tolerance_mm
        matched = {}
        if distances.size:
            # Competing near-equal motion associations are uncertainty, not proof of continuity.
            margin = self.config.position_tolerance_mm * 0.1
            for i, j in zip(*linear_sum_assignment(np.where(eligible, distances, 1e12))):
                if not eligible[i, j]:
                    continue
                row = np.delete(distances[i], j)
                column = np.delete(distances[:, j], i)
                if (np.any(row <= distances[i, j] + margin)
                        or np.any(column <= distances[i, j] + margin)):
                    continue
                matched[i] = keys[j]
        results = []
        retired = {keys[j] for i in range(len(centers)) if i not in matched
                   for j in np.flatnonzero(eligible[i])}
        retired.difference_update(matched.values())
        for key in retired:
            self.tracks.pop(key)
        for i, center in enumerate(centers):
            if i in matched:
                key = matched[i]
                start = self.tracks[key]["start"]
                status = "continued"
            else:
                key = f"PASS-{self.next_id:06d}"
                self.next_id += 1
                start = now
                status = "uncertain_continuity" if eligible[i].any() else "new_passage"
            self.tracks[key] = {"last": now, "start": start, "center": center}
            origin = ({"started": start.isoformat()} if isinstance(start, datetime)
                      else {"start_frame": round(start.total_seconds() / self.config.frame_interval_s)})
            results.append({"id": key, "status": status, **origin})
        return results
