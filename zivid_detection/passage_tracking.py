"""Short-term passage continuity at one calibrated recirculating station."""

from dataclasses import asdict, dataclass
from datetime import datetime
import math

import numpy as np


@dataclass(frozen=True)
class TemporalConfig:
    min_lap_s: float
    max_gap_s: float
    position_tolerance_mm: float
    velocity_plane_mm_s: tuple[float, float]

    def __post_init__(self):
        for name in ("min_lap_s", "max_gap_s", "position_tolerance_mm"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.max_gap_s >= self.min_lap_s:
            raise ValueError("max_gap_s must be smaller than min_lap_s")
        if len(self.velocity_plane_mm_s) != 2 or not all(math.isfinite(v) for v in self.velocity_plane_mm_s):
            raise ValueError("velocity_plane_mm_s must contain two finite measured components")
        if math.hypot(*self.velocity_plane_mm_s) == 0:
            raise ValueError("Temporal circulation requires a nonzero measured velocity")

    def to_dict(self):
        return asdict(self)


class PassageTracker:
    def __init__(self, config):
        self.config = config
        self.tracks = {}
        self.next_id = 1
        self.last_timestamp = None

    def assign(self, observations):
        from scipy.optimize import linear_sum_assignment

        if not observations:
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
        if any(stamp != stamps[0] for stamp in stamps):
            raise ValueError("Parcels in one frame must share its capture timestamp")
        now = stamps[0]
        if self.last_timestamp is not None:
            if (now.utcoffset() is None) != (self.last_timestamp.utcoffset() is None):
                raise ValueError("Temporal frames must have timezone-consistent timestamps")
            if now <= self.last_timestamp:
                raise ValueError("Temporal frames must have strictly increasing timestamps")
        self.last_timestamp = now
        self.tracks = {key: track for key, track in self.tracks.items()
                       if (now - track["last"]).total_seconds() <= self.config.max_gap_s}
        keys = list(self.tracks)
        distances = np.full((len(observations), len(keys)), np.inf)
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
        retired = {keys[j] for i in range(len(observations)) if i not in matched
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
            results.append({"id": key, "started": start.isoformat(), "status": status})
        return results
