"""Optional evidence collection and static reports for offline pipeline inspection."""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import re
import textwrap

import cv2
import numpy as np


WORKFLOWS = ("calibration", "color", "parcels", "barcodes", "labels", "assembly", "matching")
_SAFE_NAME = re.compile(r"[^a-zA-Z0-9_-]+")
_TILES_PER_PANEL = 16


class DiagnosticTrace:
    """Collect actual pipeline intermediates for one explicitly selected inspection run."""

    def __init__(self, workflows=WORKFLOWS, folder=None):
        unknown = set(workflows) - set(WORKFLOWS)
        if unknown:
            raise ValueError(f"Unknown inspection workflow(s): {', '.join(sorted(unknown))}")
        self.workflows = frozenset(workflows)
        self.events = []
        self.failure = None
        self.folder = None if folder is None else Path(folder)
        if self.folder is not None and not self.folder.is_dir():
            raise ValueError(f"Inspection output folder must already exist: {self.folder}")

    def wants(self, workflow):
        return workflow in self.workflows

    def fail(self, error):
        self.failure = {"type": type(error).__name__, "message": str(error)}

    def record(self, workflow, stage, image=None, status="completed", explanation="", **details):
        if workflow not in self.workflows:
            return
        image_path = None
        if image is None:
            image_copy = None
        elif self.folder is None:
            image_copy = np.asarray(image).copy()
        else:
            name = f"{len(self.events) + 1:03d}_{_safe_name(workflow)}_{_safe_name(stage)}"
            image_path = f"{name}.png"
            if not cv2.imwrite(str(self.folder / image_path), _display_image(image)):
                raise RuntimeError(f"Could not write inspection image: {self.folder / image_path}")
            image_copy = _thumbnail(image)
        self.events.append({
            "workflow": workflow,
            "stage": stage,
            "status": status,
            "explanation": explanation,
            "details": _json_value(details),
            "image": image_copy,
            "image_path": image_path,
        })

    def write(self, folder, configuration=None):
        folder = Path(folder)
        if self.folder is not None and folder.resolve() != self.folder.resolve():
            raise ValueError(f"Inspection report must be written to its selected folder: {self.folder}")
        if self.folder is None and folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"Refusing to overwrite inspection output in {folder}")
        folder.mkdir(parents=True, exist_ok=True)
        manifest = {
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "workflows": sorted(self.workflows),
            "workflow_status": {workflow: ("selected" if workflow in self.workflows else "not selected")
                                for workflow in WORKFLOWS},
            "configuration": _json_value(configuration or {}),
            "events": [],
        }
        if self.failure is not None:
            manifest["failure"] = self.failure
        tiles = []
        workflow_tiles = {}
        for index, event in enumerate(self.events, 1):
            name = f"{index:03d}_{_safe_name(event['workflow'])}_{_safe_name(event['stage'])}"
            image = event["image"]
            image_path = event["image_path"]
            if image is not None and image_path is None:
                image_path = f"{name}.png"
                if not cv2.imwrite(str(folder / image_path), _display_image(image)):
                    raise RuntimeError(f"Could not write inspection image: {folder / image_path}")
            if image is not None:
                tiles.append((name, event["status"], event["explanation"], image))
                workflow_tiles.setdefault(event["workflow"], []).append(
                    (name, event["status"], event["explanation"], image))
            manifest["events"].append({
                "workflow": event["workflow"],
                "stage": event["stage"],
                "status": event["status"],
                "explanation": event["explanation"],
                "details": event["details"],
                "image": image_path,
            })
        if tiles:
            manifest["overview"] = _write_panels(folder, "overview", tiles)
        for workflow, workflow_events in workflow_tiles.items():
            prefix = f"{_safe_name(workflow)}_panel"
            manifest.setdefault("workflow_panels", {})[workflow] = _write_panels(
                folder, prefix, workflow_events)
        manifest_path = folder / "evidence.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        return manifest_path


def _safe_name(value):
    return _SAFE_NAME.sub("_", str(value)).strip("_") or "stage"


def _write_panels(folder, prefix, events):
    paths = []
    for start in range(0, len(events), _TILES_PER_PANEL):
        page = start // _TILES_PER_PANEL + 1
        suffix = "" if page == 1 else f"_{page:02d}"
        name = f"{prefix}{suffix}.jpg"
        if not cv2.imwrite(str(folder / name), _overview(events[start:start + _TILES_PER_PANEL])):
            raise RuntimeError(f"Could not write inspection panel: {folder / name}")
        paths.append(name)
    return paths


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _display_image(image):
    image = np.asarray(image)
    if image.dtype == bool:
        image = image.astype(np.uint8) * 255
    if image.ndim == 2:
        finite = np.isfinite(image)
        values = image[finite]
        low, high = (np.percentile(values, [1, 99]) if values.size else (0.0, 1.0))
        if high <= low:
            high = low + 1.0
        scaled = np.clip((np.nan_to_num(image, nan=low) - low) * (255.0 / (high - low)), 0, 255)
        result = cv2.applyColorMap(scaled.astype(np.uint8), cv2.COLORMAP_TURBO)
        result[~finite] = 0
        return result
    if image.dtype != np.uint8:
        finite = np.isfinite(image)
        normalized = np.nan_to_num(image, nan=0.0)
        if finite.any() and (normalized.max() > 255 or normalized.min() < 0):
            low, high = np.percentile(normalized[finite], [1, 99])
            normalized = (normalized - low) * (255.0 / max(high - low, 1.0))
        image = np.clip(normalized, 0, 255).astype(np.uint8)
    return image


def _thumbnail(image, max_width=420, max_height=150):
    display = _display_image(image)
    height, width = display.shape[:2]
    scale = min(max_width / max(width, 1), max_height / max(height, 1), 1.0)
    return cv2.resize(display, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA)


def _overview(events, width=900, tile_height=220):
    columns = 2
    rows = (len(events) + columns - 1) // columns
    canvas = np.full((rows * tile_height, width, 3), 255, np.uint8)
    tile_width = width // columns
    for index, (name, status, explanation, image) in enumerate(events):
        row, column = divmod(index, columns)
        x0, y0 = column * tile_width, row * tile_height
        image = _display_image(image)
        image_height, image_width = image.shape[:2]
        scale = min((tile_width - 20) / max(image_width, 1), 150 / max(image_height, 1))
        resized = cv2.resize(image, (max(1, round(image_width * scale)), max(1, round(image_height * scale))),
                             interpolation=cv2.INTER_AREA)
        x, y = x0 + 10, y0 + 34
        canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        cv2.putText(canvas, f"{name} [{status}]", (x0 + 10, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (20, 20, 20), 1, cv2.LINE_AA)
        caption = textwrap.wrap(explanation, width=45)[:3]
        for line, text in enumerate(caption):
            cv2.putText(canvas, text, (x0 + 10, y0 + 195 + line * 10), cv2.FONT_HERSHEY_SIMPLEX, 0.28,
                        (40, 40, 40), 1, cv2.LINE_AA)
    return canvas
