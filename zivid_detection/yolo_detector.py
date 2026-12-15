"""Trained YOLOv8-OBB parcel/label/barcode detector (``model_training``) for comparison with the Zivid pipeline.

The model finds rotated boxes of the classes ``barcode``, ``label`` and ``parcel`` in the full-resolution
2D image. It does not decode barcodes or read label text. Ultralytics/torch are optional dependencies
(``requirements-yolo.txt``) and are imported only when a YOLO option is used. Only local weights are
loaded; nothing is downloaded.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "model_training" / "models" / "batch16-best.pt"
CLASSES = ("barcode", "label", "parcel")
INSTALL_HINT = ("YOLO options need the optional packages: pip install -r requirements-yolo.txt, then "
                "pip install --no-deps ultralytics==8.4.115 (see README.md).")


@dataclass(frozen=True)
class YoloConfig:
    """Inference settings; the defaults match ``model_training/configs/batch16.yaml``."""

    weights: Path = DEFAULT_WEIGHTS
    confidence: float = 0.30
    iou: float = 0.5
    imgsz: int = 1280
    device: str | None = None  # None = CUDA if available, else CPU
    guided_confidence: float = 0.2  # lower barcode threshold for --barcode-detector yolo-guided


@dataclass
class YoloDetection:
    cls: str
    corners_px: np.ndarray  # (4, 2) float32, 2D image pixels
    confidence: float

    @property
    def center_px(self):
        return self.corners_px.mean(axis=0)


def detections_from_result(result):
    """``YoloDetection`` list from one Ultralytics OBB result (``result.obb`` and ``result.names``)."""
    obb = result.obb
    if obb is None or len(obb) == 0:
        return []
    corners = np.asarray(obb.xyxyxyxy.cpu().numpy() if hasattr(obb.xyxyxyxy, "cpu") else obb.xyxyxyxy, np.float32)
    classes = np.asarray(obb.cls.cpu().numpy() if hasattr(obb.cls, "cpu") else obb.cls).astype(int)
    confidences = np.asarray(obb.conf.cpu().numpy() if hasattr(obb.conf, "cpu") else obb.conf, np.float64)
    return [YoloDetection(result.names[int(cls)], quad.reshape(4, 2), float(conf))
            for quad, cls, conf in zip(corners, classes, confidences)]


def select(detections, cls, min_confidence=0.0):
    """Detections of one class at or above ``min_confidence``, most confident first."""
    return sorted((d for d in detections if d.cls == cls and d.confidence >= min_confidence),
                  key=lambda d: -d.confidence)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class YoloDetector:
    """Loads the weights on first use (one model per process, so each worker loads its own)."""

    def __init__(self, config: YoloConfig | None = None):
        self.config = config or YoloConfig()
        self._model = None
        self.last_inference_s = None

    def _load(self):
        if self._model is not None:
            return self._model
        weights = Path(self.config.weights)
        if not weights.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {weights}")
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise ImportError(INSTALL_HINT) from error
        model = YOLO(str(weights))
        if model.task != "obb":
            raise ValueError(f"{weights.name} is a '{model.task}' model; an OBB model is required.")
        names = set(model.names.values())
        if not set(CLASSES) <= names:
            raise ValueError(f"{weights.name} has classes {sorted(names)}; expected {list(CLASSES)}.")
        self._model = model
        return model

    def detect(self, bgr, min_confidence=None):
        """All detections in a full-resolution BGR image, down to ``min_confidence`` (default: config)."""
        model = self._load()
        cfg = self.config
        started = perf_counter()
        result = model.predict(bgr, conf=cfg.confidence if min_confidence is None else min_confidence, iou=cfg.iou,
                               imgsz=cfg.imgsz, device=cfg.device, verbose=False)[0]
        self.last_inference_s = perf_counter() - started
        return detections_from_result(result)

    def provenance(self):
        cfg = self.config
        return {"weights": Path(cfg.weights).name, "weights_sha256": file_sha256(cfg.weights),
                "confidence": cfg.confidence, "iou": cfg.iou, "imgsz": cfg.imgsz,
                "guided_confidence": cfg.guided_confidence}


@dataclass(frozen=True)
class DetectorOptions:
    """Which method each stage uses; picklable so saved-frame workers can build their own detectors."""

    parcel: str = "3d"  # "3d" (height map) or "yolo" (YOLO parcel boxes, measured in 3D)
    label: str = "heuristic"  # "heuristic" or "yolo"
    barcode: str = "api"  # "api", "yolo", "yolo-guided" or "hybrid"
    yolo: YoloConfig = YoloConfig()

    @property
    def uses_yolo(self):
        return self.parcel == "yolo" or self.label == "yolo" or self.barcode != "api"

    def describe(self):
        return f"parcels: {self.parcel}, labels: {self.label}, barcodes: {self.barcode}"


def add_detector_arguments(parser, parcels=True):
    """Add the --parcel/--label/--barcode-detector and --yolo-* options to an argparse parser."""
    group = parser.add_argument_group("detector selection (YOLO options need requirements-yolo.txt)")
    if parcels:
        group.add_argument("--parcel-detector", choices=("3d", "yolo"), default="3d",
                           help="Parcels from the 3D height map (default) or from YOLO parcel boxes, still measured in 3D")
    group.add_argument("--label-detector", choices=("heuristic", "yolo"), default="heuristic",
                       help="Labels from label edges/paper growth/text blocks (default) or YOLO label boxes")
    group.add_argument("--barcode-detector", choices=("api", "yolo", "yolo-guided", "hybrid"), default="api",
                       help="Zivid barcode API (default), YOLO boxes only (not decoded), or the API decoding only "
                       "inside YOLO barcode boxes; hybrid retains full-frame SDK decodes plus YOLO-only boxes")
    defaults = YoloConfig()
    group.add_argument("--yolo-weights", type=Path, default=defaults.weights,
                       help="YOLO OBB weights (default: ../model_training/models/batch16-best.pt)")
    group.add_argument("--yolo-confidence", type=float, default=defaults.confidence,
                       help=f"YOLO confidence threshold (default: {defaults.confidence})")
    group.add_argument("--yolo-guided-confidence", type=float, default=defaults.guided_confidence,
                       help=f"Barcode confidence threshold for yolo-guided (default: {defaults.guided_confidence})")
    group.add_argument("--yolo-iou", type=float, default=defaults.iou,
                       help=f"YOLO NMS IoU threshold (default: {defaults.iou})")
    group.add_argument("--yolo-imgsz", type=int, default=defaults.imgsz,
                       help=f"YOLO inference image size (default: {defaults.imgsz})")
    group.add_argument("--yolo-device", help="YOLO device, e.g. cpu or 0 (default: CUDA if available)")


def detector_options(parser, args):
    """``DetectorOptions`` from parsed ``add_detector_arguments`` options; errors exit through ``parser``."""
    options = DetectorOptions(getattr(args, "parcel_detector", "3d"), args.label_detector, args.barcode_detector,
                              YoloConfig(args.yolo_weights, args.yolo_confidence, args.yolo_iou, args.yolo_imgsz,
                                         args.yolo_device, args.yolo_guided_confidence))
    if not options.uses_yolo:
        return options
    for name in ("yolo_confidence", "yolo_guided_confidence", "yolo_iou"):
        if not 0.0 < getattr(args, name) <= 1.0:
            parser.error(f"--{name.replace('_', '-')} must be in (0, 1]")
    if args.yolo_imgsz < 32:
        parser.error("--yolo-imgsz must be at least 32")
    if not Path(args.yolo_weights).is_file():
        parser.error(f"YOLO weights not found: {args.yolo_weights}")
    import importlib.util

    if importlib.util.find_spec("ultralytics") is None:
        parser.error(INSTALL_HINT)
    return options


def detector_arguments(options: DetectorOptions):
    """Command-line arguments that reproduce ``options`` (used to forward them to parcel_pipeline.py); empty for
    the defaults."""
    defaults = DetectorOptions()
    args = []
    for flag, value, default in (("--parcel-detector", options.parcel, defaults.parcel),
                                 ("--label-detector", options.label, defaults.label),
                                 ("--barcode-detector", options.barcode, defaults.barcode)):
        if value != default:
            args += [flag, value]
    if options.uses_yolo:
        yolo = options.yolo
        args += ["--yolo-weights", str(yolo.weights), "--yolo-confidence", str(yolo.confidence),
                 "--yolo-guided-confidence", str(yolo.guided_confidence), "--yolo-iou", str(yolo.iou),
                 "--yolo-imgsz", str(yolo.imgsz)]
        if yolo.device is not None:
            args += ["--yolo-device", str(yolo.device)]
    return args
