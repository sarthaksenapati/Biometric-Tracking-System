"""Person detection, tracking and segmentation."""

import logging
from pathlib import Path

import torch
from ultralytics import YOLO

from utils.config import CONF_THRESHOLD, MODEL_PATH

log = logging.getLogger(__name__)


class PersonDetector:
    """Use one instance per camera. YOLO keeps its tracking state inside the
    model object, so sharing one between cameras mixes up their track IDs."""

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        Path(MODEL_PATH).parent.mkdir(exist_ok=True)
        self.model = YOLO(MODEL_PATH)       # downloads itself on first use
        self.model.to(self.device)
        log.info("Person detector running on %s", self.device)

    def detect(self, frame) -> list[dict]:
        """bbox is (x1, y1, x2, y2). mask is a boolean array the size of the bbox,
        or None. track_id is None until the tracker has confirmed the person."""
        result = self.model.track(frame, persist=True, verbose=False, classes=[0],
                                  conf=CONF_THRESHOLD, retina_masks=True,
                                  device=self.device)[0]
        if result.boxes is None:
            return []
        h, w = frame.shape[:2]
        detections = []
        for i, box in enumerate(result.boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            mask = None
            if result.masks is not None:
                mask = result.masks.data[i][y1:y2, x1:x2].cpu().numpy() > 0.5
            detections.append({
                "bbox":       (x1, y1, x2, y2),
                "confidence": float(box.conf[0]),
                "class":      "person",
                "track_id":   int(box.id[0]) if box.id is not None else None,
                "mask":       mask,
            })
        return detections
