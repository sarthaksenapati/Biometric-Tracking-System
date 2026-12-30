"""Face detection and embeddings with InsightFace."""

import logging

import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis

from utils.config import FACE_MODEL

log = logging.getLogger(__name__)


class FaceRecognizer:
    def __init__(self):
        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in available]
        self.app = FaceAnalysis(name=FACE_MODEL, providers=providers,
                                allowed_modules=["detection", "recognition"])
        on_gpu = "CUDAExecutionProvider" in providers
        self.app.prepare(ctx_id=0 if on_gpu else -1, det_size=(320, 320))
        log.info("Face model running on %s", "GPU" if on_gpu else "CPU")

    def get_embedding(self, img) -> np.ndarray | None:
        """Embedding of the largest face, or None if there is no usable face."""
        if img is None or img.size == 0:
            return None
        h, w = img.shape[:2]
        if w < 60 or h < 80:
            return None
        if h > 1.8 * w:             # full body: search the upper half, where the
            img = img[: h // 2]     # face is larger relative to the detector input

        faces = self.app.get(img)
        if not faces:
            return None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        if face.bbox[2] - face.bbox[0] < 24:
            return None             # too few pixels to identify anyone
        emb = np.asarray(face.embedding, dtype=np.float32)
        norm = np.linalg.norm(emb)
        return emb / norm if norm > 0 else None
