"""Find an enrolled person's sightings from a photo."""

import cv2
import numpy as np

from core.matcher import Matcher
from storage.db import Database

MAX_IMAGE_BYTES = 10 * 1024 * 1024


def search_by_image(data: bytes, face_model, db: Database, limit: int = 50) -> dict:
    """The photo is used in memory only and never saved.

    status is one of: bad_image, no_face, no_match, match. If the photo has several
    faces, the largest one is used.
    """
    if not data or len(data) > MAX_IMAGE_BYTES:
        return {"status": "bad_image"}
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return {"status": "bad_image"}
    face = face_model.get_embedding(image)
    if face is None:
        return {"status": "no_face"}
    name, score = Matcher(db).identify(face_emb=face)
    if name == "Unknown":
        return {"status": "no_match", "score": round(score, 3)}
    return {"status": "match", "person": name, "score": round(score, 3),
            "sightings": db.sightings(person=name, limit=limit)}
