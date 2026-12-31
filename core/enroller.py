"""Groups sightings of unknown people so an operator can name them.

Everything here lives in memory. Nothing about an unknown person's face or body
is saved until someone gives them a name.
"""

import logging
import time

import numpy as np

from storage.db import Database
from utils.config import (ENROLL_MATCH_BODY, ENROLL_MATCH_FACE, ENROLL_MIN_FACES,
                          ENROLL_SAMPLES, ENROLL_TTL_S)
from utils.similarity import cosine_similarity

log = logging.getLogger(__name__)


def _similarity(samples, embedding):
    if embedding is None or not samples:
        return None
    return cosine_similarity(embedding, np.mean(samples, axis=0))


class Enroller:
    def __init__(self, db: Database):
        self.db = db
        self._people: dict = {}     # label -> {"face": [], "body": [], ...}
        self._tracks: dict = {}     # (cam_id, track_id) -> label
        self._pending: dict = {}    # (cam_id, track_id) -> [(face, body)] not yet a person

    def _find(self, face, body) -> str | None:
        best_label, best = None, 0.0
        for label, p in self._people.items():
            face_sim = _similarity(p["face"], face)
            if face_sim is not None:        # faces decide whenever both have one
                score = face_sim if face_sim >= ENROLL_MATCH_FACE else 0.0
            else:
                body_sim = _similarity(p["body"], body)
                score = body_sim if (body_sim or 0.0) >= ENROLL_MATCH_BODY else 0.0
            if score > best:
                best_label, best = label, score
        return best_label

    def _enough_to_be_new(self, track_key, face, body) -> bool:
        """True once a track has given several faces in a row that agree."""
        seen = self._pending.setdefault(track_key, [])
        if seen and _similarity([f for f, _ in seen], face) < ENROLL_MATCH_FACE:
            seen.clear()
        seen.append((face, body))
        return len(seen) >= ENROLL_MIN_FACES

    def observe(self, track_key, face, body, may_be_new=True) -> str | None:
        """Returns a label such as 'Person_4', or None if this is nobody seen before
        and not yet clearly a new person. The detector can take a hand for a person,
        and one bad view of a face matches nobody, so neither may start a new one."""
        if face is None and body is None:
            return None
        label = self._tracks.get(track_key)
        if label in self._people:
            sim = _similarity(self._people[label]["face"], face)
            if sim is not None and sim < 0.2:
                label = None        # the track jumped to a different person
        else:
            label = None
        if label is None:
            label = self._find(face, body)
        if label is None:
            self._tracks.pop(track_key, None)
            if face is None or not may_be_new or not self._enough_to_be_new(
                    track_key, face, body):
                return None
            *earlier, _ = self._pending[track_key]      # the current one is added below
            label = f"Person_{self.db.next_unknown_number()}"
            self._people[label] = {
                "face": [f for f, _ in earlier],
                "body": [b for _, b in earlier if b is not None], "first_seen": time.time()}
            log.info("New unknown person %s on camera %s", label, track_key[0])
        self._tracks[track_key] = label
        self._pending.pop(track_key, None)

        person = self._people[label]
        person["last_seen"] = time.time()
        for kind, emb in (("face", face), ("body", body)):
            if emb is not None and len(person[kind]) < ENROLL_SAMPLES:
                person[kind].append(emb)
        return label

    def name(self, label: str, new_name: str):
        """Enrol an unknown person permanently. Raises ValueError if it cannot."""
        person = self._people.get(label)
        if person is None:
            raise ValueError(f"'{label}' is not a current unknown person")
        if len(person["face"]) < ENROLL_MIN_FACES:
            raise ValueError(f"{label} has {len(person['face'])} clear face samples; "
                             f"{ENROLL_MIN_FACES} are needed")
        data = {k: np.stack(person[k]) for k in ("face", "body")
                if len(person[k]) >= ENROLL_MIN_FACES}
        self.db.save_embeddings(new_name, data, must_be_new=True)
        self.db.relabel_history(label, " ".join(new_name.split()))
        del self._people[label]

    def drop_tracks(self, keys):
        for key in keys:
            self._tracks.pop(key, None)
            self._pending.pop(key, None)

    def expire(self):
        cutoff = time.time() - ENROLL_TTL_S
        self._people = {k: p for k, p in self._people.items() if p["last_seen"] >= cutoff}

    def reset(self):
        self._people.clear()
        self._tracks.clear()
        self._pending.clear()

    def summary(self) -> list[dict]:
        return [{"label": k, "faces": len(p["face"]), "bodies": len(p["body"]),
                 "last_seen": p["last_seen"], "ready": len(p["face"]) >= ENROLL_MIN_FACES}
                for k, p in self._people.items()]
