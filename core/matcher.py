"""Matches live embeddings against enrolled people."""

import logging

from core.fusion_engine import FusionEngine
from storage.db import Database
from utils.config import LOOKALIKE_FACE, MATCH_MARGIN, MATCH_THRESHOLD
from utils.similarity import cosine_similarity

log = logging.getLogger(__name__)


class Matcher:
    def __init__(self, db: Database):
        self.db = db
        self.fusion = FusionEngine()
        self.gallery: dict = {}
        self._version = None
        self.refresh()

    def refresh(self) -> bool:
        """Reload if anyone was added, renamed or removed, by any process."""
        version = self.db.gallery_version()
        if version == self._version:
            return False
        self.gallery = self.db.load_gallery()
        self._version = version
        log.info("Loaded %d enrolled people", len(self.gallery))
        return True

    @property
    def threshold(self) -> float:
        """More enrolled people means more chances of a false match, so be stricter."""
        return MATCH_THRESHOLD + 0.02 * max(0, len(self.gallery) - 3)

    def resembles_enrolled(self, face_emb) -> bool:
        """Too weak to name, but close enough to be a poor view of someone enrolled."""
        return any((cosine_similarity(face_emb, refs.get("face")) or 0.0) >= LOOKALIKE_FACE
                   for refs in self.gallery.values())

    def identify(self, face_emb=None, body_emb=None, gait_emb=None) -> tuple[str, float]:
        if face_emb is None or not self.gallery:
            return "Unknown", 0.0
        scores = []
        for name, refs in self.gallery.items():
            score, trusted = self.fusion.compute_final_score(
                face=cosine_similarity(face_emb, refs.get("face")),
                body=cosine_similarity(body_emb, refs.get("body")),
                gait=cosine_similarity(gait_emb, refs.get("gait")),
            )
            if trusted:
                scores.append((score, name))
        if not scores:
            return "Unknown", 0.0
        scores.sort(reverse=True)
        best, name = scores[0]
        runner_up = scores[1][0] if len(scores) > 1 else 0.0
        if best < self.threshold or best - runner_up < MATCH_MARGIN:
            return "Unknown", best
        return name, best
