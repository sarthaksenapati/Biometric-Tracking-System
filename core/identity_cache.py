"""Remembers how recently confirmed people look, to recognise them on another
camera or from behind."""

import time

from utils.config import (CACHE_FUSION_WEIGHTS, CACHE_MAX_AGE_S, CACHE_MIN_BODY,
                          CACHE_THRESHOLD_FACE)
from utils.similarity import cosine_similarity


class IdentityCache:
    def __init__(self):
        self._store: dict = {}

    def deposit(self, name, face, body, gait, cloth):
        """Only call this for someone just confirmed by face. Every entry must
        trace back to a real face match."""
        if face is None:
            return
        self._store[name] = {"face": face, "body": body, "gait": gait,
                             "cloth": cloth, "ts": time.time()}

    def query(self, face, body, gait, cloth) -> tuple[str | None, float]:
        now = time.time()
        self._store = {n: e for n, e in self._store.items()
                       if now - e["ts"] <= CACHE_MAX_AGE_S}
        live = {"face": face, "body": body, "gait": gait, "cloth": cloth}
        best_name, best_score = None, 0.0
        for name, entry in self._store.items():
            sims = {k: cosine_similarity(v, entry[k]) for k, v in live.items()}
            sims = {k: s for k, s in sims.items() if s is not None}
            # Outlines and clothing look alike on most people. They may support a
            # face or body match but must never decide one.
            if "face" not in sims and sims.get("body", 0.0) < CACHE_MIN_BODY:
                continue
            total = sum(CACHE_FUSION_WEIGHTS[k] for k in sims)
            score = sum(CACHE_FUSION_WEIGHTS[k] * s for k, s in sims.items()) / total
            needed = CACHE_THRESHOLD_FACE if "face" in sims else CACHE_MIN_BODY
            if score >= needed and score > best_score:
                best_name, best_score = name, score
        return best_name, best_score

    def clear(self):
        self._store.clear()
