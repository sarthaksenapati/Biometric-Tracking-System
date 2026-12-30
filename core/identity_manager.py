"""Who is where right now, and when they moved between cameras."""

import logging
import time

from monitoring import metrics
from storage.db import Database
from utils.config import ACTIVE_WINDOW_S, SIGHTING_DEBOUNCE_S

log = logging.getLogger(__name__)

# Someone in view of two cameras at once is not moving between them. A move counts
# only if the new camera has not seen them for this long.
OVERLAP_S = 10.0


class IdentityManager:
    def __init__(self, db: Database):
        self.db = db
        self._people: dict = {}
        self._seen: dict = {}       # (person, cam_id) -> time last in view
        self._logged: dict = {}     # (person, cam_id) -> time of last saved sighting

    def update(self, name, known, cam_id, location, confidence, source,
               upper=None, lower=None):
        now = time.time()
        prev = self._people.get(name)
        if prev and prev["cam_id"] != cam_id:
            gap = now - prev["last_seen"]
            if now - self._seen.get((name, cam_id), 0) > OVERLAP_S:
                self.db.add_handoff(name, prev["location"], location, round(gap, 1))
                metrics.HANDOFFS.inc()
                log.info("%s moved %s -> %s (%.1fs)", name, prev["location"], location, gap)
        self._seen[(name, cam_id)] = now
        self._people[name] = {
            "name": name, "known": known, "cam_id": cam_id, "location": location,
            "last_seen": now, "confidence": round(float(confidence), 3),
            "source": source, "upper": upper, "lower": lower,
        }
        if now - self._logged.get((name, cam_id), 0) >= SIGHTING_DEBOUNCE_S:
            self._logged[(name, cam_id)] = now
            self.db.add_sighting(name, known, cam_id, location, confidence, source,
                                 upper, lower)
            metrics.IDENTIFICATIONS.labels(str(cam_id), "known" if known else "unknown").inc()

    def forget(self, name):
        self._people.pop(name, None)

    def expire(self):
        cutoff = time.time() - ACTIVE_WINDOW_S
        self._people = {n: p for n, p in self._people.items() if p["last_seen"] >= cutoff}
        self._seen = {k: t for k, t in self._seen.items() if t >= cutoff}
        self._logged = {k: t for k, t in self._logged.items() if t >= cutoff}

    def active(self) -> list[dict]:
        cutoff = time.time() - ACTIVE_WINDOW_S
        return sorted((p for p in self._people.values() if p["last_seen"] >= cutoff),
                      key=lambda p: -p["last_seen"])
