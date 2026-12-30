"""Tracks and identifies people across one or more cameras."""

import logging
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from core.appearance import clothing_colours, clothing_histogram
from core.camera import CameraReader
from core.enroller import Enroller
from core.identity_cache import IdentityCache
from core.identity_manager import IdentityManager
from core.matcher import Matcher
from monitoring import metrics
from monitoring.alerts import AlertManager
from storage.db import Database
from utils.config import (EMBED_INTERVAL_KNOWN_S, EMBED_INTERVAL_UNKNOWN_S, GAIT_FRAMES,
                          GAIT_MIN_FRAMES, TRACK_TTL_S, VOTE_WINDOW)

log = logging.getLogger(__name__)

UNKNOWN = "Unknown"
PANEL_W, PANEL_H = 640, 480


@dataclass
class Track:
    last_seen: float = 0.0
    last_check: float = 0.0
    outlines: deque = field(default_factory=lambda: deque(maxlen=GAIT_FRAMES))
    votes: deque = field(default_factory=lambda: deque(maxlen=VOTE_WINDOW))
    name: str = UNKNOWN
    known: bool = False
    score: float = 0.0
    source: str = "none"
    colours: tuple = (None, None)

    def settle(self):
        """Take the majority of recent results, so one bad frame changes nothing."""
        name, count = Counter(self.votes).most_common(1)[0]
        self.name, self.known = name if count >= 2 else (UNKNOWN, False)

    def relabel(self, old, new, known):
        self.votes = deque(((new, known) if v[0] == old else v for v in self.votes),
                           maxlen=VOTE_WINDOW)
        if self.name == old:
            self.name, self.known = new, known


@dataclass
class Models:
    detectors: dict         # cam_id -> detector; each camera needs its own
    face: object
    body: object
    gait: object


def load_models(cam_ids) -> Models:
    # Imported here so the tracking logic can be tested without the AI libraries.
    from models.detector import PersonDetector
    from models.face_model import FaceRecognizer
    from models.gait_model import GaitModel
    from models.reid_model import ReIDModel
    with metrics.model_load("detector"):
        detectors = {cam: PersonDetector() for cam in cam_ids}
    with metrics.model_load("face"):
        face = FaceRecognizer()
    with metrics.model_load("body"):
        body = ReIDModel()
    return Models(detectors, face, body, GaitModel())


class MultiCameraTracker:
    def __init__(self, cam_sources: dict, cam_locations: dict | None = None,
                 db: Database | None = None, models: Models | None = None):
        self.locations = {c: (cam_locations or {}).get(c, f"Cam{c}") for c in cam_sources}
        metrics.init(cam_sources)
        self.db = db or Database()
        self.models = models or load_models(cam_sources)
        self.matcher = Matcher(self.db)
        self.cache = IdentityCache()
        self.enroller = Enroller(self.db)
        self.people = IdentityManager(self.db)
        self.alerts = AlertManager(self.db)

        self.cameras = {c: CameraReader(c, src, self.locations[c])
                        for c, src in cam_sources.items()}
        self.tracks: dict = {}          # (cam_id, track_id) -> Track
        self._seq = dict.fromkeys(cam_sources, 0)
        self._frames = dict.fromkeys(cam_sources, 0)
        self._panels: dict = {}
        self._started = self._last_tick = time.time()
        self._last_prune = 0.0
        self._running = False

    # ── Per frame ────────────────────────────────────────────────────────────

    def process_frame(self, frame, cam_id) -> list[dict]:
        cam = str(cam_id)
        with metrics.STAGE.labels("detect").time():
            detections = self.models.detectors[cam_id].detect(frame)
        metrics.DETECTIONS.labels(cam).inc(len(detections))

        results = []
        for det in detections:
            tid = det["track_id"]
            if tid is None:             # not confirmed as a stable track yet
                results.append({"bbox": det["bbox"], "name": UNKNOWN, "known": False,
                                "score": 0.0, "source": "none", "track_id": None})
                continue
            key, now = (cam_id, tid), time.time()
            track = self.tracks.setdefault(key, Track())
            track.last_seen = now
            outline = self.models.gait.silhouette(det["mask"])
            if outline is not None:
                track.outlines.append(outline)

            interval = EMBED_INTERVAL_KNOWN_S if track.known else EMBED_INTERVAL_UNKNOWN_S
            if now - track.last_check >= interval:
                track.last_check = now
                x1, y1, x2, y2 = det["bbox"]
                self._identify(key, track, frame[y1:y2, x1:x2], det["mask"])

            if track.name != UNKNOWN:
                self.people.update(track.name, track.known, cam_id, self.locations[cam_id],
                                   track.score, track.source, *track.colours)
            results.append({"bbox": det["bbox"], "name": track.name, "known": track.known,
                            "score": track.score, "source": track.source, "track_id": tid})
        metrics.FRAMES.labels(cam).inc()
        self._frames[cam_id] += 1
        return results

    def _identify(self, key, track: Track, crop, mask):
        with metrics.STAGE.labels("face").time():
            face = self.models.face.get_embedding(crop)
        with metrics.STAGE.labels("body").time():
            body = self.models.body.get_embedding(crop)
        gait = None
        if len(track.outlines) >= GAIT_MIN_FRAMES:
            gait = self.models.gait.get_embedding(list(track.outlines))
        cloth = clothing_histogram(crop, mask)
        track.colours = clothing_colours(crop, mask)

        with metrics.STAGE.labels("match").time():
            name, score = self.matcher.identify(face, body, gait)
            if name != UNKNOWN:
                self.cache.deposit(name, face, body, gait, cloth)
                vote, source = (name, True), "face"
            else:
                name, score = self.cache.query(face, body, gait, cloth)
                if name is not None:
                    vote, source = (name, True), "recent"
                elif track.known and face is None:
                    # Same continuous track, now facing away: still the same person.
                    vote, score, source = (track.name, True), track.score, "track"
                elif track.known:
                    # A face that does not match. Enough of these overrule the name.
                    vote, score, source = (UNKNOWN, False), 0.0, "none"
                else:
                    label = self.enroller.observe(key, face, body)
                    vote, score, source = (label or UNKNOWN, False), 0.0, "unknown"
        track.votes.append(vote)
        track.settle()
        if track.name == vote[0]:
            track.score, track.source = score, source

    # ── Once a second ────────────────────────────────────────────────────────

    def tick(self):
        now = time.time()
        elapsed, self._last_tick = now - self._last_tick, now

        for cam_id, reader in self.cameras.items():
            cam, online = str(cam_id), reader.online
            metrics.CAMERA_UP.labels(cam).set(online)
            metrics.FPS.labels(cam).set(self._frames[cam_id] / elapsed if elapsed else 0)
            self._frames[cam_id] = 0
            if online or now - self._started > 10:      # allow time to connect
                self.alerts.set(f"camera_offline:{cam_id}", not online,
                                f"Camera {cam_id} ({reader.location}) is offline"
                                if not online else
                                f"Camera {cam_id} ({reader.location}) is back online")
        self.alerts.set("body_model_missing", not self.models.body.available,
                        "Body matching is off: OSNet weights are missing"
                        if not self.models.body.available else "Body matching is on",
                        severity="warning")
        metrics.BODY_MODEL.set(self.models.body.available)

        self._run_commands()
        self._sync_gallery()

        stale = [k for k, t in self.tracks.items() if now - t.last_seen > TRACK_TTL_S]
        for key in stale:
            del self.tracks[key]
        self.enroller.drop_tracks(stale)
        self.enroller.expire()
        self.people.expire()
        if now - self._last_prune > 3600:
            self._last_prune = now
            self.db.prune()

        active = self.people.active()
        known = sum(p["known"] for p in active)
        metrics.ACTIVE.labels("known").set(known)
        metrics.ACTIVE.labels("unknown").set(len(active) - known)
        metrics.ENROLLED.set(len(self.matcher.gallery))
        self.db.set_live_state({
            "active_people": active,
            "unknown_people": self.enroller.summary(),
            "body_matching": self.models.body.available,
            "cameras": [{"cam_id": c, "location": r.location, "online": r.online}
                        for c, r in self.cameras.items()],
        })

    def _sync_gallery(self):
        """Pick up people added, renamed or deleted by another process."""
        before = set(self.matcher.gallery)
        if not self.matcher.refresh():
            return
        for name in before - set(self.matcher.gallery):
            self.people.forget(name)
            self.db.forget_history(name)    # anything saved since the change was made
            for track in self.tracks.values():
                track.relabel(name, UNKNOWN, False)
        self.cache.clear()

    def _run_commands(self):
        for cmd in self.db.pending_commands():
            args = cmd["args"]
            try:
                if cmd["action"] == "name":
                    label, name = args["label"], " ".join(args["name"].split())
                    self.enroller.name(label, name)
                    self.people.forget(label)
                    for track in self.tracks.values():
                        track.relabel(label, name, True)
                    result = f"OK: {label} is now enrolled as {name}"
                elif cmd["action"] == "clear_cache":
                    self.cache.clear()
                    result = "OK: recent appearances cleared"
                elif cmd["action"] == "reset_unknown":
                    self.enroller.reset()
                    result = "OK: unknown people cleared"
                else:
                    result = f"Error: unknown action {cmd['action']}"
            except (KeyError, ValueError) as e:
                result = f"Error: {e}"
            log.info("Command %s: %s", cmd["action"], result)
            self.db.finish_command(cmd["id"], result)

    # ── Main loop ────────────────────────────────────────────────────────────

    def run(self, display: bool = True, duration: float | None = None):
        """Runs until ESC, Ctrl+C, stop(), or for `duration` seconds."""
        for reader in self.cameras.values():
            reader.start()
        self._started = time.time()
        self._running = True
        try:
            while self._running and (duration is None
                                     or time.time() - self._started < duration):
                worked = self._step(display)
                if time.time() - self._last_tick >= 1.0:
                    try:
                        self.tick()
                    except Exception:       # e.g. database briefly locked
                        log.exception("Status update failed")
                if display:
                    self._show()
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
                if not worked:
                    time.sleep(0.005)
        except KeyboardInterrupt:
            pass
        finally:
            for reader in self.cameras.values():
                reader.stop()
            if display:
                cv2.destroyAllWindows()
            log.info("Tracker stopped")

    def stop(self):
        self._running = False

    def _step(self, display) -> bool:
        worked = False
        for cam_id, reader in self.cameras.items():
            new = reader.get_new(self._seq[cam_id])
            if new is None:
                if display and not reader.online:
                    self._panels[cam_id] = self._no_signal(cam_id)
                continue
            worked = True
            self._seq[cam_id], frame = new
            try:
                results = self.process_frame(frame, cam_id)
            except Exception:
                metrics.FRAME_ERRORS.labels(str(cam_id)).inc()
                log.exception("Could not process a frame from camera %s", cam_id)
                continue
            if display:
                self._panels[cam_id] = cv2.resize(
                    self._draw(frame.copy(), results, cam_id), (PANEL_W, PANEL_H))
        return worked

    # ── Display ──────────────────────────────────────────────────────────────

    def _draw(self, frame, results, cam_id):
        cv2.putText(frame, self.locations[cam_id], (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)
        for r in results:
            x1, y1, x2, y2 = r["bbox"]
            colour = ((0, 255, 0) if r["known"] else
                      (0, 0, 255) if r["name"] == UNKNOWN else (0, 200, 255))
            label = f"{r['name']} {r['score']:.2f} [{r['source']}]" if r["known"] else r["name"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(frame, label, (x1, max(y1 - 10, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
        return frame

    def _no_signal(self, cam_id):
        panel = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
        cv2.putText(panel, f"{self.locations[cam_id]}: no signal", (40, PANEL_H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 80, 200), 2)
        return panel

    def _show(self):
        if self._panels:
            cv2.imshow("Multi-Camera Biometric Tracker (ESC to quit)",
                       np.hstack([self._panels[c] for c in sorted(self._panels)]))
