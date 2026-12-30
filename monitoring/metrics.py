"""Prometheus metrics, served by the tracker process."""

import time
from contextlib import contextmanager

from prometheus_client import Counter, Gauge, Histogram

CAMERA_UP = Gauge("biometric_camera_up", "1 if the camera is delivering frames", ["cam_id"])
FPS = Gauge("biometric_fps", "Frames analysed per second", ["cam_id"])
FRAMES = Counter("biometric_frames_processed_total", "Frames analysed", ["cam_id"])
FRAME_ERRORS = Counter("biometric_frame_errors_total", "Frames that failed", ["cam_id"])
DETECTIONS = Counter("biometric_detections_total", "People detected, per frame", ["cam_id"])
IDENTIFICATIONS = Counter("biometric_sightings_total", "Sightings saved", ["cam_id", "kind"])
HANDOFFS = Counter("biometric_handoffs_total", "Moves between cameras")
ACTIVE = Gauge("biometric_active_people", "People seen in the last few minutes", ["kind"])
ENROLLED = Gauge("biometric_enrolled_people", "People enrolled")
OPEN_ALERTS = Gauge("biometric_open_alerts", "Alerts that are not resolved")
BODY_MODEL = Gauge("biometric_body_model_available", "1 if body matching is on")
STAGE = Histogram("biometric_stage_seconds", "Time spent per processing stage", ["stage"],
                  buckets=[.001, .0025, .005, .01, .025, .05, .1, .25, .5, 1, 2.5])
MODEL_LOAD = Gauge("biometric_model_load_seconds", "Time taken to load each model", ["model"])

STAGES = ("detect", "face", "body", "match")


def init(cam_ids):
    """Create every series at zero, so dashboards show 0 rather than 'No data'."""
    for cam in map(str, cam_ids):
        CAMERA_UP.labels(cam).set(0)
        FPS.labels(cam).set(0)
        for metric in (FRAMES, FRAME_ERRORS, DETECTIONS):
            metric.labels(cam)
        for kind in ("known", "unknown"):
            IDENTIFICATIONS.labels(cam, kind)
    for kind in ("known", "unknown"):
        ACTIVE.labels(kind).set(0)
    for stage in STAGES:
        STAGE.labels(stage)


@contextmanager
def model_load(name):
    start = time.perf_counter()
    yield
    MODEL_LOAD.labels(name).set(time.perf_counter() - start)
