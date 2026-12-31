"""Tunable settings. Camera addresses live in config.py in the project root."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights"

CAMERA_ID = 0

# Biometric data is kept outside the project folder on purpose: project folders
# often sit inside OneDrive or Dropbox, which would upload it and can corrupt a
# live SQLite file. Override with the BIOMETRIC_DB environment variable.
DB_FILE = Path(os.environ.get(
    "BIOMETRIC_DB", Path.home() / ".biometric-tracker" / "biometric.db"))

# ── Models ───────────────────────────────────────────────────────────────────
MODEL_PATH     = str(WEIGHTS_DIR / "yolov8n-seg.pt")
REID_WEIGHTS   = str(WEIGHTS_DIR / "osnet_x1_0_msmt17.pth")
FACE_MODEL     = "buffalo_sc"
CONF_THRESHOLD = 0.4

# Stored with every embedding. Vectors from different models cannot be compared,
# so the matcher ignores any that were made by a model not listed here.
EMBEDDING_MODELS = {
    "face": f"insightface/{FACE_MODEL}",
    "body": "osnet_x1_0/msmt17-combineall",
    "gait": "gei/yolov8n-seg-64x128",
}

# ── Matching ─────────────────────────────────────────────────────────────────
# Matching against enrolled people. A face is always required (see Matcher).
GALLERY_FUSION_WEIGHTS = {"face": 0.65, "body": 0.35, "gait": 0.01}
MATCH_THRESHOLD        = 0.45
MATCH_MARGIN           = 0.15   # required lead over the second-best person
LOOKALIKE_FACE         = 0.25   # from here up to the threshold: maybe a poor view of them

# Short-term re-identification of someone recently confirmed by face.
CACHE_FUSION_WEIGHTS  = {"face": 0.60, "body": 0.35, "gait": 0.01, "cloth": 0.04}
CACHE_THRESHOLD_FACE  = 0.55
CACHE_MIN_BODY        = 0.75    # without a face, the body match alone must reach this
CACHE_MAX_AGE_S       = 300.0

# Grouping sightings of the same not-yet-named person.
ENROLL_MATCH_FACE = 0.45
ENROLL_MATCH_BODY = 0.80
ENROLL_SAMPLES    = 12
ENROLL_MIN_FACES  = 3
ENROLL_TTL_S      = 1800.0

# ── Tracking ─────────────────────────────────────────────────────────────────
EMBED_INTERVAL_UNKNOWN_S = 0.5  # how often to re-check someone unidentified
EMBED_INTERVAL_KNOWN_S   = 2.0  # how often to re-check someone identified
GAIT_FRAMES              = 30
GAIT_MIN_FRAMES          = 10
VOTE_WINDOW              = 7
COLOUR_WINDOW            = 15    # clothing colour readings to take the majority of
TRACK_TTL_S              = 30.0
CAMERA_STALE_S           = 3.0  # no new frame for this long means offline
CAMERA_RETRY_S           = 3.0

ACTIVE_WINDOW_S     = 300.0     # how long someone stays under "active people"
SIGHTING_DEBOUNCE_S = 10.0
HISTORY_DAYS        = 7

METRICS_PORT = int(os.environ.get("METRICS_PORT", "8001"))
METRICS_HOST = os.environ.get("METRICS_HOST", "127.0.0.1")
