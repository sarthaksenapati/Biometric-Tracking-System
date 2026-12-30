"""HTTP API: health, alerts, people, sightings and search by image.

    uvicorn backend.app:app --port 8000

These endpoints return people's identities and locations. If API_KEY is set, every
request needs it in the X-API-Key header. If it is not set, only requests from this
computer are answered.
"""

import hmac
import os
import threading
import time
from functools import lru_cache

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator

from core.search import MAX_IMAGE_BYTES, search_by_image
from storage.db import Database

TRACKER_STALE_S = 10

app = FastAPI(title="Biometric Tracking System")
# Request counts and timings only; the biometric metrics come from the tracker.
Instrumentator().instrument(app).expose(app, include_in_schema=False)


@lru_cache(maxsize=1)
def get_db() -> Database:
    return Database()


_face_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load_face_model():
    from models.face_model import FaceRecognizer
    return FaceRecognizer()


def get_face_model():
    with _face_lock:        # the first request loads it, others wait
        return _load_face_model()


def require_access(request: Request, x_api_key: str | None = Header(default=None)):
    key = os.environ.get("API_KEY")
    if key:
        if not hmac.compare_digest((x_api_key or "").encode(), key.encode()):
            raise HTTPException(401, "Invalid or missing API key")
    elif not request.client or request.client.host not in ("127.0.0.1", "::1"):
        raise HTTPException(403, "Set API_KEY to allow access from other computers")


private = [Depends(require_access)]


@app.get("/")
def home():
    return {"message": "Biometric Tracking System", "docs": "/docs"}


@app.get("/health/live")
def health_live():
    """The API process is up."""
    return {"status": "ok"}


@app.get("/health/ready")
def health_ready(db: Database = Depends(get_db)):
    """The database can be read and the tracker is reporting. 503 otherwise."""
    checks = {}
    try:
        state = db.live_state()
        checks["database"] = "ok"
        age = time.time() - state["written_at"] if state else None
        checks["tracker"] = ("never started" if age is None else
                             "ok" if age < TRACKER_STALE_S else "not reporting")
    except Exception as e:
        checks["database"] = f"error: {type(e).__name__}"
    ok = all(v == "ok" for v in checks.values())
    return JSONResponse({"status": "ok" if ok else "unavailable", "checks": checks},
                        status_code=200 if ok else 503)


@app.get("/live", dependencies=private)
def live(db: Database = Depends(get_db)):
    """Cameras and active people, as last reported by the tracker."""
    state = db.live_state()
    if state is None:
        raise HTTPException(503, "The tracker has not run yet")
    return {**state, "stale": time.time() - state["written_at"] > TRACKER_STALE_S}


@app.get("/alerts", dependencies=private)
def alerts(open_only: bool = True, db: Database = Depends(get_db)):
    return db.alerts(open_only=open_only)


@app.get("/people", dependencies=private)
def people(db: Database = Depends(get_db)):
    return db.list_persons()


@app.get("/sightings", dependencies=private)
def sightings(person: str | None = None, location: str | None = None,
              upper: str | None = None, lower: str | None = None,
              hours: float = Query(default=24, gt=0, le=24 * 7),
              limit: int = Query(default=100, ge=1, le=1000),
              db: Database = Depends(get_db)):
    """Newest first. upper and lower are clothing colours, such as 'red'."""
    return db.sightings(person, location, upper, lower,
                        since=time.time() - hours * 3600, limit=limit)


@app.post("/search/image", dependencies=private)
async def search_image(request: Request, db: Database = Depends(get_db)):
    """Send the image file as the request body. It is not stored."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Image is larger than 10 MB")
    result = await run_in_threadpool(
        lambda: search_by_image(bytes(data), get_face_model(), db))
    if result["status"] == "bad_image":
        raise HTTPException(400, "Not a readable image")
    return result
