# Multi-Modal Biometric Tracking System

Identifies and follows people across several cameras using face, body and gait, with a
dashboard, an HTTP API, and Prometheus/Grafana monitoring. A B.Tech final year project.

Originally built by **Prityanshu Yadav**
([original repository](https://github.com/Prityanshu/Biometric-Tracking-System)).
Observability, storage, search and evaluation by **Sarthak Senapati**.

> **Consent.** This system records who was where, and when. Only use it on people who have
> agreed to it, and check the law where you are. Unknown people's face and body data stays in
> memory until someone names them, but the times and places they were seen (as `Person_4`, with
> clothing colours) are saved for 7 days. `python -m utils.admin_controls delete NAME` erases an
> enrolled person completely.

## How it works

```
camera threads ──> YOLOv8n-seg + ByteTrack ──> face  (InsightFace buffalo_sc)
(newest frame)     one per camera              body  (OSNet x1.0, MSMT17)
                                               gait  (averaged body outline)
                                                 │
                       ┌─────────────────────────┘
                       v
   1. matches an enrolled person's face (plus body and gait)?      -> named
   2. looks like someone confirmed by face in the last 5 minutes?  -> named
   3. same unbroken track, now facing away?                        -> keeps the name
   4. three agreeing views of a face unlike anyone enrolled?       -> Person_N
   5. otherwise                                                    -> Unknown, not logged
                       │
                       v
             SQLite ──> dashboard, API          tracker :8001/metrics ──> Prometheus ──> Grafana
```

A name always starts from a face match. Body can carry it to another camera for up to five
minutes. Gait and clothing only ever support a match, because they look alike on most people.

## Setup

Python 3.13. An NVIDIA GPU is optional but makes it much faster.

```bash
git clone https://github.com/sarthaksenapati/Biometric-Tracking-System.git
cd Biometric-Tracking-System
python -m venv venv
venv\Scripts\activate                       # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python -m scripts.download_weights
copy config.example.py config.py            # Linux/macOS: cp. Then set your cameras.
```

Installing `insightface` on Windows may need the Microsoft C++ Build Tools.

## Running

```bash
python run_tracker_multi.py                 # all cameras in config.py; ESC to quit
python -m streamlit run dashboard.py        # http://localhost:8501
uvicorn backend.app:app --port 8000         # http://localhost:8000/docs
docker compose up -d                        # Grafana: http://localhost:3000
```

Only the first is required. `run_tracker.py` uses just the webcam. To try it without a camera:
`python run_tracker_multi.py --source video1.mp4 --source video2.mp4`.

### Enrolling people

Either run the tracker and name a `Person_N` under **People** in the dashboard, or register
someone in advance, using the same name each time:

```bash
python -m backend.register                  # face (required)
python -m backend.register_body             # body, from several angles
python -m backend.register_gait             # gait, three walks
```

`python -m utils.admin_controls --help` lists, names, renames and erases people.
`python -m scripts.import_npy` imports faces from an old `embeddings_db/` folder.

### Searching

The dashboard's **Live** tab says who is in view and shows a timeline of who was where. The
**Search** tab finds an enrolled person from a photo, and filters sightings by
person, place, time and clothing colour. The API offers the same at `/search/image` and
`/sightings`.

## Monitoring

| What | Where |
|---|---|
| Cameras, speed, detections, sightings, time per stage, errors | Grafana, from the tracker's metrics |
| Is everything alive? | `GET /health/ready` (503 if the tracker or database is down) |
| Camera offline, body model missing | Alerts tab and `GET /alerts`; they resolve themselves |
| Tracker stopped | `TrackerDown` in Prometheus: http://localhost:9090/alerts |

## Settings

Thresholds and timings are in `utils/config.py`. Environment variables:

| Variable | Purpose |
|---|---|
| `API_KEY` | Required in the `X-API-Key` header. Without it, the API only answers this computer |
| `DASHBOARD_ACCESS_CODE` | Asks for a code before showing the dashboard |
| `ALERT_WEBHOOK_URL` | Also sends alerts to Slack or Discord |
| `BIOMETRIC_DB` | Database file. Default: `.biometric-tracker/biometric.db` in your home folder |
| `METRICS_HOST`, `METRICS_PORT` | Where the tracker serves metrics. Default: `127.0.0.1:8001` |

If the dashboard can be reached from other computers, set an access code.

## Accuracy

Measured with `python -m scripts.evaluate` on LFW, a public set of face photos:

| Test | Result |
|---|---|
| Enrolled people named correctly (10 people, 3 photos each) | 46 of 50 photos |
| Enrolled people named as someone else | 0 of 50 |
| Strangers given someone's name | 0 of 200 |
| Same-person pairs missed at the 0.45 threshold | 8.0% of 300 |
| Different-person pairs accepted at the 0.45 threshold | 0 of 300 |

Read these with care:

- LFW photos are mostly clear and front-facing. Expect worse from real cameras.
- The samples are small: 0 of 200 still allows a true rate of around 1.5%.
- They cover **faces only**. Body, gait and clothing colour have not been measured here.
  `--folder` tests face and body on your own photos.

## Limits

- On a laptop without an NVIDIA GPU, expect only a few frames per second, shared between cameras.
- Nobody can be named until a camera has seen their face, at least about 24 pixels wide.
- The detector sometimes takes a hand or an object for a person. It is boxed as `Unknown` but not
  logged. Someone new whose face is never seen is not logged either.
- Body matching relies largely on clothing, so it does not work from one day to the next.
- The tracker, API and dashboard must run on one computer, because they share a SQLite file.

## Tests

```bash
pip install pytest httpx
python -m pytest
```

They use fake models and finish in seconds.
