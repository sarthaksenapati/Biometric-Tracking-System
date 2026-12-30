"""SQLite storage shared by the tracker, the API and the dashboard.

Each call opens its own short connection, so any thread or process can use a
Database object. WAL mode lets the dashboard read while the tracker writes.
"""

import io
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from utils.config import DB_FILE, EMBEDDING_MODELS, HISTORY_DAYS

SCHEMA = """
CREATE TABLE IF NOT EXISTS persons (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE COLLATE NOCASE,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    person_id INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    modality  TEXT NOT NULL,
    model     TEXT NOT NULL,
    data      BLOB NOT NULL,
    PRIMARY KEY (person_id, modality)
);
CREATE TABLE IF NOT EXISTS sightings (
    id         INTEGER PRIMARY KEY,
    ts         REAL NOT NULL,
    person     TEXT NOT NULL COLLATE NOCASE,
    known      INTEGER NOT NULL,
    cam_id     INTEGER NOT NULL,
    location   TEXT NOT NULL,
    confidence REAL NOT NULL,
    source     TEXT NOT NULL,
    upper      TEXT,
    lower      TEXT
);
CREATE INDEX IF NOT EXISTS idx_sightings_ts ON sightings(ts);
CREATE INDEX IF NOT EXISTS idx_sightings_person ON sightings(person, ts);
CREATE TABLE IF NOT EXISTS handoffs (
    id        INTEGER PRIMARY KEY,
    ts        REAL NOT NULL,
    person    TEXT NOT NULL COLLATE NOCASE,
    from_loc  TEXT NOT NULL,
    to_loc    TEXT NOT NULL,
    elapsed_s REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_handoffs_ts ON handoffs(ts);
CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY,
    key         TEXT NOT NULL,
    message     TEXT NOT NULL,
    severity    TEXT NOT NULL,
    raised_at   REAL NOT NULL,
    resolved_at REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_alerts_open
    ON alerts(key) WHERE resolved_at IS NULL;
CREATE TABLE IF NOT EXISTS commands (
    id      INTEGER PRIMARY KEY,
    ts      REAL NOT NULL,
    action  TEXT NOT NULL,
    args    TEXT NOT NULL,
    result  TEXT
);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def _pack(array) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.asarray(array, dtype=np.float32), allow_pickle=False)
    return buf.getvalue()


def _unpack(blob: bytes) -> np.ndarray:
    return np.load(io.BytesIO(blob), allow_pickle=False)


def clean_name(name: str) -> str:
    name = " ".join(str(name).split())
    if not name or len(name) > 80:
        raise ValueError("A name must be 1 to 80 characters long")
    if name.lower() == "unknown" or name.lower().startswith("person_"):
        raise ValueError("'Unknown' and 'Person_…' are reserved names")
    return name


class Database:
    def __init__(self, path=None):
        self.path = Path(path or DB_FILE)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            with conn:      # commit on success, roll back on error
                yield conn
        finally:
            conn.close()

    # ── Key/value ────────────────────────────────────────────────────────────

    @staticmethod
    def _bump(conn, key) -> int:
        row = conn.execute(
            "INSERT INTO kv VALUES (?, '1') ON CONFLICT(key) DO UPDATE "
            "SET value = CAST(value AS INTEGER) + 1 RETURNING value", (key,)
        ).fetchone()
        return int(row["value"])

    def next_unknown_number(self) -> int:
        """Never reused, so an old Person_3 is not confused with a new one."""
        with self._connect() as c:
            return self._bump(c, "unknown_counter")

    def gallery_version(self) -> int:
        with self._connect() as c:
            row = c.execute("SELECT value FROM kv WHERE key='gallery_version'").fetchone()
        return int(row["value"]) if row else 0

    def set_live_state(self, state: dict):
        with self._connect() as c:
            c.execute("INSERT OR REPLACE INTO kv VALUES ('live_state', ?)",
                      (json.dumps({**state, "written_at": time.time()}),))

    def live_state(self) -> dict | None:
        with self._connect() as c:
            row = c.execute("SELECT value FROM kv WHERE key='live_state'").fetchone()
        return json.loads(row["value"]) if row else None

    # ── People and embeddings ────────────────────────────────────────────────

    def save_embeddings(self, name: str, embeddings: dict, models: dict | None = None,
                        must_be_new: bool = False):
        """Save {modality: array} for a person, all in one transaction."""
        name = clean_name(name)
        with self._connect() as c:
            row = c.execute("SELECT id FROM persons WHERE name=?", (name,)).fetchone()
            if row and must_be_new:
                raise ValueError(f"'{name}' is already enrolled")
            pid = row["id"] if row else c.execute(
                "INSERT INTO persons(name, created_at) VALUES (?, ?)",
                (name, time.time())).lastrowid
            for modality, array in embeddings.items():
                model = (models or EMBEDDING_MODELS)[modality]
                c.execute("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)",
                          (pid, modality, model, _pack(array)))
            self._bump(c, "gallery_version")

    def load_gallery(self) -> dict:
        """{name: {modality: array}}, only for the models in use now."""
        with self._connect() as c:
            rows = c.execute(
                "SELECT p.name, e.modality, e.model, e.data FROM embeddings e "
                "JOIN persons p ON p.id = e.person_id").fetchall()
        gallery: dict = {}
        for r in rows:
            if EMBEDDING_MODELS.get(r["modality"]) == r["model"]:
                gallery.setdefault(r["name"], {})[r["modality"]] = _unpack(r["data"])
        return gallery

    def list_persons(self) -> list[dict]:
        with self._connect() as c:
            rows = c.execute(
                "SELECT p.name, p.created_at, GROUP_CONCAT(e.modality) AS modalities "
                "FROM persons p LEFT JOIN embeddings e ON e.person_id = p.id "
                "GROUP BY p.id ORDER BY p.name").fetchall()
        return [{**dict(r), "modalities": sorted((r["modalities"] or "").split(","))}
                for r in rows]

    def rename_person(self, old: str, new: str):
        new = clean_name(new)
        with self._connect() as c:
            try:
                changed = c.execute("UPDATE persons SET name=? WHERE name=?",
                                    (new, old)).rowcount
            except sqlite3.IntegrityError:
                raise ValueError(f"'{new}' is already enrolled") from None
            if not changed:
                raise ValueError(f"'{old}' is not enrolled")
            self._relabel(c, old, new)
            self._bump(c, "gallery_version")

    @staticmethod
    def _relabel(conn, old, new):
        conn.execute("UPDATE sightings SET person=?, known=1 WHERE person=?", (new, old))
        conn.execute("UPDATE handoffs SET person=? WHERE person=?", (new, old))

    def relabel_history(self, old: str, new: str):
        with self._connect() as c:
            self._relabel(c, old, new)

    @staticmethod
    def _erase_history(conn, name) -> int:
        n = conn.execute("DELETE FROM sightings WHERE person=?", (name,)).rowcount
        return n + conn.execute("DELETE FROM handoffs WHERE person=?", (name,)).rowcount

    def forget_history(self, name: str):
        with self._connect() as c:
            self._erase_history(c, name)

    def delete_person(self, name: str):
        """Erase a person: embeddings and location history."""
        with self._connect() as c:
            n = c.execute("DELETE FROM persons WHERE name=?", (name,)).rowcount
            n += self._erase_history(c, name)
            self._bump(c, "gallery_version")
        if not n:
            raise ValueError(f"'{name}' was not found")

    # ── History ──────────────────────────────────────────────────────────────

    def add_sighting(self, person, known, cam_id, location, confidence, source,
                     upper=None, lower=None, ts=None):
        with self._connect() as c:
            c.execute(
                "INSERT INTO sightings(ts, person, known, cam_id, location, confidence,"
                " source, upper, lower) VALUES (?,?,?,?,?,?,?,?,?)",
                (ts or time.time(), person, int(known), cam_id, location,
                 float(confidence), source, upper, lower))

    def add_handoff(self, person, from_loc, to_loc, elapsed_s, ts=None):
        with self._connect() as c:
            c.execute(
                "INSERT INTO handoffs(ts, person, from_loc, to_loc, elapsed_s) "
                "VALUES (?,?,?,?,?)",
                (ts or time.time(), person, from_loc, to_loc, float(elapsed_s)))

    def sightings(self, person=None, location=None, upper=None, lower=None,
                  since=None, limit=100) -> list[dict]:
        """Newest first."""
        where, args = ["1=1"], []
        for column, value in (("person", person), ("location", location),
                              ("upper", upper), ("lower", lower)):
            if value:
                where.append(f"{column} = ?")
                args.append(value)
        if since is not None:
            where.append("ts >= ?")
            args.append(since)
        with self._connect() as c:
            rows = c.execute(f"SELECT * FROM sightings WHERE {' AND '.join(where)} "
                             "ORDER BY ts DESC, id DESC LIMIT ?", (*args, limit)).fetchall()
        return [dict(r) for r in rows]

    def handoffs(self, since=None, limit=100) -> list[dict]:
        with self._connect() as c:
            rows = c.execute("SELECT * FROM handoffs WHERE ts >= ? "
                             "ORDER BY ts DESC, id DESC LIMIT ?",
                             (since or 0, limit)).fetchall()
        return [dict(r) for r in rows]

    def last_seen(self) -> list[dict]:
        """The most recent sighting of every person."""
        with self._connect() as c:
            # With MAX(), SQLite takes the other columns from the matching row.
            rows = c.execute("SELECT *, MAX(ts) AS ts FROM sightings "
                             "GROUP BY person ORDER BY ts DESC").fetchall()
        return [dict(r) for r in rows]

    def prune(self, now=None):
        cutoff = (now or time.time()) - HISTORY_DAYS * 86400
        with self._connect() as c:
            c.execute("DELETE FROM sightings WHERE ts < ?", (cutoff,))
            c.execute("DELETE FROM handoffs WHERE ts < ?", (cutoff,))
            c.execute("DELETE FROM alerts WHERE resolved_at < ?", (cutoff,))
            c.execute("DELETE FROM commands WHERE ts < ?", (cutoff,))

    # ── Alerts ───────────────────────────────────────────────────────────────

    def open_alert(self, key, message, severity) -> bool:
        """False if this alert is already open."""
        with self._connect() as c:
            return c.execute(
                "INSERT OR IGNORE INTO alerts(key, message, severity, raised_at) "
                "VALUES (?,?,?,?)", (key, message, severity, time.time())).rowcount > 0

    def close_alert(self, key) -> bool:
        with self._connect() as c:
            return c.execute("UPDATE alerts SET resolved_at=? "
                             "WHERE key=? AND resolved_at IS NULL",
                             (time.time(), key)).rowcount > 0

    def alerts(self, open_only=False, limit=100) -> list[dict]:
        where = "WHERE resolved_at IS NULL" if open_only else ""
        with self._connect() as c:
            rows = c.execute(f"SELECT * FROM alerts {where} "
                             "ORDER BY raised_at DESC, id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    # ── Commands to the running tracker ──────────────────────────────────────

    def send_command(self, action: str, **args) -> int:
        with self._connect() as c:
            return c.execute("INSERT INTO commands(ts, action, args) VALUES (?,?,?)",
                             (time.time(), action, json.dumps(args))).lastrowid

    def pending_commands(self) -> list[dict]:
        with self._connect() as c:
            rows = c.execute("SELECT * FROM commands WHERE result IS NULL "
                             "ORDER BY id").fetchall()
        return [{**dict(r), "args": json.loads(r["args"])} for r in rows]

    def finish_command(self, command_id: int, result: str):
        with self._connect() as c:
            c.execute("UPDATE commands SET result=? WHERE id=?", (result, command_id))

    def wait_for_command(self, command_id: int, timeout: float = 5.0) -> str | None:
        """The tracker's reply. None means it did not answer, and the command is
        withdrawn so that it cannot run unexpectedly later."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._connect() as c:
                row = c.execute("SELECT result FROM commands WHERE id=?",
                                (command_id,)).fetchone()
            if row and row["result"] is not None:
                return row["result"]
            time.sleep(0.1)
        with self._connect() as c:
            c.execute("DELETE FROM commands WHERE id=? AND result IS NULL", (command_id,))
        return None
