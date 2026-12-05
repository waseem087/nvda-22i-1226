"""Durable decision outbox and evidence log on the evidence volume.

A decision is written (and fsynced by SQLite) before it is submitted. The
idempotency key is derived from the event, so a crash at any point leads to a
resend with the same key rather than a second, different submission.
"""
import hashlib
import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    event_id TEXT PRIMARY KEY,
    as_of TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,              -- PREDICTED or ABSTAINED
    p_up REAL,
    baseline_p REAL,
    model_version TEXT,
    payload TEXT NOT NULL,
    delivery TEXT NOT NULL,            -- pending, submitted, rejected
    receipt_id TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    outcome REAL,                      -- matured label, NULL until known
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS retrains (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL NOT NULL,
    as_of TEXT,
    outcome TEXT NOT NULL,
    reason TEXT,
    incumbent TEXT,
    candidate TEXT,
    detail TEXT
);
"""


def idempotency_key(roll_no, session_id, event_id):
    return hashlib.sha256(f"{roll_no}:{session_id}:{event_id}".encode()).hexdigest()[:40]


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(self.directory / "agent.db", check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(SCHEMA)
        self.log_path = self.directory / "events.jsonl"

    @classmethod
    def open_existing(cls, directory):
        """Read-only helpers for the API: None when nothing has been recorded."""
        return cls(directory) if (Path(directory) / "agent.db").exists() else None

    def log(self, kind, **fields):
        line = json.dumps({"at": utc_now(), "kind": kind, **fields}, default=str)
        with self.lock, open(self.log_path, "a") as handle:
            handle.write(line + "\n")
            handle.flush()

    def record(self, event_id, as_of, key, status, p_up, baseline_p, model_version, payload):
        """Write-ahead insert. Returns the stored row, which may predate this call."""
        now = time.time()
        with self.lock:
            self.db.execute(
                "INSERT OR IGNORE INTO decisions (event_id, as_of, idempotency_key, status, p_up, baseline_p,"
                " model_version, payload, delivery, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)",
                (event_id, as_of, key, status, p_up, baseline_p, model_version, json.dumps(payload), now, now))
            return self._get(event_id)

    def _get(self, event_id):
        row = self.db.execute("SELECT * FROM decisions WHERE event_id = ?", (event_id,)).fetchone()
        return dict(row) if row else None

    def get(self, event_id):
        with self.lock:
            return self._get(event_id)

    def pending(self):
        with self.lock:
            rows = self.db.execute("SELECT * FROM decisions WHERE delivery = 'pending' ORDER BY created_at").fetchall()
        return [dict(row) for row in rows]

    def mark_submitted(self, event_id, receipt_id):
        with self.lock:
            self.db.execute("UPDATE decisions SET delivery='submitted', receipt_id=?, attempts=attempts+1,"
                            " last_error=NULL, updated_at=? WHERE event_id=?", (receipt_id, time.time(), event_id))

    def mark_failed(self, event_id, error, permanent):
        with self.lock:
            self.db.execute("UPDATE decisions SET delivery=?, attempts=attempts+1, last_error=?, updated_at=?"
                            " WHERE event_id=?", ("rejected" if permanent else "pending", error, time.time(), event_id))

    def latest(self):
        with self.lock:
            row = self.db.execute("SELECT * FROM decisions ORDER BY created_at DESC, rowid DESC LIMIT 1").fetchone()
        return dict(row) if row else None

    def last_receipt(self):
        with self.lock:
            row = self.db.execute("SELECT receipt_id FROM decisions WHERE receipt_id IS NOT NULL"
                                  " ORDER BY updated_at DESC LIMIT 1").fetchone()
        return row[0] if row else None

    def unmatured(self):
        with self.lock:
            rows = self.db.execute("SELECT event_id, as_of FROM decisions WHERE outcome IS NULL").fetchall()
        return [dict(row) for row in rows]

    def set_outcome(self, event_id, outcome):
        with self.lock:
            self.db.execute("UPDATE decisions SET outcome=? WHERE event_id=?", (outcome, event_id))

    def matured(self, limit):
        """Most recent predictions whose label is known, oldest first."""
        with self.lock:
            rows = self.db.execute(
                "SELECT as_of, p_up, baseline_p, outcome, model_version FROM decisions"
                " WHERE outcome IS NOT NULL AND status='PREDICTED' ORDER BY as_of DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in reversed(rows)]

    def record_retrain(self, as_of, outcome, reason, incumbent, candidate, detail):
        with self.lock:
            self.db.execute("INSERT INTO retrains (at, as_of, outcome, reason, incumbent, candidate, detail)"
                            " VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (time.time(), as_of, outcome, reason, incumbent, candidate, json.dumps(detail, default=str)))

    def last_retrain(self):
        with self.lock:
            row = self.db.execute("SELECT * FROM retrains ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None

    def close(self):
        with self.lock:
            if self.db is not None:
                self.db.close()
                self.db = None
