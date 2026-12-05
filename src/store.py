"""Durable state on the evidence volume (SQLite, WAL, synchronous=FULL).

- predictions: the exact envelope is written BEFORE the first POST; the receipt is attached on success.
- evidence: central agent-event envelopes awaiting delivery, with receipts.
- bars: the separately kept valid history; the latest snapshot is authoritative for the dates it covers.
- retrain_requests: drift-triggered requests, including blocked ones that resume later.
- kv: small agent state that must survive restarts (alert state, counters).
"""
import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    event_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, as_of TEXT, target_date TEXT,
    payload TEXT NOT NULL, status TEXT NOT NULL, delivery TEXT NOT NULL DEFAULT 'pending',
    receipt TEXT, attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT,
    p_up REAL, baseline_p REAL, outcome REAL, created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS evidence (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, evidence_id TEXT UNIQUE, event_id TEXT, action TEXT NOT NULL,
    payload TEXT NOT NULL, delivery TEXT NOT NULL, receipt TEXT, attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT, next_try REAL NOT NULL DEFAULT 0, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS bars (
    date TEXT PRIMARY KEY, open REAL, high REAL, low REAL, close REAL, volume REAL,
    source TEXT, updated_at REAL);
CREATE TABLE IF NOT EXISTS retrain_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT, trigger_evidence_id TEXT, reason TEXT,
    state TEXT NOT NULL, outcome TEXT, detail TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
"""


class Store:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.directory / "agent.db", check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(SCHEMA)

    @classmethod
    def open_existing(cls, directory):
        return cls(directory) if (Path(directory) / "agent.db").exists() else None

    def _all(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def _one(self, sql, args=()):
        rows = self._all(sql, args)
        return rows[0] if rows else None

    def _run(self, sql, args=()):
        with self.lock:
            return self.db.execute(sql, args)

    # ---- JSON Lines evidence files --------------------------------------
    def append_jsonl(self, name, record):
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self.lock, open(self.directory / name, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()

    def archive_snapshot(self, session_id, event_id, raw_text):
        folder = self.directory / "snapshots" / session_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{event_id}.json"
        if not path.exists():          # preserve the ORIGINAL received snapshot, even if later repaired
            path.write_text(raw_text, encoding="utf-8")
        return str(path.relative_to(self.directory))

    # ---- predictions -----------------------------------------------------
    def insert_prediction(self, event_id, session_id, as_of, target_date, payload, p_up, baseline_p):
        now = time.time()
        self._run("INSERT OR IGNORE INTO predictions (event_id, session_id, as_of, target_date, payload, status,"
                  " p_up, baseline_p, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                  (event_id, session_id, as_of, target_date, json.dumps(payload), payload["status"], p_up,
                   baseline_p, now, now))
        return self.prediction(event_id)

    def prediction(self, event_id):
        return self._one("SELECT * FROM predictions WHERE event_id=?", (event_id,))

    def latest_prediction(self):
        return self._one("SELECT * FROM predictions ORDER BY created_at DESC, rowid DESC LIMIT 1")

    def pending_predictions(self):
        return self._all("SELECT * FROM predictions WHERE delivery='pending' ORDER BY created_at")

    def prediction_attempted(self, event_id, error=None):
        self._run("UPDATE predictions SET attempts=attempts+1, last_error=?, updated_at=? WHERE event_id=?",
                  (error, time.time(), event_id))

    def prediction_accepted(self, event_id, receipt):
        self._run("UPDATE predictions SET delivery='accepted', receipt=?, last_error=NULL, updated_at=?"
                  " WHERE event_id=?", (json.dumps(receipt), time.time(), event_id))

    def prediction_failed(self, event_id, error):
        self._run("UPDATE predictions SET delivery='failed', last_error=?, updated_at=? WHERE event_id=?",
                  (error, time.time(), event_id))

    def last_receipt_id(self):
        row = self._one("SELECT receipt FROM predictions WHERE receipt IS NOT NULL ORDER BY updated_at DESC LIMIT 1")
        return json.loads(row["receipt"])["receipt_id"] if row else None

    def unmatured(self):
        return self._all("SELECT event_id, as_of FROM predictions WHERE outcome IS NULL AND status='PREDICTED'")

    def set_outcome(self, event_id, outcome):
        self._run("UPDATE predictions SET outcome=? WHERE event_id=?", (outcome, event_id))

    def matured(self, limit):
        rows = self._all("SELECT as_of, p_up, baseline_p, outcome FROM predictions WHERE outcome IS NOT NULL"
                         " AND status='PREDICTED' ORDER BY as_of DESC LIMIT ?", (limit,))
        return list(reversed(rows))

    # ---- central evidence outbox ------------------------------------------
    def next_evidence_seq(self):
        row = self._one("SELECT COALESCE(MAX(seq), 0) + 1 AS n FROM evidence")
        return row["n"]

    def queue_evidence(self, evidence_id, event_id, action, payload, delivery):
        self._run("INSERT OR IGNORE INTO evidence (evidence_id, event_id, action, payload, delivery, created_at)"
                  " VALUES (?,?,?,?,?,?)", (evidence_id, event_id, action, json.dumps(payload), delivery, time.time()))

    def due_evidence(self, now, limit=25):
        return self._all("SELECT * FROM evidence WHERE delivery='pending' AND next_try<=? ORDER BY seq LIMIT ?",
                         (now, limit))

    def evidence_result(self, evidence_id, delivery, receipt=None, error=None, next_try=0.0):
        self._run("UPDATE evidence SET delivery=?, receipt=?, last_error=?, attempts=attempts+1, next_try=?"
                  " WHERE evidence_id=?", (delivery, json.dumps(receipt) if receipt else None, error, next_try,
                                           evidence_id))

    def evidence_counts(self):
        return {r["delivery"]: r["n"] for r in self._all("SELECT delivery, COUNT(*) n FROM evidence GROUP BY 1")}

    # ---- valid history ------------------------------------------------------
    def merge_bars(self, valid_rows, covered_dates, source):
        """Latest snapshot is authoritative for its covered span: rows in that span that are
        now invalid or absent are dropped; valid rows are inserted or corrected."""
        now = time.time()
        with self.lock:
            self.db.execute("BEGIN")
            try:
                if covered_dates:
                    keep = [r["date"] for r in valid_rows]
                    marks = ",".join("?" * len(keep)) or "''"
                    self.db.execute(f"DELETE FROM bars WHERE date BETWEEN ? AND ? AND date NOT IN ({marks})",
                                    (min(covered_dates), max(covered_dates), *keep))
                self.db.executemany(
                    "INSERT INTO bars (date, open, high, low, close, volume, source, updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(date) DO UPDATE SET open=excluded.open,"
                    " high=excluded.high, low=excluded.low, close=excluded.close, volume=excluded.volume,"
                    " source=excluded.source, updated_at=excluded.updated_at",
                    [(r["date"], r["open"], r["high"], r["low"], r["close"], r["volume"], source, now)
                     for r in valid_rows])
                self.db.execute("COMMIT")
            except Exception:
                self.db.execute("ROLLBACK")
                raise

    def history(self, through=None):
        sql = "SELECT date, open, high, low, close, volume FROM bars"
        rows = self._all(sql + (" WHERE date<=? ORDER BY date" if through else " ORDER BY date"),
                         (through,) if through else ())
        return rows

    # ---- retrain requests ----------------------------------------------------
    def add_retrain_request(self, event_id, trigger_evidence_id, reason, state):
        now = time.time()
        cursor = self._run("INSERT INTO retrain_requests (event_id, trigger_evidence_id, reason, state, created_at,"
                           " updated_at) VALUES (?,?,?,?,?,?)", (event_id, trigger_evidence_id, reason, state, now, now))
        return cursor.lastrowid

    def retrain_requests(self, states):
        marks = ",".join("?" * len(states))
        return self._all(f"SELECT * FROM retrain_requests WHERE state IN ({marks}) ORDER BY id", tuple(states))

    def update_retrain(self, request_id, state, outcome=None, detail=None):
        self._run("UPDATE retrain_requests SET state=?, outcome=COALESCE(?, outcome), detail=COALESCE(?, detail),"
                  " updated_at=? WHERE id=?", (state, outcome, json.dumps(detail, default=str) if detail else None,
                                               time.time(), request_id))

    # ---- key/value ---------------------------------------------------------
    def get(self, key, default=None):
        row = self._one("SELECT value FROM kv WHERE key=?", (key,))
        return json.loads(row["value"]) if row else default

    def put(self, key, value):
        self._run("INSERT INTO kv (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                  (key, json.dumps(value, default=str)))

    def close(self):
        with self.lock:
            if self.db is not None:
                self.db.close()
                self.db = None
