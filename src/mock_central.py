"""Student-built mock of the instructor's central API (contract v1 + v2 agent events).

Used for development and tests only; the real API is never contacted outside replay.

    MOCK_DATASET=data/all_stocks_5yr.csv MOCK_WARMUP=1000 MOCK_EVENTS=30 MOCK_AUTO_SECONDS=20 \
        python -m uvicorn --app-dir src mock_central:app --port 9000

Phases follow the spec: WAITING (warm-up history, null event) -> OPEN (one event
per released bar, with a deadline) -> CLOSED -> ... -> FINISHED (final target bar
visible, evidence accepted until evidence_deadline_utc). Admin routes advance the
replay and inject faults: 503/429 bursts, malformed bars that are repaired in the
next snapshot, and an event-identity mismatch between /session and /bars.
"""
import json
import math
import os
import re
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

PREDICTION_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date",
                   "status", "direction", "probability_up", "model_version", "model_sha256", "trained_through",
                   "data_sha256", "drift_detected", "reason_code"}
EVIDENCE_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action",
                 "outcome", "model_version", "details"}
ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE", "REJECT",
           "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"}
ABSTAIN_CODES = {"INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"}
HEX64 = re.compile(r"[0-9a-f]{64}")
RFC3339 = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})")


def synthetic_bars(rows=900, seed=7, shift_at=None):
    """Geometric random walk with valid OHLCV; optional volatility/volume regime shift."""
    rng = np.random.default_rng(seed)
    vol = np.full(rows, 0.02)
    volume_scale = np.full(rows, 1.0)
    if shift_at is not None:
        vol[shift_at:] = 0.06
        volume_scale[shift_at:] = 4.0
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, vol)))
    open_ = close * np.exp(rng.normal(0, vol / 2))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, vol))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, vol))
    volume = (rng.lognormal(15, 0.3, rows) * volume_scale).astype(int)
    dates = pd.bdate_range("2013-02-08", periods=rows).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "open": open_.round(4), "high": high.round(4), "low": low.round(4),
                         "close": close.round(4), "volume": volume})


def utc(ts):
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if ts else None


def error(status, code, message, headers=None):
    return JSONResponse({"error_code": code, "message": message}, status_code=status, headers=headers)


class Central:
    def __init__(self, bars, warmup, events, session_id="mock-session", token="mock-token", roll_no=None,
                 window_seconds=90, poll_seconds=5, evidence_grace_seconds=600, auto_seconds=0.0):
        if len(bars) < warmup + events + 1:
            raise ValueError("need one bar beyond the last event for its outcome")
        self.records = bars.reset_index(drop=True).to_dict(orient="records")
        self.warmup, self.events = warmup, events
        self.session_id, self.token, self.roll_no = session_id, token, roll_no
        self.window, self.poll_seconds, self.grace = window_seconds, poll_seconds, evidence_grace_seconds
        self.auto = auto_seconds
        self.phase, self.k = "WAITING", 0
        self.deadline = self.evidence_deadline = None
        self.changed = time.monotonic()
        self.predictions = {}     # (session, roll, event) -> (canonical payload, receipt)
        self.evidence = {}        # (session, roll, evidence_id) -> (canonical payload, receipt)
        self.counts = {"prediction_new": 0, "prediction_retry": 0, "prediction_conflict": 0, "prediction_invalid": 0,
                       "evidence_new": 0, "evidence_retry": 0, "evidence_conflict": 0, "evidence_invalid": 0}
        self.fail = []            # queued injected failures: (status, retry_after)
        self.malformed = {}       # event k -> list of (offset_from_latest, kind)
        self.mismatch_next = 0
        self.lock = threading.Lock()

    # ---- replay progression --------------------------------------------
    def event_id(self, k=None):
        k = self.k if k is None else k
        return f"evt-{k:04d}" if k else None

    def as_of_index(self):
        if self.phase == "WAITING":
            return self.warmup - 1
        if self.phase == "FINISHED":
            return self.warmup + self.events      # the final target-day bar is now visible
        return self.warmup + self.k - 1

    def open_next(self):
        if self.k >= self.events:
            return self.finish()
        self.k += 1
        self.phase = "OPEN"
        self.deadline = datetime.now(timezone.utc) + timedelta(seconds=self.window)
        self.changed = time.monotonic()

    def close(self):
        if self.phase == "OPEN":
            self.phase = "CLOSED"
            self.changed = time.monotonic()

    def finish(self):
        self.phase = "FINISHED"
        self.deadline = None
        self.evidence_deadline = datetime.now(timezone.utc) + timedelta(seconds=self.grace)

    def tick(self):
        now = datetime.now(timezone.utc)
        if self.phase == "OPEN" and self.deadline and now >= self.deadline:
            self.close()
        if self.auto and self.phase in ("WAITING", "CLOSED", "OPEN") and time.monotonic() - self.changed >= self.auto:
            if self.phase == "OPEN":
                self.close()
            else:
                self.open_next()

    def session(self):
        finished = self.phase == "FINISHED"
        live = self.phase in ("OPEN", "CLOSED")
        as_of = None
        if live or finished:
            as_of = self.records[self.as_of_index()]["date"]
        return {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": self.phase,
                "as_of": as_of,
                "next_session": self.records[self.as_of_index() + 1]["date"] if live else None,
                "event_id": self.event_id() if live else None,
                "deadline_utc": utc(self.deadline) if live else None,
                "poll_seconds": self.poll_seconds,
                "evidence_deadline_utc": utc(self.evidence_deadline)}

    def snapshot(self, limit):
        end = self.as_of_index() + 1
        rows = [dict(r) for r in self.records[max(0, end - limit):end]]
        for offset, kind in self.malformed.get(self.k, []) if self.phase in ("OPEN", "CLOSED") else []:
            i = len(rows) - 1 - offset
            if i < 0:
                continue
            if kind == "null_close":
                rows[i]["close"] = None
            elif kind == "negative_volume":
                rows[i]["volume"] = -abs(int(rows[i]["volume"]) or 1)
            elif kind == "bad_ohlc":
                rows[i]["high"] = rows[i]["low"] / 2
            elif kind == "duplicate_date":
                rows.insert(i, dict(rows[i], close=rows[i]["close"] * 1.01))
        live = self.phase in ("OPEN", "CLOSED")
        event = self.event_id() if live else None
        if live and self.mismatch_next:
            self.mismatch_next -= 1
            event = "evt-mismatch"
        return {"session_id": self.session_id, "event_id": event,
                "as_of": self.records[self.as_of_index()]["date"] if live or self.phase == "FINISHED" else None,
                "bars": rows}

    # ---- validation ----------------------------------------------------
    def check_prediction(self, p):
        if set(p) != PREDICTION_KEYS:
            return f"keys differ: missing {sorted(PREDICTION_KEYS - set(p))}, extra {sorted(set(p) - PREDICTION_KEYS)}"
        if p["schema_version"] != "1.0" or p["symbol"] != "NVDA":
            return "schema_version/symbol"
        if not isinstance(p["drift_detected"], bool):
            return "drift_detected must be boolean"
        if p["status"] == "PREDICTED":
            prob = p["probability_up"]
            if not isinstance(prob, (int, float)) or isinstance(prob, bool) or not math.isfinite(prob) \
                    or not 0 <= prob <= 1:
                return "probability_up must be finite in [0,1]"
            if p["direction"] != ("UP" if prob > 0.5 else "DOWN"):
                return "direction inconsistent with probability_up"
            for key in ("model_version", "model_sha256", "trained_through", "data_sha256"):
                if not p[key]:
                    return f"{key} required for PREDICTED"
        elif p["status"] == "ABSTAINED":
            if p["direction"] is not None or p["probability_up"] is not None:
                return "abstention must have null direction and probability_up"
            if p["reason_code"] not in ABSTAIN_CODES:
                return "invalid abstention reason_code"
            if p["data_sha256"] is None and p["reason_code"] != "INVALID_DATA":
                return "data_sha256 may be null only for INVALID_DATA"
        else:
            return "status"
        for key in ("model_sha256", "data_sha256"):
            if p[key] is not None and not HEX64.fullmatch(str(p[key])):
                return f"{key} must be lowercase sha256 hex"
        if p["trained_through"] and p["as_of"] and p["trained_through"] > p["as_of"]:
            return "trained_through after as_of"
        return None

    def check_identity(self, roll_no, session_id):
        if self.roll_no and roll_no != self.roll_no:
            return error(403, "IDENTITY_MISMATCH", "roll_no does not match credentials")
        if session_id != self.session_id:
            return error(403, "IDENTITY_MISMATCH", "session_id does not match credentials")
        return None


def create_app(central):
    app = FastAPI()
    app.state.central = central

    def guard(request):
        if request.headers.get("authorization") != f"Bearer {central.token}":
            return error(401, "UNAUTHORIZED", "invalid credentials")
        central.tick()
        if central.fail:
            status, retry_after = central.fail.pop(0)
            headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
            return error(status, "INJECTED", "injected failure", headers)
        return None

    @app.get("/v1/session")
    def get_session(request: Request):
        with central.lock:
            return guard(request) or central.session()

    @app.get("/v1/bars")
    def get_bars(request: Request, limit: int = 750):
        with central.lock:
            blocked = guard(request)
            if blocked:
                return blocked
            if not 1 <= limit <= 1500:
                return error(422, "INVALID_LIMIT", "limit must be 1-1500")
            return central.snapshot(limit)

    @app.post("/v1/predictions")
    async def post_prediction(request: Request):
        raw = await request.body()
        with central.lock:
            blocked = guard(request)
            if blocked:
                return blocked
            try:
                payload = json.loads(raw)
            except ValueError:
                central.counts["prediction_invalid"] += 1
                return error(422, "INVALID_JSON", "body is not JSON")
            if not isinstance(payload, dict):
                return error(422, "INVALID_PAYLOAD", "object expected")
            denied = central.check_identity(payload.get("roll_no"), payload.get("session_id"))
            if denied:
                return denied
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            key = (payload.get("session_id"), payload.get("roll_no"), payload.get("event_id"))
            if key in central.predictions:
                stored, receipt = central.predictions[key]
                if stored == canonical:
                    central.counts["prediction_retry"] += 1
                    return JSONResponse(receipt, status_code=200)
                central.counts["prediction_conflict"] += 1
                return error(409, "CONFLICT", "conflicting submission for accepted event")
            if central.phase != "OPEN" or payload.get("event_id") != central.event_id():
                central.counts["prediction_conflict"] += 1
                return error(409, "EVENT_CLOSED", "event is closed or stale")
            problem = central.check_prediction(payload)
            if not problem:
                session = central.session()
                if payload["as_of"] != session["as_of"] or payload["target_date"] != session["next_session"]:
                    problem = "as_of/target_date do not match the event"
            if problem:
                central.counts["prediction_invalid"] += 1
                return error(422, "INVALID_PAYLOAD", problem)
            receipt = {"receipt_id": secrets.token_hex(16), "accepted_at": utc(datetime.now(timezone.utc)),
                       "status": "ACCEPTED"}
            central.predictions[key] = (canonical, receipt)
            central.counts["prediction_new"] += 1
            return JSONResponse(receipt, status_code=201)

    @app.post("/v1/agent-events")
    async def post_evidence(request: Request):
        raw = await request.body()
        with central.lock:
            blocked = guard(request)
            if blocked:
                return blocked
            if len(raw) > 64 * 1024:
                return error(413, "TOO_LARGE", "maximum request size is 64 KiB")
            try:
                payload = json.loads(raw)
            except ValueError:
                return error(422, "INVALID_JSON", "body is not JSON")
            if not isinstance(payload, dict) or set(payload) != EVIDENCE_KEYS:
                central.counts["evidence_invalid"] += 1
                return error(422, "INVALID_PAYLOAD", "evidence keys differ from contract")
            denied = central.check_identity(payload["roll_no"], payload["session_id"])
            if denied:
                return denied
            problems = []
            if payload["schema_version"] != "1.0":
                problems.append("schema_version")
            if not isinstance(payload["evidence_id"], str) or not 0 < len(payload["evidence_id"]) <= 128:
                problems.append("evidence_id")
            if payload["action"] not in ACTIONS:
                problems.append("action")
            if not isinstance(payload["outcome"], str) or not payload["outcome"]:
                problems.append("outcome")
            if not isinstance(payload["details"], dict):
                problems.append("details")
            if not isinstance(payload["timestamp_utc"], str) or not RFC3339.fullmatch(payload["timestamp_utc"]):
                problems.append("timestamp_utc")
            if payload["model_version"] is not None and not isinstance(payload["model_version"], str):
                problems.append("model_version")
            released = {central.event_id(k) for k in range(1, central.k + 1)}
            if payload["event_id"] is not None and payload["event_id"] not in released:
                problems.append("event_id not released")
            if problems:
                central.counts["evidence_invalid"] += 1
                return error(422, "INVALID_PAYLOAD", ", ".join(problems))
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            key = (payload["session_id"], payload["roll_no"], payload["evidence_id"])
            if key in central.evidence:
                stored, receipt = central.evidence[key]
                if stored == canonical:
                    central.counts["evidence_retry"] += 1
                    return JSONResponse(receipt, status_code=200)
                central.counts["evidence_conflict"] += 1
                return error(409, "CONFLICT", "evidence_id reused with different content")
            if central.evidence_deadline and datetime.now(timezone.utc) > central.evidence_deadline:
                return error(409, "EVIDENCE_CLOSED", "evidence cutoff has passed")
            receipt = {"receipt_id": secrets.token_hex(16), "accepted_at": utc(datetime.now(timezone.utc)),
                       "status": "ACCEPTED"}
            central.evidence[key] = (canonical, receipt)
            central.counts["evidence_new"] += 1
            return JSONResponse(receipt, status_code=201)

    # ---- admin (mock only) ---------------------------------------------
    @app.post("/admin/open")
    def admin_open():
        with central.lock:
            central.close()
            central.open_next()
            return central.session()

    @app.post("/admin/close")
    def admin_close():
        with central.lock:
            central.close()
            return central.session()

    @app.post("/admin/finish")
    def admin_finish():
        with central.lock:
            central.finish()
            return central.session()

    @app.post("/admin/faults")
    def admin_faults(fail: int = 0, status: int = 503, retry_after: float | None = None,
                     malform: str | None = None, offset: int = 0, event: int | None = None, mismatch: int = 0):
        """fail: next N requests get `status`; malform: null_close|negative_volume|bad_ohlc|duplicate_date
        applied to the bar `offset` rows before the latest, only in snapshots of `event` (default: next)."""
        with central.lock:
            central.fail.extend([(status, retry_after)] * fail)
            if malform:
                target = event if event is not None else central.k + 1
                central.malformed.setdefault(target, []).append((offset, malform))
            central.mismatch_next += mismatch
            return {"ok": True}

    @app.get("/admin/state")
    def admin_state():
        with central.lock:
            return {**central.session(), "k": central.k, "events": central.events, **central.counts,
                    "accepted_predictions": len(central.predictions), "accepted_evidence": len(central.evidence),
                    "evidence_actions": sorted({json.loads(v[0])["action"] for v in central.evidence.values()})}

    @app.get("/admin/predictions")
    def admin_predictions():
        with central.lock:
            return [json.loads(v[0]) for v in central.predictions.values()]

    @app.get("/admin/evidence")
    def admin_evidence():
        with central.lock:
            return [json.loads(v[0]) for v in central.evidence.values()]

    return app


def _from_env():
    path = os.environ.get("MOCK_DATASET")
    if path and os.path.exists(path):
        from pipeline import read_csv
        bars = read_csv(path)
    else:
        bars = synthetic_bars(rows=900, shift_at=int(os.environ.get("MOCK_SHIFT_AT", "780")))
    events = int(os.environ.get("MOCK_EVENTS", "60"))
    warmup = int(os.environ.get("MOCK_WARMUP", str(len(bars) - events - 1)))
    return Central(bars, warmup, events, session_id=os.environ.get("SESSION_ID") or "mock-session",
                   token=os.environ.get("MARKET_API_TOKEN") or "mock-token",
                   roll_no=os.environ.get("MOCK_ROLL_NO") or None,
                   window_seconds=float(os.environ.get("MOCK_WINDOW_SECONDS", "90")),
                   poll_seconds=float(os.environ.get("MOCK_POLL_SECONDS", "5")),
                   auto_seconds=float(os.environ.get("MOCK_AUTO_SECONDS", "0")))


app = create_app(_from_env()) if os.environ.get("MOCK_AUTOSTART", "1") == "1" else None
