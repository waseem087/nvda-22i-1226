"""Local stand-in for the instructor replay API (contract assumed; see market.py).

Replays NVDA bars from a CSV (or a synthetic series) one event at a time.
Admin routes let tests and demos advance time and inject faults.

    MOCK_DATASET=data/all_stocks_5yr.csv MOCK_START=750 MOCK_STEP_SECONDS=2 \
        uvicorn mock_server:app --port 9000
"""
import hashlib
import os
import threading
import time

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse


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


class Replay:
    def __init__(self, bars, start, session="mock-session", token="", step_seconds=0.0):
        self.bars = bars.reset_index(drop=True)
        self.cursor = start          # index of the newest revealed bar
        self.session, self.token, self.step_seconds = session, token, step_seconds
        self.receipts = {}           # idempotency key -> (receipt, payload hash)
        self.submissions = []        # every accepted first submission
        self.duplicates = 0
        self.fail_next = 0
        self.fail_status = 503
        self.corrupt_next = 0
        self.lock = threading.Lock()
        self.last_step = time.monotonic()

    def done(self):
        return self.cursor >= len(self.bars)

    def maybe_advance(self):
        if self.step_seconds and time.monotonic() - self.last_step >= self.step_seconds:
            self.cursor += 1
            self.last_step = time.monotonic()


def create_app(replay):
    app = FastAPI()
    app.state.replay = replay

    def auth(authorization):
        if replay.token and authorization != f"Bearer {replay.token}":
            raise HTTPException(401, "bad token")

    def session_ok(session):
        if session != replay.session:
            raise HTTPException(404, "unknown session")

    @app.get("/sessions/{session}/bars")
    def bars(session: str, limit: int = 750, authorization: str = Header(None)):
        auth(authorization)
        session_ok(session)
        with replay.lock:
            replay.maybe_advance()
            if replay.done():
                return {"done": True, "event_id": None, "bars": []}
            window = replay.bars.iloc[max(0, replay.cursor + 1 - limit): replay.cursor + 1]
            records = window.to_dict(orient="records")
            if replay.corrupt_next:
                replay.corrupt_next -= 1
                records[-1] = {**records[-1], "high": records[-1]["low"] / 2}
            return {"done": False, "event_id": f"{replay.session}-{replay.cursor:05d}", "bars": records}

    @app.post("/sessions/{session}/predictions")
    async def submit(session: str, request: Request, authorization: str = Header(None),
                     idempotency_key: str = Header(None)):
        auth(authorization)
        session_ok(session)
        if not idempotency_key:
            raise HTTPException(400, "Idempotency-Key required")
        body = await request.body()
        digest = hashlib.sha256(body).hexdigest()
        with replay.lock:
            if replay.fail_next:
                replay.fail_next -= 1
                return JSONResponse({"detail": "injected failure"}, status_code=replay.fail_status)
            if idempotency_key in replay.receipts:
                receipt, previous = replay.receipts[idempotency_key]
                replay.duplicates += 1
                if previous != digest:
                    return JSONResponse({"detail": "key reused with different body", "receipt_id": receipt},
                                        status_code=409)
                return {"receipt_id": receipt, "duplicate": True}
            receipt = f"rcpt-{len(replay.receipts) + 1:05d}"
            replay.receipts[idempotency_key] = (receipt, digest)
            replay.submissions.append(await request.json())
            return {"receipt_id": receipt}

    @app.post("/admin/advance")
    def advance(steps: int = 1):
        with replay.lock:
            replay.cursor += steps
            return {"cursor": replay.cursor, "done": replay.done()}

    @app.post("/admin/faults")
    def faults(fail_next: int = 0, status: int = 503, corrupt_next: int = 0):
        with replay.lock:
            replay.fail_next, replay.fail_status, replay.corrupt_next = fail_next, status, corrupt_next
        return {"ok": True}

    @app.get("/admin/state")
    def state():
        with replay.lock:
            return {"cursor": replay.cursor, "accepted": len(replay.submissions),
                    "duplicates": replay.duplicates, "done": replay.done()}

    return app


def _from_env():
    path = os.environ.get("MOCK_DATASET")
    if path and os.path.exists(path):
        from pipeline import read_csv
        bars = read_csv(path)
    else:
        bars = synthetic_bars(shift_at=int(os.environ.get("MOCK_SHIFT_AT", "780")))
    start = int(os.environ.get("MOCK_START", str(min(750, len(bars) - 2))))
    return Replay(bars, start, session=os.environ.get("SESSION_ID", "mock-session"),
                  token=os.environ.get("MARKET_API_TOKEN", ""),
                  step_seconds=float(os.environ.get("MOCK_STEP_SECONDS", "0")))


app = create_app(_from_env()) if os.environ.get("MOCK_AUTOSTART", "1") == "1" else None
