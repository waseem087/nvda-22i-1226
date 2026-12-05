"""Agent trace: local agent_events.jsonl plus the central evidence outbox.

Every action is written locally. In replay mode it is also queued as a v2
agent-event envelope and delivered to POST /v1/agent-events with retries until
the evidence cutoff; receipts go to agent_receipts.jsonl. Delivery never runs
before an on-time prediction (the agent drains the outbox after submitting).
"""
import json
import math
import time
from datetime import datetime, timezone

import numpy as np

from central import ACCEPTED, RETRY, classify
from policy import SCHEMA_VERSION

ACTIONS = ("FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE", "REJECT",
           "PREDICT", "SUBMIT", "ABSTAIN", "ERROR")
LOCAL_ONLY = {"FETCH"}            # high-volume, no evidential value centrally
MAX_BYTES = 60 * 1024             # stay under the 64 KiB request limit


def utc_now(offset=0.0):
    return datetime.fromtimestamp(time.time() + offset, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def jsonable(value):
    """Plain JSON types only: numpy scalars to Python, non-finite floats to None."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class Recorder:
    def __init__(self, store, roll_no, session_id, central=None):
        self.store, self.roll_no, self.session_id = store, roll_no, session_id
        self.central = central            # None in offline mode: no central calls at all
        self.last_action = None

    def record(self, action, outcome, event_id=None, model_version=None, details=None):
        assert action in ACTIONS, action
        details = jsonable(details or {})
        if len(json.dumps(details)) > MAX_BYTES:
            details = {"truncated": True, "keys": sorted(details)[:50],
                       "note": "details exceeded 60 KiB; full values in agent_events.jsonl"}
        with self.store.lock:
            seq = self.store.next_evidence_seq()
            evidence_id = f"{event_id or 'session'}-{action.lower()}-{seq:06d}"[:128]
            stamp = utc_now()
            local = {"timestamp_utc": stamp, "roll_no": self.roll_no, "session_id": self.session_id,
                     "event_id": event_id, "action": action, "outcome": outcome, "model_version": model_version,
                     "details": details, "evidence_id": evidence_id}
            self.store.append_jsonl("agent_events.jsonl", local)
            envelope = {"schema_version": SCHEMA_VERSION, "roll_no": self.roll_no, "session_id": self.session_id,
                        "event_id": event_id, "evidence_id": evidence_id, "timestamp_utc": stamp, "action": action,
                        "outcome": outcome, "model_version": model_version, "details": details}
            central = self.central is not None and action not in LOCAL_ONLY
            self.store.queue_evidence(evidence_id, event_id, action, envelope, "pending" if central else "local")
        self.last_action = action
        return evidence_id

    def deliver(self, evidence_deadline=None, budget_seconds=3.0, now=time.time):
        """Send due evidence; returns number accepted. Stops early on rate limiting or budget."""
        if self.central is None:
            return 0
        started, accepted = time.monotonic(), 0
        for row in self.store.due_evidence(now()):
            if evidence_deadline is not None and now() > evidence_deadline:
                self.store.evidence_result(row["evidence_id"], "expired", error="evidence cutoff passed")
                continue
            payload = json.loads(row["payload"])
            reply = self.central.post_evidence(payload)
            kind = classify(reply)
            self.store.append_jsonl("agent_receipts.jsonl", {
                "timestamp_utc": utc_now(), "evidence_id": row["evidence_id"], "payload": payload,
                "http_status": reply.status, "receipt": reply.receipt, "error": reply.error})
            if kind == ACCEPTED:
                self.store.evidence_result(row["evidence_id"], "accepted", receipt=reply.receipt)
                accepted += 1
            elif kind == RETRY:
                wait = reply.retry_after if reply.retry_after is not None else min(60, 2 ** (row["attempts"] + 1))
                self.store.evidence_result(row["evidence_id"], "pending", error=reply.error, next_try=now() + wait)
                if reply.status == 429:
                    break
            else:
                self.store.evidence_result(row["evidence_id"], "failed", error=f"{kind}: {reply.error}")
            if time.monotonic() - started > budget_seconds:
                break
        return accepted
