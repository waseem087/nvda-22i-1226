"""Client for the instructor's central API, shared integration contract v1 (+ v2 agent events).

    GET  {MARKET_API_URL}/v1/session
    GET  {MARKET_API_URL}/v1/bars?limit=N
    POST {MARKET_API_URL}/v1/predictions
    POST {MARKET_API_URL}/v1/agent-events

Every request carries the bearer token. HTTP errors are returned, not raised,
so the caller can log each attempt (status, body, error) exactly as required.
"""
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

ACCEPTED, RETRY, CONFLICT, AUTH, INVALID, TOO_LARGE = "accepted", "retry", "conflict", "auth", "invalid", "too_large"


@dataclass
class Reply:
    status: int | None          # None for transport errors
    body: dict | None
    error: str | None
    retry_after: float | None = None
    server_time: datetime | None = None
    raw: str | None = None              # exact response text, archived for snapshots

    @property
    def ok(self):
        return self.status is not None and 200 <= self.status < 300

    @property
    def receipt(self):
        return self.body if isinstance(self.body, dict) and self.body.get("receipt_id") else None


def classify(reply):
    """Map a POST reply to the action the spec requires."""
    if reply.status in (200, 201) and reply.receipt:
        return ACCEPTED
    if reply.status is None or reply.status in (200, 201, 408, 425, 429) or reply.status >= 500:
        return RETRY            # transport error, missing receipt, rate limit, temporary unavailability
    if reply.status == 409:
        return CONFLICT         # closed/stale event or conflicting duplicate: never blind-retry
    if reply.status in (401, 403):
        return AUTH             # configuration error
    if reply.status == 413:
        return TOO_LARGE
    return INVALID              # 400/422 and anything else: contract error


def _retry_after(value):
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError):
            return None


def _server_time(value):
    try:
        return parsedate_to_datetime(value) if value else None
    except (TypeError, ValueError):
        return None


class CentralClient:
    def __init__(self, base_url, token, client=None, timeout=10.0):
        self.base = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {token}"}
        self.http = client or httpx.Client(timeout=timeout)

    def _request(self, method, path, **kwargs):
        headers = dict(self.headers)
        if "json" in kwargs:
            headers["Content-Type"] = "application/json"
            kwargs["content"] = json.dumps(kwargs.pop("json"), allow_nan=False).encode()
        try:
            response = self.http.request(method, f"{self.base}{path}", headers=headers, **kwargs)
        except httpx.HTTPError as error:
            return Reply(None, None, f"transport: {type(error).__name__}: {error}")
        try:
            body = response.json()
        except ValueError:
            body = None
        error = None
        if response.status_code >= 400:
            if isinstance(body, dict):
                error = f"{body.get('error_code', response.status_code)}: {body.get('message', '')}".strip()
            else:
                error = f"HTTP {response.status_code}: {response.text[:200]}"
        return Reply(response.status_code, body if isinstance(body, dict) else None, error,
                     _retry_after(response.headers.get("retry-after")), _server_time(response.headers.get("date")),
                     response.text)

    def session(self):
        return self._request("GET", "/v1/session")

    def bars(self, limit):
        return self._request("GET", "/v1/bars", params={"limit": limit})

    def post_prediction(self, payload):
        return self._request("POST", "/v1/predictions", json=payload)

    def post_evidence(self, payload):
        return self._request("POST", "/v1/agent-events", json=payload)
