"""Client for the instructor's replay API.

ASSUMED CONTRACT: the real endpoint shapes were not available when this was
written. Everything that depends on them is in this file and in mock_server.py,
so adapting to the real API should only touch these two files.

    GET  {url}/sessions/{session}/bars?limit=N
         -> {"event_id": str, "bars": [{date, open, high, low, close, volume}, ...],
             "done": bool}
    POST {url}/sessions/{session}/predictions
         headers: Authorization: Bearer <token>, Idempotency-Key: <key>
         body:    payload built by agent.build_payload
         -> {"receipt_id": str}   (same key -> same receipt)
"""
import httpx


class SubmitError(Exception):
    def __init__(self, message, retryable):
        super().__init__(message)
        self.retryable = retryable


class MarketClient:
    def __init__(self, base_url, token, session_id, limit, client=None, timeout=10.0):
        self.base = f"{base_url}/sessions/{session_id}"
        self.limit = limit
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.http = client or httpx.Client(timeout=timeout)
        self.headers = headers

    def latest(self):
        response = self.http.get(f"{self.base}/bars", params={"limit": self.limit}, headers=self.headers)
        if response.status_code == 410:
            return {"done": True, "event_id": None, "bars": []}
        response.raise_for_status()
        body = response.json()
        body.setdefault("done", False)
        return body

    def submit(self, payload, key):
        try:
            response = self.http.post(f"{self.base}/predictions", json=payload,
                                      headers={**self.headers, "Idempotency-Key": key})
        except httpx.HTTPError as error:
            raise SubmitError(f"transport: {error}", retryable=True) from error
        if response.status_code in (200, 201) or response.status_code == 409:
            try:
                receipt = response.json().get("receipt_id")
            except ValueError:
                receipt = None
            if receipt:
                return receipt
            if response.status_code == 409:
                raise SubmitError("409 without receipt", retryable=False)
            raise SubmitError("accepted without receipt", retryable=True)
        retryable = response.status_code in (408, 425, 429) or response.status_code >= 500
        raise SubmitError(f"HTTP {response.status_code}: {response.text[:200]}", retryable=retryable)
