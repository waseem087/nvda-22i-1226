"""Runtime configuration from the environment: identity, connection and paths only.
Decision criteria are frozen in policy.py and cannot be changed through the environment."""
import os
from dataclasses import dataclass
from pathlib import Path

MODES = ("offline", "replay")


@dataclass(frozen=True)
class Config:
    roll_no: str
    data_mode: str
    evidence_path: Path
    dataset_path: Path
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: float
    bars_limit: int

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        try:
            poll = float(env.get("POLL_SECONDS", "5") or "5")
            limit = int(env.get("BARS_LIMIT", "750") or "750")
        except ValueError as error:
            raise RuntimeError(f"POLL_SECONDS and BARS_LIMIT must be numbers: {error}") from error
        cfg = cls(
            roll_no=env.get("ROLL_NO", "").strip(),
            data_mode=env.get("DATA_MODE", "offline").strip().lower(),
            evidence_path=Path(env.get("EVIDENCE_PATH", "evidence")),
            dataset_path=Path(env.get("DATASET_PATH", "data/all_stocks_5yr.csv")),
            market_api_url=env.get("MARKET_API_URL", "").strip().rstrip("/"),
            market_api_token=env.get("MARKET_API_TOKEN", "").strip(),
            session_id=env.get("SESSION_ID", "").strip(),
            poll_seconds=poll,
            bars_limit=limit,
        )
        cfg.check()
        return cfg

    def check(self):
        if self.data_mode not in MODES:
            raise RuntimeError(f"DATA_MODE must be one of {MODES}, got {self.data_mode!r}")
        if self.poll_seconds <= 0:
            raise RuntimeError("POLL_SECONDS must be positive")
        if not 1 <= self.bars_limit <= 1500:
            raise RuntimeError("BARS_LIMIT must be between 1 and 1500")
        if self.data_mode == "replay":
            missing = [name for name, value in (
                ("ROLL_NO", self.roll_no), ("MARKET_API_URL", self.market_api_url),
                ("MARKET_API_TOKEN", self.market_api_token), ("SESSION_ID", self.session_id)) if not value]
            if missing:
                raise RuntimeError(f"Replay mode refused to start: missing {', '.join(missing)} in .env")
            if self.market_api_url.endswith("/v1"):
                raise RuntimeError("MARKET_API_URL must be the base URL without /v1")
