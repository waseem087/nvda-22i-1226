"""Runtime configuration read once from the environment."""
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
    # Drift and retraining. Defaults are placeholders until calibrate_drift has
    # been run on the development file; see DECISIONS.md.
    drift_window: int
    psi_threshold: float
    psi_min_features: int
    brier_window: int
    brier_margin: float
    retrain_cooldown: int
    eval_window: int
    promotion_margin: float

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        cfg = cls(
            roll_no=env.get("ROLL_NO", ""),
            data_mode=env.get("DATA_MODE", "offline"),
            evidence_path=Path(env.get("EVIDENCE_PATH", "evidence")),
            dataset_path=Path(env.get("DATASET_PATH", "data/all_stocks_5yr.csv")),
            market_api_url=env.get("MARKET_API_URL", "").rstrip("/"),
            market_api_token=env.get("MARKET_API_TOKEN", ""),
            session_id=env.get("SESSION_ID", ""),
            poll_seconds=float(env.get("POLL_SECONDS", "5")),
            bars_limit=int(env.get("BARS_LIMIT", "750")),
            drift_window=int(env.get("DRIFT_WINDOW", "60")),
            psi_threshold=float(env.get("PSI_THRESHOLD", "0.5")),
            psi_min_features=int(env.get("PSI_MIN_FEATURES", "2")),
            brier_window=int(env.get("BRIER_WINDOW", "40")),
            brier_margin=float(env.get("BRIER_MARGIN", "0.01")),
            retrain_cooldown=int(env.get("RETRAIN_COOLDOWN", "20")),
            eval_window=int(env.get("EVAL_WINDOW", "120")),
            promotion_margin=float(env.get("PROMOTION_MARGIN", "0.0")),
        )
        cfg.check()
        return cfg

    def check(self):
        if self.data_mode not in MODES:
            raise RuntimeError(f"DATA_MODE must be one of {MODES}")
        if self.data_mode == "replay":
            missing = [name for name, value in (
                ("ROLL_NO", self.roll_no), ("MARKET_API_URL", self.market_api_url),
                ("SESSION_ID", self.session_id)) if not value]
            if missing:
                raise RuntimeError(f"Replay mode needs {', '.join(missing)}")
