"""Frozen decision criteria. Deliberately NOT read from the environment: the spec
forbids runtime settings overriding drift and quality criteria during replay.
Rationale and calibration evidence are in DECISIONS.md."""
from dataclasses import dataclass

SCHEMA_VERSION = "1.0"
SYMBOL = "NVDA"
REASON_CODES = ("INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE")


@dataclass(frozen=True)
class Policy:
    # Data and prediction
    min_history: int = 61            # valid rows needed for the 20-row rolling features and the baseline
    feature_lookback: int = 21       # latest snapshot rows that feed one prediction; any invalid -> INVALID_DATA
    baseline_window: int = 60        # spec baseline: UP share of the last 60 labelled transitions
    prob_floor: float = 0.01         # served probabilities are clipped away from 0 and 1
    prob_ceil: float = 0.99
    # Feature drift: PSI on quintile bins fixed at training time
    drift_window: int = 60
    psi_bins: int = 5
    psi_threshold: float = 0.5
    psi_min_features: int = 2
    min_drift_rows: int = 30         # fewer valid recent rows -> drift check reports INSUFFICIENT_DATA
    # Performance drift on matured labels
    brier_window: int = 40
    brier_margin: float = 0.01
    # Retraining and promotion
    rearm_events: int = 20           # a persisting alert re-requests retraining after this many events
    eval_window: int = 120           # past-only rows for candidate vs incumbent vs baseline
    promotion_margin: float = 0.0
    min_retrain_rows: int = 250      # labelled valid rows needed before a retrain can run


POLICY = Policy()
