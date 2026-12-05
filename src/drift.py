"""Feature and performance drift checks, plus a false-alarm calibration CLI.

Feature drift: PSI against quintile bins fixed at training time, and a two-sample
KS test against a stored reference sample (reported, not used for the alarm,
because KS p-values on 60 autocorrelated points over-alarm).
Performance drift: rolling Brier of served predictions on matured labels
compared with the causal baseline over the same rows.
"""
import argparse
import json

import numpy as np
from scipy.stats import ks_2samp

from policy import POLICY

BINS = POLICY.psi_bins
SAMPLE = 250
EPS = 1e-4


def reference_profile(x):
    profile = {}
    for column in x:
        values = x[column].dropna().to_numpy()
        edges = np.unique(np.quantile(values, np.linspace(0, 1, BINS + 1)[1:-1]))
        counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
        profile[column] = {"edges": edges.tolist(), "expected": (counts / counts.sum()).tolist(),
                           "sample": values[-SAMPLE:].tolist()}
    return profile


def psi(spec, values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 0.0
    edges = np.asarray(spec["edges"])
    expected = np.clip(np.asarray(spec["expected"]), EPS, None)
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    actual = np.clip(counts / counts.sum(), EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def feature_drift(profile, recent, threshold, min_features):
    scores, ks = {}, {}
    for column, spec in profile.items():
        values = recent[column].dropna().to_numpy()
        scores[column] = round(psi(spec, values), 4)
        if len(values) >= 10 and len(spec["sample"]) >= 10:
            ks[column] = round(float(ks_2samp(values, spec["sample"]).pvalue), 4)
    flagged = sorted(c for c, s in scores.items() if s > threshold)
    return len(flagged) >= min_features, {"psi": scores, "ks_pvalue": ks, "psi_flagged": flagged}


def performance_drift(matured, window, margin):
    rows = matured[-window:]
    if len(rows) < window:
        return False, {"matured": len(rows)}
    outcome = np.array([r["outcome"] for r in rows])
    model = float(np.mean((np.array([r["p_up"] for r in rows]) - outcome) ** 2))
    baseline = float(np.mean((np.array([r["baseline_p"] for r in rows]) - outcome) ** 2))
    return model - baseline > margin, {"matured": len(rows), "rolling_brier": round(model, 5),
                                       "rolling_baseline_brier": round(baseline, 5)}


def check(profile, recent_features, matured, policy):
    """Returns (status, details); status is DETECTED, NOT_DETECTED or INSUFFICIENT_DATA."""
    recent = recent_features.dropna()
    details = {"window": policy.drift_window, "rows": int(len(recent)), "statistic": "PSI",
               "threshold": policy.psi_threshold, "min_features": policy.psi_min_features,
               "brier_window": policy.brier_window, "brier_margin": policy.brier_margin}
    feature_flag = False
    if profile and len(recent) >= policy.min_drift_rows:
        feature_flag, feature_detail = feature_drift(profile, recent, policy.psi_threshold, policy.psi_min_features)
        details.update(feature_detail, max_psi=max(feature_detail["psi"].values()))
    perf_flag, perf_detail = performance_drift(matured, policy.brier_window, policy.brier_margin)
    details.update(perf_detail)
    reasons = [name for name, flag in (("feature", feature_flag), ("performance", perf_flag)) if flag]
    details["reasons"] = reasons
    if reasons:
        return "DETECTED", details
    if not profile or len(recent) < policy.min_drift_rows:
        return "INSUFFICIENT_DATA", details
    return "NOT_DETECTED", details


def false_alarm_rates(x, reference_rows, window, thresholds, min_features, step=5):
    """Share of windows after the reference period that would alarm at each PSI threshold."""
    profile = reference_profile(x.iloc[:reference_rows])
    windows = [x.iloc[end - window:end] for end in range(reference_rows + window, len(x) + 1, step)]
    rates = {}
    for threshold in thresholds:
        alarms = sum(feature_drift(profile, w, threshold, min_features)[0] for w in windows)
        rates[threshold] = round(alarms / max(len(windows), 1), 4)
    return {"windows": len(windows), "window": window, "min_features": min_features, "alarm_rate": rates}


if __name__ == "__main__":
    from pipeline import features, read_csv
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Measure PSI alarm rates on historical data")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--min-features", type=int, default=2)
    args = parser.parse_args()
    x = features(read_csv(args.dataset))
    report = false_alarm_rates(x, int(len(x) * 0.6), args.window, [0.25, 0.5, 0.75, 1.0], args.min_features)
    print(json.dumps(report, indent=2))
