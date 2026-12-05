"""Offline NVDA training with chronological evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FIELDS = ["date", "open", "high", "low", "close", "volume"]
MIN_HISTORY = 61


def validate(frame):
    frame = frame.loc[:, FIELDS].copy()
    dates = frame.date.astype(str)
    if not dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Dates must use YYYY-MM-DD")
    pd.to_datetime(dates, format="%Y-%m-%d", errors="raise")
    if frame.empty or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("Expected nonempty bars with unique chronological dates")
    frame[FIELDS[1:]] = frame[FIELDS[1:]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame[FIELDS[1:]].to_numpy()).all():
        raise ValueError("Nonfinite OHLCV")
    if ((frame.low <= 0) | (frame.low > frame[["open", "close"]].min(axis=1))
            | (frame.high < frame[["open", "close"]].max(axis=1))).any():
        raise ValueError("Invalid OHLC range")
    if ((frame.volume < 0) | (frame.volume % 1 != 0)).any():
        raise ValueError("Volume must be a nonnegative integer")
    return frame.reset_index(drop=True)


def read_csv(path):
    frame = pd.read_csv(path)
    if "Name" in frame:
        frame = frame.loc[frame.Name.eq("NVDA")]
    return validate(frame)


def features(bars):
    returns = bars.close.pct_change()
    return pd.DataFrame({
        "return_1": returns,
        "return_5": bars.close.pct_change(5),
        "volatility_10": returns.rolling(10).std(),
        "range": (bars.high - bars.low) / bars.close,
        "intraday": bars.close / bars.open - 1,
        "relative_volume": (bars.volume + 1) / (bars.volume.rolling(20).mean() + 1) - 1,
    })


def labels(bars):
    following = bars.close.shift(-1)
    return following.gt(bars.close).astype(float).where(following.notna())


def fit(x, y):
    usable = x.notna().all(axis=1) & y.notna()
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1)).fit(x[usable], y[usable])


def evaluate(bars):
    x, y = features(bars), labels(bars)
    start = max(MIN_HISTORY, int(len(bars) * 0.75))
    if start >= len(bars) - 1:
        raise ValueError("Insufficient out-of-sample history")
    selection_start = max(MIN_HISTORY, int(len(bars) * 0.60))
    if selection_start >= start:
        raise ValueError("Insufficient model selection history")
    causal_baseline = y.shift(1).rolling(60, min_periods=1).mean().clip(.05, .95)
    trial = fit(x.iloc[:selection_start], y.iloc[:selection_start])
    selection = slice(selection_start, start)
    logistic_selection = brier_score_loss(y.iloc[selection], trial.predict_proba(x.iloc[selection])[:, 1])
    baseline_selection = brier_score_loss(y.iloc[selection], causal_baseline.iloc[selection])
    method = "logistic" if logistic_selection < baseline_selection else "baseline"
    model = fit(x.iloc[:start], y.iloc[:start])
    actual = y.iloc[start:-1]
    baseline = y.shift(1).rolling(60, min_periods=1).mean().clip(.05, .95).iloc[start:-1]
    candidate = model.predict_proba(x.iloc[start:-1])[:, 1]
    baseline_loss = brier_score_loss(actual, baseline)
    candidate_loss = brier_score_loss(actual, candidate)
    served = candidate if method == "logistic" else baseline
    return method, {
        "selection_logistic_brier": logistic_selection,
        "selection_baseline_brier": baseline_selection,
        "rows": len(bars), "holdout_count": len(actual),
        "holdout_start": str(bars.date.iloc[start]),
        "holdout_end": str(bars.date.iloc[-2]),
        "baseline_brier": baseline_loss, "logistic_brier": candidate_loss,
        "selected_holdout_brier": brier_score_loss(actual, served),
        "selected_holdout_accuracy": accuracy_score(actual, served > .5),
        "selected_holdout_balanced_accuracy": balanced_accuracy_score(actual, served > .5),
    }


def train(path, out):
    bars = read_csv(path)
    method, metrics = evaluate(bars)
    out.mkdir(parents=True, exist_ok=True)
    data = bars.to_csv(index=False).encode()
    (out / "nvda.normalized.csv").write_bytes(data)
    model_path = out / "model.joblib"
    joblib.dump({"method": method, "estimator": fit(features(bars), labels(bars)) if method == "logistic" else None}, model_path)
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    manifest = {
        "model_path": model_path.name, "model_version": f"nvda-{digest[:12]}",
        "model_sha256": digest, "trained_through": str(bars.date.iloc[-1]),
        "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dvc_revision": None, "mlflow_run_id": None,
        "method": method, "metrics": metrics,
    }
    (out / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def predict(model, bars):
    if model["method"] == "baseline":
        return float(labels(bars).dropna().tail(60).mean().clip(.05, .95))
    return float(model["estimator"].predict_proba(features(bars).tail(1))[0, 1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", default=Path("evidence"), type=Path)
    args = parser.parse_args()
    print(json.dumps(train(args.dataset, args.output), indent=2))
