"""Offline NVDA training with chronological evaluation, plus the retrain challenge."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import drift
import lineage
import registry

FIELDS = ["date", "open", "high", "low", "close", "volume"]
MIN_HISTORY = 61
BASELINE_WINDOW = 60
CANDIDATES = ("logistic", "forest")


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


def baseline_series(y):
    """At row t, the UP share of the last 60 transitions known at t's close."""
    return y.shift(1).rolling(BASELINE_WINDOW, min_periods=1).mean().clip(.05, .95)


def estimator(method):
    if method == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1))
    if method == "forest":
        return RandomForestClassifier(n_estimators=200, max_depth=3, min_samples_leaf=50,
                                      random_state=0, n_jobs=1)
    raise ValueError(method)


def fit(x, y, method="logistic"):
    usable = x.notna().all(axis=1) & y.notna()
    return estimator(method).fit(x[usable], y[usable])


def _scores(model, x, fallback):
    """Model probabilities; rows with incomplete features fall back to the baseline."""
    out = pd.Series(fallback, index=x.index, dtype=float).copy()
    usable = x.notna().all(axis=1)
    if usable.any():
        out[usable] = model.predict_proba(x[usable])[:, 1]
    return out


def evaluate(bars):
    x, y = features(bars), labels(bars)
    start = max(MIN_HISTORY, int(len(bars) * 0.75))
    if start >= len(bars) - 1:
        raise ValueError("Insufficient out-of-sample history")
    selection_start = max(MIN_HISTORY, int(len(bars) * 0.60))
    if selection_start >= start:
        raise ValueError("Insufficient model selection history")
    causal_baseline = baseline_series(y)
    selection = slice(selection_start, start)
    selection_scores = {"baseline": brier_score_loss(y.iloc[selection], causal_baseline.iloc[selection])}
    for method in CANDIDATES:
        trial = fit(x.iloc[:selection_start], y.iloc[:selection_start], method)
        selection_scores[method] = brier_score_loss(
            y.iloc[selection], _scores(trial, x.iloc[selection], causal_baseline.iloc[selection]))
    method = min(selection_scores, key=lambda name: (selection_scores[name], name != "baseline"))
    actual = y.iloc[start:-1]
    held = {"baseline": causal_baseline.iloc[start:-1]}
    for name in CANDIDATES:
        held[name] = _scores(fit(x.iloc[:start], y.iloc[:start], name), x.iloc[start:-1], held["baseline"])
    served = held[method]
    metrics = {
        "selection_baseline_brier": selection_scores["baseline"],
        "selection_logistic_brier": selection_scores["logistic"],
        "selection_forest_brier": selection_scores["forest"],
        "rows": len(bars), "holdout_count": len(actual),
        "holdout_start": str(bars.date.iloc[start]),
        "holdout_end": str(bars.date.iloc[-2]),
        "baseline_brier": brier_score_loss(actual, held["baseline"]),
        "logistic_brier": brier_score_loss(actual, held["logistic"]),
        "forest_brier": brier_score_loss(actual, held["forest"]),
        "selected_holdout_brier": brier_score_loss(actual, served),
        "selected_holdout_accuracy": accuracy_score(actual, served > .5),
        "selected_holdout_balanced_accuracy": balanced_accuracy_score(actual, served > .5),
    }
    return method, metrics


def build_model(bars, method):
    x, y = features(bars), labels(bars)
    return {"method": method,
            "estimator": None if method == "baseline" else fit(x, y, method),
            "profile": drift.reference_profile(x),
            "trained_through": str(bars.date.iloc[-1])}


def predict(model, bars):
    if model["method"] == "baseline":
        return baseline_probability(bars)
    return float(model["estimator"].predict_proba(features(bars).tail(1))[0, 1])


def baseline_probability(bars):
    return float(labels(bars).dropna().tail(BASELINE_WINDOW).mean().clip(.05, .95))


def predict_series(model, bars):
    """Causal probability for every row, as the model would have served it."""
    y = labels(bars)
    base = baseline_series(y)
    if model["method"] == "baseline":
        return base
    return _scores(model["estimator"], features(bars), base)


def challenge(bars, incumbent, eval_window, margin):
    """Train a candidate on data before the window and compare on the window.

    Promotion requires: candidate Brier < incumbent Brier - margin, and
    candidate Brier <= baseline Brier, all on the same past-only rows.
    The incumbent may have been fitted on part of the window, which biases the
    comparison toward keeping it; that is the conservative direction.
    """
    n = len(bars)
    cut = n - 1 - eval_window
    if cut < MIN_HISTORY * 2:
        raise ValueError("Not enough history to challenge the incumbent")
    method, inner = evaluate(bars.iloc[:cut].reset_index(drop=True))
    early = build_model(bars.iloc[:cut].reset_index(drop=True), method)
    y = labels(bars)
    window = slice(cut, n - 1)
    actual = y.iloc[window]
    scores = {
        "candidate": brier_score_loss(actual, predict_series(early, bars).iloc[window]),
        "incumbent": brier_score_loss(actual, predict_series(incumbent, bars).iloc[window]),
        "baseline": brier_score_loss(actual, baseline_series(y).iloc[window]),
    }
    promote = scores["candidate"] < scores["incumbent"] - margin and scores["candidate"] <= scores["baseline"]
    detail = {"candidate_method": method, "incumbent_method": incumbent["method"],
              "candidate_trained_through": str(bars.date.iloc[cut - 1]),
              "window_start": str(bars.date.iloc[cut]), "window_end": str(bars.date.iloc[n - 2]),
              "window_rows": len(actual), "margin": margin,
              **{f"{k}_brier": round(v, 6) for k, v in scores.items()},
              "inner_selection": {k: round(v, 6) for k, v in inner.items() if k.startswith("selection_")}}
    return promote, method, detail


def train(path, out):
    """Offline training from the development CSV."""
    bars = read_csv(path)
    return train_frame(bars, out, source=str(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       dvc_revision=lineage.dvc_revision(path), reason="offline training")


def train_frame(bars, out, source, source_sha256=None, dvc_revision=None, reason="training"):
    """Select, fit and activate a model on validated bars; writes the normalized data and manifest."""
    bars = validate(bars)
    method, metrics = evaluate(bars)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = bars.to_csv(index=False).encode()
    (out / "nvda.normalized.csv").write_bytes(data)
    with lineage.run(reason.replace(" ", "-")) as tracked:
        tracked.params({"method": method, "candidates": ",".join(CANDIDATES), "source": source,
                        "trained_through": str(bars.date.iloc[-1]), "rows": len(bars),
                        "dataset_sha256": hashlib.sha256(data).hexdigest(), "dvc_revision": dvc_revision})
        tracked.metrics({k: v for k, v in metrics.items() if isinstance(v, float)})
        manifest = registry.save_model(out, build_model(bars, method), {
            "trained_through": str(bars.date.iloc[-1]),
            "dataset_sha256": hashlib.sha256(data).hexdigest(),
            "source_sha256": source_sha256, "source": source,
            "dvc_revision": dvc_revision, "mlflow_run_id": tracked.run_id,
            "method": method, "metrics": metrics, "promoted_reason": reason,
        })
        tracked.artifact(out / registry.MANIFEST)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", default=Path("evidence"), type=Path)
    args = parser.parse_args()
    print(json.dumps(train(args.dataset, args.output), indent=2))
