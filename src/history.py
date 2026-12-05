"""Row-level validation of received snapshots, canonical hashing, and the data-safety decision.

The spec allows malformed rows (null close, duplicate dates, negative volume,
invalid OHLC) and later repairs. We validate each row, never fabricate values,
and let the latest snapshot be authoritative for the dates it covers.
"""
import hashlib
import json
import math
import re
from datetime import date

import pandas as pd

FIELDS = ("date", "open", "high", "low", "close", "volume")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def canonical_hash(bars):
    """Spec reference: json.dumps(sorted bars, sort_keys, compact, ensure_ascii=False, allow_nan=False).
    Returns None when the snapshot cannot be serialised (allowed only for INVALID_DATA)."""
    try:
        ordered = sorted(bars, key=lambda bar: str(bar.get("date")) if isinstance(bar, dict) else "")
        text = json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, AttributeError):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def row_problem(row):
    if not isinstance(row, dict):
        return "row is not an object"
    missing = [f for f in FIELDS if f not in row]
    if missing:
        return f"missing {missing}"
    if not isinstance(row["date"], str) or not DATE.fullmatch(row["date"]):
        return "date is not YYYY-MM-DD"
    try:
        date.fromisoformat(row["date"])
    except ValueError:
        return "date is not a valid calendar date"
    for field in FIELDS[1:]:
        if not _number(row[field]):
            return f"{field} is not a finite number"
    o, h, l, c, v = (row[f] for f in FIELDS[1:])
    if l <= 0:
        return "low must be positive"
    if l > min(o, c) or h < max(o, c) or h < l:
        return "OHLC outside high/low range"
    if v < 0 or float(v) != int(v):
        return "volume must be a nonnegative integer"
    return None


def inspect(bars, as_of, lookback):
    """Split a snapshot into valid and invalid rows and decide whether it is safe to predict.

    Safe means: the as_of bar is present and valid, it is the latest date, and
    none of the latest `lookback` dates in the snapshot is invalid. Older invalid
    rows are excluded but do not block the prediction.
    """
    if not isinstance(bars, list):
        return {"valid": [], "invalid": [{"date": None, "reason": "bars is not a list"}], "covered": set(),
                "safe": False, "reason": "bars is not a list"}
    invalid, candidates = [], []
    for row in bars:
        problem = row_problem(row)
        if problem:
            invalid.append({"date": row.get("date") if isinstance(row, dict) else None, "reason": problem})
        else:
            candidates.append(row)
    counts = pd.Series([r["date"] for r in candidates]).value_counts() if candidates else pd.Series(dtype=int)
    duplicated = set(counts[counts > 1].index)
    valid = []
    for row in candidates:
        if row["date"] in duplicated:
            invalid.append({"date": row["date"], "reason": "duplicate date"})
        else:
            valid.append({f: row[f] for f in FIELDS})
    valid.sort(key=lambda r: r["date"])
    covered = {r.get("date") for r in bars if isinstance(r, dict) and isinstance(r.get("date"), str)
               and DATE.fullmatch(r["date"])}
    bad_dates = {i["date"] for i in invalid if isinstance(i["date"], str)}
    recent = sorted(covered)[-lookback:]
    if not valid or valid[-1]["date"] != as_of or as_of in bad_dates:
        safe, reason = False, f"as_of bar {as_of} missing or invalid"
    elif bad_dates & set(recent):
        safe, reason = False, f"invalid rows within the latest {lookback} sessions"
    elif any(r["date"] > as_of for r in valid):
        safe, reason = False, "snapshot contains dates after as_of"
    else:
        safe, reason = True, None
    return {"valid": valid, "invalid": invalid, "covered": covered, "safe": safe, "reason": reason}


def frame(rows):
    if not rows:
        return pd.DataFrame(columns=list(FIELDS))
    out = pd.DataFrame(rows, columns=list(FIELDS)).sort_values("date").reset_index(drop=True)
    out[list(FIELDS[1:])] = out[list(FIELDS[1:])].astype(float)
    return out
