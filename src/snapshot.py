"""Write a DVC-tracked NVDA snapshot from the supplied CSV (needs only pandas).

    python src/snapshot.py data/all_stocks_5yr.csv --through 2016-12-30   # snapshot 1 (initial)
    python src/snapshot.py data/all_stocks_5yr.csv                        # snapshot 2 (changed: full history)

Selects NVDA from the multi-ticker file, keeps the six contract columns, does not
re-adjust prices, refuses invalid rows, and prints the SHA-256 of the output.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from history import FIELDS, row_problem  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--through", help="last date to include (YYYY-MM-DD)")
    parser.add_argument("--output", type=Path, default=Path("data/nvda_snapshot.csv"))
    args = parser.parse_args()
    frame = pd.read_csv(args.source)
    if "Name" in frame:
        frame = frame.loc[frame.Name.eq("NVDA")]
    frame = frame.loc[:, list(FIELDS)].sort_values("date").reset_index(drop=True)
    if args.through:
        frame = frame.loc[frame.date <= args.through]
    problems = [(r["date"], row_problem(r)) for r in frame.to_dict(orient="records") if row_problem(r)]
    if problems or frame.date.duplicated().any():
        sys.exit(f"invalid rows, snapshot not written: {problems[:5]}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"{args.output}: {len(frame)} rows {frame.date.iloc[0]}..{frame.date.iloc[-1]} sha256={digest}")


if __name__ == "__main__":
    main()
