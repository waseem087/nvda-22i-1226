"""`make train`: train from the development CSV into the evidence directory."""
import json
import os
from pathlib import Path

import pipeline


def main():
    dataset = Path(os.environ.get("DATASET_PATH", "data/all_stocks_5yr.csv"))
    evidence = Path(os.environ.get("EVIDENCE_PATH", "evidence"))
    print(json.dumps(pipeline.train(dataset, evidence), indent=2))


if __name__ == "__main__":
    main()
