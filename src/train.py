"""`make train`.

offline: train from the development CSV (DATASET_PATH) and activate the model.
replay:  train from the currently visible valid history in the agent store and pass the
         candidate through the same frozen quality gate as drift-triggered retraining;
         it is promoted only if the gate passes. Never calls the central API.
"""
import json
import os
import sys
from pathlib import Path

import pipeline


def main():
    mode = os.environ.get("DATA_MODE", "offline").strip().lower()
    evidence = Path(os.environ.get("EVIDENCE_PATH", "evidence"))
    if mode != "replay":
        dataset = Path(os.environ.get("DATASET_PATH", "data/all_stocks_5yr.csv"))
        manifest = pipeline.train(dataset, evidence)
        from agent_trace import Recorder
        from store import Store
        store = Store(evidence)
        Recorder(store, os.environ.get("ROLL_NO", ""), None).record(
            "TRAIN", "COMPLETED", None, manifest["model_version"], {
                "trigger": "make train (offline)", "source": str(dataset), "method": manifest["method"],
                "trained_through": manifest["trained_through"], "data_version": manifest["dataset_sha256"],
                "dvc_revision": manifest["dvc_revision"], "mlflow_run_id": manifest["mlflow_run_id"]})
        store.close()
        print(json.dumps(manifest, indent=2))
        return 0
    from agent_trace import Recorder
    from history import frame
    from policy import POLICY
    from retrain import Retrainer
    from store import Store
    store = Store(evidence)
    history = frame(store.history())
    if len(history) - 1 < POLICY.min_retrain_rows:
        print(f"only {len(history)} valid rows visible; need {POLICY.min_retrain_rows + 1}", file=sys.stderr)
        return 1
    # Local trace only: evidence delivery is the running agent's job, and this must not touch the central API.
    recorder = Recorder(store, os.environ.get("ROLL_NO", ""), os.environ.get("SESSION_ID") or None)
    event_id = store.get("last_event_id")
    request_id = store.add_retrain_request(event_id, None, "make train", "running")
    outcome = Retrainer(store, recorder, POLICY, evidence).run(
        {"id": request_id, "trigger_evidence_id": None}, history, event_id)
    print(json.dumps({"outcome": outcome, "rows": len(history), "through": history.date.iloc[-1]}))
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
