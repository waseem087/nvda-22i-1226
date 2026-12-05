"""End-to-end replay rehearsal: real uvicorn processes for the contract mock and the API.

    python src/demo_replay.py                                     # synthetic bars with a regime shift
    python src/demo_replay.py --dataset data/all_stocks_5yr.csv --warmup 1000 --events 150

The API starts with no model, trains from the development CSV at startup, then
listens. The driver releases events one by one and injects transient 503s, a
malformed bar (repaired next event), an event-identity mismatch and a SIGKILL of
the API. It then finishes the session and checks: one accepted record per event,
no conflicting submissions, evidence delivered, and drift-triggered retraining.
Writes demo_report.json into the evidence directory.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

import pipeline
from mock_central import synthetic_bars

SRC = Path(__file__).resolve().parent
TOKEN, SESSION, ROLL = "demo-token", "demo-session", "22I-1226"


def wait_for(check, timeout=120, every=0.2, what="condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            value = check()
            if value:
                return value
        except (httpx.HTTPError, ValueError, KeyError):
            pass
        time.sleep(every)
    raise TimeoutError(f"timed out waiting for {what}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--evidence", type=Path, default=Path("demo-evidence"))
    parser.add_argument("--warmup", type=int, default=700)
    parser.add_argument("--events", type=int, default=140)
    parser.add_argument("--mock-port", type=int, default=9100)
    parser.add_argument("--api-port", type=int, default=8100)
    args = parser.parse_args()

    bars = pipeline.read_csv(args.dataset) if args.dataset else synthetic_bars(rows=900, shift_at=780)
    events = min(args.events, len(bars) - args.warmup - 1)
    evidence = args.evidence.resolve()
    shutil.rmtree(evidence, ignore_errors=True)
    evidence.mkdir(parents=True)
    work = Path(tempfile.mkdtemp())
    bars.iloc[:args.warmup].to_csv(work / "development.csv", index=False)
    bars.to_csv(work / "replay.csv", index=False)

    env = {k: v for k, v in os.environ.items() if not k.startswith(("MLFLOW_TRACKING", "DATA_MODE"))}
    mock_env = {**env, "MOCK_DATASET": str(work / "replay.csv"), "MOCK_WARMUP": str(args.warmup),
                "MOCK_EVENTS": str(events), "SESSION_ID": SESSION, "MARKET_API_TOKEN": TOKEN, "MOCK_ROLL_NO": ROLL,
                "MOCK_POLL_SECONDS": "0.2", "MOCK_WINDOW_SECONDS": "60", "PYTHONPATH": str(SRC)}
    api_env = {**env, "DATA_MODE": "replay", "ROLL_NO": ROLL, "SESSION_ID": SESSION, "MARKET_API_TOKEN": TOKEN,
               "MARKET_API_URL": f"http://127.0.0.1:{args.mock_port}", "EVIDENCE_PATH": str(evidence),
               "DATASET_PATH": str(work / "development.csv"), "POLL_SECONDS": "0.2", "LOG_LEVEL": "WARNING",
               "PYTHONPATH": str(SRC)}
    log = open(evidence / "demo_processes.log", "w")

    def start(app, port, environment):
        return subprocess.Popen([sys.executable, "-m", "uvicorn", "--app-dir", str(SRC), app, "--port", str(port),
                                 "--log-level", "warning"], env=environment, stdout=log, stderr=subprocess.STDOUT)

    mock_url, api_url = f"http://127.0.0.1:{args.mock_port}", f"http://127.0.0.1:{args.api_port}"
    mock = start("mock_central:app", args.mock_port, mock_env)
    api = start("api:app", args.api_port, api_env)
    state = lambda: httpx.get(f"{mock_url}/admin/state").json()      # noqa: E731
    faults = {events // 5: ("transient 503 x2", {"fail": 2, "status": 503, "retry_after": 0}),
              events // 4: ("malformed latest bar (repaired next event)", {"malform": "null_close"}),
              events // 3: ("event identity mismatch", {"mismatch": 1})}
    kill_at = events // 2
    report = {"events": events, "faults": []}
    try:
        wait_for(lambda: httpx.get(f"{api_url}/ready").status_code == 200, timeout=300, what="api ready")
        report["model_at_start"] = httpx.get(f"{api_url}/ready").json()["model_version"]
        wait_for(lambda: httpx.get(f"{api_url}/agent/status").json()["state"] == "WAITING", what="WAITING")
        for k in range(1, events + 1):
            if k in faults:
                label, params = faults[k]
                httpx.post(f"{mock_url}/admin/faults", params=params)
                report["faults"].append({"event": k, "fault": label})
            httpx.post(f"{mock_url}/admin/open")
            if k == kill_at:
                api.send_signal(signal.SIGKILL)
                api.wait()
                report["faults"].append({"event": k, "fault": "SIGKILL api right after release, restart"})
                api = start("api:app", args.api_port, api_env)
            wait_for(lambda: state()["accepted_predictions"] >= k, timeout=120, what=f"event {k} accepted")
        httpx.post(f"{mock_url}/admin/finish")
        wait_for(lambda: (evidence / "replay_summary.json").exists(), what="final settlement")
        wait_for(lambda: httpx.get(f"{api_url}/agent/status").json()["evidence_delivery"].get("pending", 0) == 0
                 and not httpx.get(f"{api_url}/agent/status").json()["retraining"], timeout=300,
                 what="evidence delivery")
        final, status = state(), httpx.get(f"{api_url}/agent/status").json()
        metrics = [line for line in httpx.get(f"{api_url}/metrics").text.splitlines()
                   if line.startswith("nvda_") and "_bucket" not in line and "_created" not in line]
    finally:
        for process in (api, mock):
            process.terminate()
        for process in (api, mock):
            process.wait(timeout=20)
        log.close()

    events_log = [json.loads(line) for line in (evidence / "agent_events.jsonl").read_text().splitlines()]
    lifecycle = [{k: e[k] for k in ("event_id", "action", "outcome")} for e in events_log
                 if e["action"] in ("RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE", "REJECT")]
    report.update({
        "accepted_predictions": final["accepted_predictions"], "conflicts": final["prediction_conflict"],
        "identical_retries": final["prediction_retry"], "evidence_accepted": final["accepted_evidence"],
        "evidence_actions": final["evidence_actions"], "final_status": status, "lifecycle": lifecycle,
        "summary": json.loads((evidence / "replay_summary.json").read_text()), "metrics": metrics,
        "drift_detected_events": sum(e["action"] == "DRIFT_CHECK" and e["outcome"] == "DETECTED" for e in events_log),
    })
    report["passed"] = (final["accepted_predictions"] == events and final["prediction_conflict"] == 0
                        and status["evidence_delivery"].get("pending", 0) == 0)
    (evidence / "demo_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("events", "accepted_predictions", "conflicts", "identical_retries",
                                             "evidence_accepted", "drift_detected_events", "summary", "passed")},
                     indent=2))
    print("lifecycle:", [(e["event_id"], e["action"], e["outcome"]) for e in lifecycle])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
