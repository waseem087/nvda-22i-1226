"""End-to-end replay against the local mock, with injected faults and a hard kill.

    python demo_replay.py --evidence demo-evidence                 # synthetic bars with a regime shift
    python demo_replay.py --dataset data/all_stocks_5yr.csv --start 1000 --steps 200

Runs the mock and the API as separate processes, advances the replay one bar at
a time, injects 503s, a corrupt bar and a SIGKILL of the API, then checks that
every event was accepted exactly once. Writes demo_report.json to the evidence dir.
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
from mock_server import synthetic_bars

HERE = Path(__file__).resolve().parent


def wait_for(check, timeout=60, every=0.1, what="condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            value = check()
            if value:
                return value
        except httpx.HTTPError:
            pass
        time.sleep(every)
    raise TimeoutError(f"timed out waiting for {what}")


def start(args, env, log):
    return subprocess.Popen([sys.executable, "-m", "uvicorn", *args], cwd=HERE, env=env,
                            stdout=log, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--evidence", type=Path, default=Path("demo-evidence"))
    parser.add_argument("--start", type=int, default=700)
    parser.add_argument("--steps", type=int, default=195)
    parser.add_argument("--mock-port", type=int, default=9100)
    parser.add_argument("--api-port", type=int, default=8100)
    args = parser.parse_args()

    bars = pipeline.read_csv(args.dataset) if args.dataset else synthetic_bars(rows=900, shift_at=780)
    steps = min(args.steps, len(bars) - 1 - args.start)
    evidence = args.evidence.resolve()
    shutil.rmtree(evidence, ignore_errors=True)
    work = Path(tempfile.mkdtemp())
    bars.iloc[:args.start].to_csv(work / "train.csv", index=False)
    bars.to_csv(work / "replay.csv", index=False)
    manifest = pipeline.train(work / "train.csv", evidence)
    print(f"trained {manifest['model_version']} ({manifest['method']}) through {manifest['trained_through']}")

    base_env = {k: v for k, v in os.environ.items() if not k.startswith(("MLFLOW_TRACKING", "DATA_MODE"))}
    token = "demo-token"
    mock_env = {**base_env, "MOCK_DATASET": str(work / "replay.csv"), "MOCK_START": str(args.start),
                "SESSION_ID": "demo", "MARKET_API_TOKEN": token, "MOCK_STEP_SECONDS": "0"}
    api_env = {**base_env, "DATA_MODE": "replay", "ROLL_NO": "demo-roll", "SESSION_ID": "demo",
               "MARKET_API_URL": f"http://127.0.0.1:{args.mock_port}", "MARKET_API_TOKEN": token,
               "EVIDENCE_PATH": str(evidence), "POLL_SECONDS": "0.2", "LOG_LEVEL": "WARNING"}
    log = open(evidence / "demo_processes.log", "w")
    mock = start(["mock_server:app", "--port", str(args.mock_port), "--log-level", "warning"], mock_env, log)
    api = start(["api:app", "--port", str(args.api_port), "--log-level", "warning"], api_env, log)
    mock_url, api_url = f"http://127.0.0.1:{args.mock_port}", f"http://127.0.0.1:{args.api_port}"
    report = {"model_at_start": manifest["model_version"], "steps": steps + 1, "faults": []}
    try:
        wait_for(lambda: httpx.get(f"{api_url}/ready").status_code == 200, what="api ready")
        kill_at, fail_at, corrupt_at = steps // 2, steps // 4, steps // 3
        for step in range(steps + 1):
            cursor = args.start + step
            event = f"demo-{cursor:05d}"
            if step == fail_at:
                httpx.post(f"{mock_url}/admin/faults", params={"fail_next": 3})
                report["faults"].append({"step": step, "event": event, "fault": "three 503 responses"})
            if step == corrupt_at:
                httpx.post(f"{mock_url}/admin/faults", params={"corrupt_next": 1})
                report["faults"].append({"step": step, "event": event, "fault": "corrupt newest bar"})
            wait_for(lambda: httpx.get(f"{api_url}/prediction/latest").json().get("event_id") == event,
                     timeout=120, what=f"decision for {event}")
            if step == kill_at:
                api.send_signal(signal.SIGKILL)
                api.wait()
                httpx.post(f"{mock_url}/admin/advance")
                report["faults"].append({"step": step, "event": event, "fault": "SIGKILL api, advance, restart"})
                api = start(["api:app", "--port", str(args.api_port), "--log-level", "warning"], api_env, log)
                wait_for(lambda: httpx.get(f"{api_url}/health").status_code == 200, what="api restart")
                continue
            if step < steps:
                httpx.post(f"{mock_url}/admin/advance")
        wait_for(lambda: httpx.get(f"{api_url}/agent/status").json()["pending_submissions"] == 0,
                 timeout=120, what="outbox to drain")
        server = httpx.get(f"{mock_url}/admin/state").json()
        status = httpx.get(f"{api_url}/agent/status").json()
        metrics = httpx.get(f"{api_url}/metrics").text
    finally:
        for process in (api, mock):
            process.terminate()
        for process in (api, mock):
            process.wait(timeout=10)
        log.close()

    from store import Store
    store = Store(evidence)
    decisions = store.db.execute("SELECT status, delivery, COUNT(*) n FROM decisions GROUP BY 1, 2").fetchall()
    retrains = [dict(r) for r in store.db.execute(
        "SELECT as_of, outcome, reason, incumbent, candidate, detail FROM retrains ORDER BY id").fetchall()]
    events = store.db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
    store.close()
    report.update({
        "mock_accepted": server["accepted"], "mock_duplicate_keys": server["duplicates"],
        "events_decided": events,
        "decisions": [dict(r) for r in decisions],
        "retrains": [{**r, "detail": json.loads(r["detail"])} for r in retrains],
        "final_status": status,
        "metrics": [line for line in metrics.splitlines() if line.startswith("nvda_") and "_bucket" not in line],
        "exactly_once": server["accepted"] == events == steps + 1,
    })
    (evidence / "demo_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("steps", "events_decided", "mock_accepted", "mock_duplicate_keys",
                                             "exactly_once", "decisions")}, indent=2))
    print("retrains:", [(r["as_of"], r["outcome"], r["reason"]) for r in report["retrains"]])
    return 0 if report["exactly_once"] else 1


if __name__ == "__main__":
    sys.exit(main())
