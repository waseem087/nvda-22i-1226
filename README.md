# NVDA Market Intelligence (nvda-22i-1226)

A self-operating service that estimates P(next NVDA close > today's close), submits a prediction or a justified abstention for every replay event, records auditable evidence, detects drift, and retrains behind a quality gate. Rationale and limitations are in [DECISIONS.md](DECISIONS.md); the plan and its evolution are in [PLAN.md](PLAN.md).

## Start

```sh
cp .env.example .env          # set ROLL_NO; secrets stay only in .env (git-ignored)
# put the supplied CSV at data/all_stocks_5yr.csv, then create the DVC snapshot (see Data versioning)
docker compose up --build -d  # Compose project nvda-22i-1226; API on http://localhost:8000
docker compose ps
```

The same command runs both modes. `DATA_MODE=offline` (the default) never contacts the central API. `DATA_MODE=replay`, with `MARKET_API_URL`, `MARKET_API_TOKEN` and `SESSION_ID` set, starts the listener automatically. Replay mode refuses to start, with a clear error, if any of these is missing. If no verified model exists, the API trains one from `DATASET_PATH` at startup.

| Service | URL (localhost only) |
|---|---|
| API: `/health`, `/ready`, `/prediction/latest`, `/agent/status`, `/metrics` | http://localhost:8000 |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana (dashboard "NVDA Market Intelligence") | http://localhost:3000 |
| Alertmanager (routes to Slack via the `SLACK_WEBHOOK_URL` secret) | http://localhost:9093 |

## Test and train

```sh
docker compose exec api make test     # full suite inside the deployment
docker compose exec api make train    # offline: from DATASET_PATH; replay: visible history through the quality gate
```

Without Docker: `pip install -r requirements.txt`, then `make test` and `make train`.

## Rehearse a replay locally

```sh
docker compose exec api make demo     # real processes: mock + API, faults, SIGKILL; writes /tmp/demo-evidence/demo_report.json in the container
```

Or run the development mock as a service: set `DATA_MODE=replay`, `MARKET_API_URL=http://mock:9000`, `MARKET_API_TOKEN=mock-token` and `SESSION_ID=mock-session` in `.env`, then `docker compose --profile mock up -d`. The mock releases an event every `MOCK_AUTO_SECONDS`. It is for development only; graded replay uses the instructor's URL.

## Data versioning (DVC)

The DVC cache is packaged in the repository (`dvc-store/`), so the graders can `dvc pull` without credentials.

```sh
pip install dvc==3.67.1 pandas==2.2.3
dvc init && dvc remote add -d packaged dvc-store
python src/snapshot.py data/all_stocks_5yr.csv --through 2016-12-30     # snapshot 1: initial training data
dvc add data/nvda_snapshot.csv && dvc push
git add data/nvda_snapshot.csv.dvc data/.gitignore .dvc dvc-store && git commit -m "data: snapshot 1"
python src/snapshot.py data/all_stocks_5yr.csv                          # snapshot 2: changed (full history)
dvc add data/nvda_snapshot.csv && dvc push
git add data/nvda_snapshot.csv.dvc dvc-store && git commit -m "data: snapshot 2"
```

To restore a snapshot: `git checkout <commit> -- data/nvda_snapshot.csv.dvc && dvc checkout`. Each manifest's `dvc_revision` is the DVC hash of the data it was trained on.

## Architecture

```
central API (instructor) <-- authenticated GET poll / POST --  agent thread (src/agent.py)
                                                                 |- central.py      contract client, status-code policy
                                                                 |- history.py      row validation, canonical hash, safety
                                                                 |- drift.py        PSI + rolling Brier (policy.py)
                                                                 |- retrain.py      worker: TRAIN -> QUALITY_CHECK -> PROMOTE/REJECT
                                                                 |- registry.py     content-addressed models, atomic swap, rollback
                                                                 |- store.py        SQLite outboxes, valid history, requests
                                                                 '- agent_trace.py  agent_events.jsonl + central evidence
FastAPI (src/api.py) on :8000 -- /metrics --> Prometheus --> Alertmanager --> Slack ; Grafana reads Prometheus
MLflow server <-- runs from offline/warm-up/retrain training ; DVC: data/nvda_snapshot.csv.dvc + dvc-store/
```

Everything the agent writes is on the `model-evidence` volume, mounted at `/evidence`:

| Path | Contents |
|---|---|
| `predictions.jsonl` | One line per prediction POST attempt |
| `agent_events.jsonl` | Every agent action |
| `agent_receipts.jsonl` | Central evidence delivery attempts and receipts |
| `snapshots/<session>/<event>.json` | Raw snapshots, exactly as received |
| `models/` + `model_manifest.json` | Model versions and the active-model manifest |
| `registry.jsonl` | History of model activations |
| `agent.db` | Durable outbox and state |
| `replay_summary.json` | Final settlement and metrics |

Export it into the repository for grading with `docker compose cp api:/evidence/. evidence/runtime/`.

## Limitations

The predictions are probabilities with little expected skill over the baseline, made from daily OHLCV only. They are not investment advice and carry no guarantee of returns. The drift thresholds were calibrated on synthetic shifts. During an outage of the central API the server records MISSED for that event. See DECISIONS.md, section 6.
