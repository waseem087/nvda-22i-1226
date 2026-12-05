# NVDA Market Intelligence

Estimates P(next close > today's close) for NVDA, submits unattended during the instructor replay, monitors drift, and retrains with a promote-or-reject gate. Design choices and their evidence are in [DECISIONS.md](DECISIONS.md); the original plan and how it changed are in [PLAN.md](PLAN.md).

## Layout

| File | Role |
|---|---|
| `pipeline.py` | Validation, features, labels, chronological selection (baseline / logistic / forest), training, retrain challenge |
| `agent.py` | Replay loop: poll, validate, decide, write ahead, submit, mature outcomes, drift check, retrain |
| `store.py` | SQLite outbox and `events.jsonl` evidence log on the evidence volume |
| `registry.py` | Content-addressed model files and atomic manifest swap |
| `drift.py` | PSI/KS feature drift, rolling Brier, alarm-rate calibration CLI |
| `market.py` | Instructor API client (**assumed contract**, documented in the file) |
| `mock_server.py` | Local stand-in for the instructor API with fault injection |
| `api.py` | `/health`, `/ready`, `/prediction/latest`, `/agent/status`, `/metrics`; hosts the agent in replay mode |
| `lineage.py` | Optional MLflow tracking and DVC data hash lookup |
| `demo_replay.py` | End-to-end replay with injected 503s, a corrupt bar and a SIGKILL |
| `monitoring/` | Prometheus, alert rules and their tests, Alertmanager to Slack, Grafana dashboard |

## Offline: train

Place the supplied CSV in `data/all_stocks_5yr.csv`, keeping the original elsewhere. The loader selects NVDA from the multi-ticker file.

```sh
cp .env.example .env              # fill in ROLL_NO; leave secrets empty until needed
docker compose up --build -d
docker compose exec api python -m unittest -v
docker compose exec api python pipeline.py /data/all_stocks_5yr.csv --output /evidence
curl -fsS http://localhost:8000/ready
```

Then go to the MLflow UI on http://localhost:5000, Prometheus on :9090, Grafana on :3000 and Alertmanager on :9093. All ports are bound to localhost only.

The image runs as a non-root user. If the `model-evidence` volume was created by the earlier checkpoint image, which ran as root, recreate it once with `docker compose down -v` and retrain.

Without Docker: `pip install -r requirements.txt`, then `python -m unittest -v` and `python pipeline.py data/all_stocks_5yr.csv`.

## Data versioning (DVC)

```sh
pip install dvc==3.67.1
dvc init
dvc add data/all_stocks_5yr.csv && git add data/all_stocks_5yr.csv.dvc data/.gitignore && git commit -m "data: snapshot 1"
dvc repro                         # runs the train stage in dvc.yaml; manifest is a DVC metric
# later snapshot: replace the file, then
dvc add data/all_stocks_5yr.csv && dvc repro && git commit -am "data: snapshot 2"
```

The manifest's `dvc_revision` is the DVC md5 of the file it was trained on. To return to a snapshot, run `git checkout <commit> && dvc checkout`. Configure a DVC remote (`dvc remote add -d …`) before relying on it outside this machine.

## Replay

Rehearse against the mock first:

```sh
python demo_replay.py                                   # synthetic regime shift, about a minute
python demo_replay.py --dataset data/all_stocks_5yr.csv --start 1000 --steps 200 --evidence demo-real
```

Each run writes `demo_report.json`, `events.jsonl`, `agent.db` and model versions to the evidence directory. The run fails unless every event was accepted exactly once.

Or rehearse with Compose: set `DATA_MODE=replay`, `MARKET_API_URL=http://mock:9000` and `SESSION_ID=mock-session` in `.env`, then run `docker compose --profile mock up -d`.

For the instructor replay, set `DATA_MODE=replay`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` and `ROLL_NO` in `.env`, then run `docker compose up -d`. `/ready` returns 503 until a verified model is loaded and the agent thread is alive. Restarting the container is safe: pending decisions are resent with the same idempotency key.

## Alerts

Put the Slack incoming-webhook URL in `.env` as `SLACK_WEBHOOK_URL`. Compose passes it to Alertmanager as a secret file. Rule tests: `promtool test rules monitoring/tests/alerts_test.yml`.

## CI

`.github/workflows/ci.yml` runs the unit tests, the alert-rule tests and a Compose config check. It then builds the image and smoke-tests a clean boot. On pushes to `main` or `v*` tags, it publishes `ghcr.io/<owner>/<repo>` tagged with the commit SHA and `latest`.

## Remaining work

- Confirm the instructor API contract and adapt `market.py` and `mock_server.py` if it differs.
- Rerun training and `drift.py` on the supplied file, then update the two TODOs in DECISIONS.md.
- Boot the full Compose stack once, check the MLflow, Grafana and Alertmanager containers, and send a test Slack alert.
- Push to GitHub, confirm the workflow publishes the image, then complete the individualized exercise (`challenge.md`) and `submission.json`.
- Confirm the instructor accepts the multi-ticker file as the development source.
