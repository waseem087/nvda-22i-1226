# PLAN: NVDA Market Intelligence (initial draft, 2026-12-05)
Status: drafted with AI assistance before the dataset arrived. Review and edit before committing. Later changes go under "Plan evolution".

## Goal
A Docker Compose service that estimates P(next close > today's close), submits unattended in replay mode, and monitors, retrains and promotes or rejects models.

## Design (initial choices, to be tested)
- Python 3.12, FastAPI, scikit-learn.
- Services: app (API + agent loop), mlflow, prometheus, grafana, alertmanager. Local mock of the instructor API for tests.
- Features: scale-free only (lagged returns, rolling volatility, range, volume relative to its rolling mean).
- Candidates: regularised logistic regression and a shallow random forest.
- Evaluation: chronological walk-forward. Primary metric Brier score against the spec's baseline (UP fraction of the last 60 labelled transitions, clipped to 0.05-0.95). Also accuracy and balanced accuracy.
- Promotion: candidate must beat the incumbent and not be worse than the baseline on the same past-only window. Exact margins fixed after seeing development data.
- Drift: PSI and KS on features (class notes), plus rolling Brier on matured labels. Windows and thresholds fixed after testing false-alarm rates.
- State: write-ahead payload and receipt store on a named volume.
- Data versioning: DVC, two snapshots. Tracking: MLflow.

## Order of work (240 minutes)
| Block | Minutes | Output |
|---|---|---|
| 1 | 0-20 | Repo, this plan, first commit, secrets ignored |
| 2 | 20-60 | Data validation, features, leakage tests |
| 3 | 60-95 | Training, walk-forward, MLflow, DVC snapshots, model manifest |
| 4 | 95-145 | API, mock server, agent loop, idempotent submission, evidence |
| 5 | 145-180 | Drift, retrain, promote and reject demonstrations |
| 6 | 180-210 | Compose, Prometheus, Grafana, Alertmanager to Slack, CI and image publish |
| 7 | 210-240 | challenge.md, docs, evidence, clean-boot test, submit SHA |

## Risks
- Next-day direction is close to noise: favour calibrated, modest probabilities.
- PSI/KS on short windows give false alarms.
- Slack, GitHub and image registry need the student's accounts: test early.
- Time: Kubernetes bonus only if everything else is finished.

## Plan evolution
- 2026-12-05: Blocks 4–6 implemented. The replay agent runs in the API process as a background thread, so the Compose `app` service is named `api`. The instructor API contract was unknown, so it is isolated in `market.py` with a mock in `mock_server.py`.
- 2026-12-05: Shallow random forest added as a third selection candidate. The checkpoint Brier figures in DECISIONS.md predate it and must be regenerated.
- 2026-12-05: Drift thresholds were fixed after measuring alarm rates, as the plan required. Deciles with PSI > 0.25 on 60 bars alarmed on 75% of stationary windows. Changed to quintiles with PSI > 0.5 on at least 2 features (2% alarms, 100% detection on synthetic shifts). KS is reported only. Still to be confirmed on the real file.
- 2026-12-05: Promotion margin set to 0. The candidate must beat the incumbent and be no worse than the baseline on the same past-only 120-row window. A challenge runs at most every 20 bars while drift persists.
- 2026-12-05: State is SQLite (WAL) on the evidence volume, plus an append-only `events.jsonl`. Model files are content-addressed and activated by an atomic manifest replace.
- 2026-12-05: End-to-end replay demo against the mock: 196 events, each accepted exactly once, despite injected 503s, a corrupt bar (abstained) and a SIGKILL of the API. Drift was flagged about 30 bars after the synthetic shift. Four challenges were rejected, then one promoted.
- 2026-12-05: Not yet verified: the full Compose stack. Container registries were unreachable from the build environment. The Prometheus and Alertmanager configs were checked with promtool and amtool; the Grafana and MLflow containers have not been booted.
- 2026-12-05: The instructor specification (student pack v2.0) became available. Gap analysis: the central API contract had been guessed and was wrong (`/v1/session` phases, prediction envelope, `/v1/agent-events`, required JSON Lines logs). Re-planned into steps: layout, contract client and mock, agent rewrite, docs.
- 2026-12-05: Code moved to `src/` and `tests/`; `make test` and `make train` added; Compose project named `nvda-22i-1226`.
- 2026-12-05: Contract v1/v2 client plus a student-built mock with phases, deadlines, idempotency and fault injection (16 contract tests).
- 2026-12-05: Agent rewritten for the contract. Malformed data now means row-level exclusion, with abstention only within the 21-session feature lookback. Every new drift alert triggers retraining; blocked requests resume when data suffices. Training runs in a worker thread so polling continues. Criteria are frozen in `policy.py`, replay refuses to start with missing credentials, and a model is trained at startup if none exists. Verified with 55 tests and a 140-event rehearsal using real processes.
- 2026-12-05: DVC now tracks an NVDA-only snapshot (`src/snapshot.py`) with the cache packaged in the repo (`dvc-store/`). Snapshot 1 ends 2016-12-30; snapshot 2 is the full history.
- 2026-12-05 reflection on AI assistance: the AI's first replay implementation assumed an API contract instead of asking for the spec, and its first drift threshold was taken from class notes without measurement. Both were caught by measuring (alarm-rate experiment) and by comparing against the spec. Smaller AI errors (a test clock patch, an off-by-one in the mock, a stdlib name clash, env-overridable thresholds) were found by tests or review; see DECISIONS.md section 7.
