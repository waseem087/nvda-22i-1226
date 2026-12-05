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
- (add dated entries)
