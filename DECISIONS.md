# Decisions

## Data and evaluation

The supplied dataset contains multiple symbols. The normalization selects NVDA without modifying the source or adjusting prices again. The manifest records both the source and normalized data hashes, the DVC hash of the source file when it is tracked (`<dataset>.dvc`), and the MLflow run when `MLFLOW_TRACKING_URI` is set.

The last row has no label. Negative moves and ties map to DOWN. Features are ratios or changes computed from information available through the current session. The causal baseline uses up to 60 already revealed transitions.

The first 60% of rows supplies fitting data for the model selection comparison. The next 15% is used to select between the baseline, regularized logistic regression and a shallow random forest (depth 3, at least 50 rows per leaf) by Brier loss; ties go to the baseline. The last 25% is held out for reporting. At each fitting boundary the latest training label becomes known at that boundary's close. The baseline rolls forward using only labels known as of each scored close.

Checkpoint result, before the forest was added: the baseline won the selection period (0.24461 versus 0.25117 Brier for logistic regression), so it remained selected. Logistic regression scored 0.24583 versus 0.25170 on the later holdout; that observation did not change selection. **TODO: rerun `pipeline.py` on the supplied file and replace these figures with the three-way comparison from the new manifest.** The scores describe the supplied historical file and do not establish replay or commercial performance.

## Replay agent

- **Contract.** The instructor API shape was not available, so `market.py` and `mock_server.py` encode an assumed contract (documented in `market.py`). Nothing else depends on the wire format.
- **One decision per event.** A decision is keyed by the replay `event_id`. It is written to SQLite (WAL, `synchronous=FULL`) before submission. The idempotency key is `sha256(roll_no:session:event_id)`, so a resend after any crash carries the same key, and the server can return the original receipt.
- **Abstain rather than guess.** The agent submits `ABSTAINED` with a reason when bars fail validation, history is shorter than 61 bars, no model passes the hash check, or prediction raises. Probabilities are clipped to 0.01–0.99.
- **Retries.** Transport errors, 408/425/429 and 5xx are retried with exponential backoff (2, 4, 8 … capped at 300 s) on every poll. Other 4xx are recorded as rejected and not retried. A 409 that returns a receipt counts as accepted.
- **Outcomes.** A prediction's label matures when the next bar appears. Matured rows feed the rolling Brier check.

## Drift

Feature drift uses PSI against quintile bins fixed at training time, computed on the latest 60 bars. It alarms when PSI > 0.5 on at least 2 of 6 features. KS p-values are logged but not used for alarms, because 60 overlapping, autocorrelated values make them over-sensitive.

Calibration: these thresholds were chosen from 5 synthetic seeds (stationary for 800 bars, then 3× volatility and 4× volume). Results:

| Bins | Window | PSI threshold | Stationary alarm rate | Detection after shift |
|---|---|---|---|---|
| 10 | 60 | 0.25 | 75% | 100% |
| 10 | 60 | 0.5 | 24% | 100% |
| 5 | 60 | 0.25 | 13% | 100% |
| **5** | **60** | **0.5** | **2%** | **100%** |
| 5 | 120 | 0.5 | 0% | 89% |

The initial plan's 0.25 threshold with deciles would have alarmed almost constantly. **TODO: run `python drift.py data/all_stocks_5yr.csv` and record the alarm rate on the real file. Real returns are heavier-tailed than the synthetic series, so expect a higher rate. Adjust `PSI_THRESHOLD` if it exceeds about 10%.**

Performance drift: rolling Brier over the last 40 matured predictions exceeds the baseline's Brier on the same rows by more than 0.01.

## Retraining and promotion

A drift alarm triggers a challenge, at most once every 20 bars. The candidate is selected and fitted only on bars before an evaluation window of the latest 120 labelled rows. The candidate, incumbent and baseline are then scored on that same window. Promotion requires candidate Brier < incumbent Brier − margin (default 0) and candidate Brier ≤ baseline Brier. A promoted candidate is refitted on all available bars, stored under its content hash, and activated by an atomic manifest replace. The previous version is recorded in the manifest and in `registry.jsonl`.

The incumbent may have been fitted on part of the evaluation window. That biases the comparison toward keeping it, which is the safe direction.

## Monitoring

Prometheus scrapes `/metrics`; ten alert rules (in `monitoring/alerts.yml`, unit-tested in `monitoring/tests`) route through Alertmanager to Slack. The webhook is a Compose secret sourced from `SLACK_WEBHOOK_URL` and never written to the repository. Counters are in-process and reset on restart. `increase()` handles resets, and `events.jsonl` is the durable record.
