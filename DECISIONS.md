# Decisions

Alternatives, risks, debugging history and the rationale for every frozen criterion. The criteria themselves live in `src/policy.py`; they are constants and cannot be changed through `.env` (the spec forbids runtime overrides during replay, and `tests/test_agent.py::test_policy_cannot_be_overridden_by_environment` checks it).

## 1. Data

- **Source and normalization.** The supplied CSV has several tickers. NVDA is selected by `Name`, only the six contract columns are kept, and prices are used as supplied with no second adjustment. `src/snapshot.py` writes the DVC-tracked NVDA snapshot and refuses to write if any row is invalid.
- **Validation (`src/history.py`, `src/pipeline.py`).** The rules follow the spec's field table:
  - the date is `YYYY-MM-DD` and a real calendar date;
  - all numbers are finite;
  - `low > 0`, `low ≤ min(open, close)`, `high ≥ max(open, close)`;
  - volume is a non-negative integer (zero allowed);
  - dates are unique and in chronological order.
- **Malformed replay rows.** Rows are validated one at a time. Invalid rows are excluded, never repaired or interpolated; both copies of a duplicated date are excluded.
  - The prediction abstains with `INVALID_DATA` only if the `as_of` bar is invalid or missing, or an invalid row falls within the latest 21 sessions. 21 is the longest feature window (20-day rolling volume) plus one.
  - Older invalid rows only drop out of history. Alternative considered: abstain on any invalid row in the 750-row window. Rejected because one old bad row would block every event.
- **Authoritative snapshot.** Valid history is kept separately in SQLite. Each new snapshot replaces history for the date span it covers: it can correct earlier bars, and dates that are now invalid or missing are dropped. The original snapshot is archived unchanged in `snapshots/<session>/<event>.json` before any processing.
- **Canonical data hash.** This is the spec's reference serialisation: `json.dumps(sorted bars, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)`. It is `null` only when serialisation fails, and then the reason code is always `INVALID_DATA`.

## 2. Model and evaluation

- **Labels.** UP = 1 when the next valid close is above the current close; ties are DOWN. The last row has no label.
- **Features.** All features use information through the current close only: 1-day and 5-day returns, 10-day volatility, intraday range, open-to-close move, and volume relative to its 20-day mean. A test checks that removing future rows never changes past feature values.
- **Candidates.** The spec baseline, a regularised logistic regression (C = 0.1), and a shallow random forest (depth 3, at least 50 rows per leaf). All are CPU-only and small.
- **Selection.** Chronological split: 60% for fitting, the next 15% for selecting by Brier loss (ties go to the baseline), and the last 25% held out for reporting.
  - The baseline is causal: at each scored close it uses only labels that are already known.
  - Brier is the primary metric because the grade compares Brier against this same baseline. Accuracy and balanced accuracy are also reported.
- **Checkpoint result, before the forest was added.** The baseline won selection (0.24461 vs 0.25117). Logistic regression scored 0.24583 vs 0.25170 on the holdout, but that did not change selection. Final three-way figures on the full snapshot, as baseline / logistic / forest Brier: selection 0.24461 / 0.25117 / 0.24603; holdout (314 sessions, 2016-11-07 to 2018-02-06) 0.25170 / 0.24583 / 0.24904. The baseline was selected.
- **Served probability.** It is clipped to [0.01, 0.99], since extreme confidence is not justified for next-day direction. Abstention is used only for the four spec reason codes, never for ordinary uncertainty.

## 3. Replay agent (contract v1/v2)

| Phase | Behaviour |
|---|---|
| WAITING | Load warm-up bars into history. If no verified model exists and there are enough rows, train one. No prediction. |
| OPEN, new event | FETCH `/v1/bars`; `session_id`, `event_id` and `as_of` must match `/v1/session`, otherwise discard and re-poll. Then archive → VALIDATE → DRIFT_CHECK → PREDICT or ABSTAIN → persist envelope → SUBMIT. |
| OPEN, event already recorded | No new decision. If still unacknowledged, resend the identical envelope. |
| CLOSED | No new submission. An identical retry may recover a receipt; a 409 marks the record failed. |
| FINISHED | Fetch the final bars, settle matured labels, write `replay_summary.json`, keep delivering evidence until `evidence_deadline_utc`. |

- **Persistence and retries.**
  - Write-ahead: the exact envelope is stored in SQLite (WAL, `synchronous=FULL`) before the first POST, and the receipt is attached only on 200/201 with a `receipt_id`.
  - Retries resend the same stored envelope; a new forecast is never generated for an event that already has one.
  - Transport errors, 408/425/429 and 5xx are retried within the deadline, honouring `Retry-After` (otherwise 0.5, 1, 2… s, capped at 8).
  - 409, 401/403 and 422 are logged and not retried. Every attempt is written to `predictions.jsonl`.
  - Tests cover a crash between POST and saving the receipt, and a lost response recovered after CLOSED.
- **Time.** The server's clock is authoritative: the local clock is corrected by the `Date` header, and the agent follows the server's `poll_seconds`.
- **Evidence.**
  - Every action is written to `agent_events.jsonl`.
  - Everything except FETCH is queued for `POST /v1/agent-events`, with a unique evidence ID of the form `<event>-<action>-<seq>`.
  - Delivery happens after the prediction work in each tick, so it never delays an on-time prediction. It retries until the evidence cutoff, and receipts go to `agent_receipts.jsonl`.
  - Details are kept under 60 KiB (the limit is 64 KiB).
- **States in `/agent/status`.** STARTING, WAITING, PROCESSING, SUBMITTED, PENDING_RETRY, SUBMIT_FAILED, CLOSED, FINISHED, DEGRADED (central unreachable), AUTH_ERROR, ERROR. `last_action` is the most recent action from the trace list.

## 4. Drift and bias

- **Feature drift.** PSI against quintile bins fixed when the serving model was trained, over the latest 60 valid rows. An alert fires when PSI > 0.5 on at least 2 of the 6 features. It needs at least 30 valid recent rows, otherwise the result is `INSUFFICIENT_DATA`. KS p-values are logged only, because overlapping, autocorrelated windows make them over-sensitive.
- **Performance drift (bias on matured outcomes).** An alert fires when the rolling Brier over the last 40 matured predictions exceeds the baseline's Brier on the same rows by more than 0.01. Labels mature only when the next valid bar is visible.
- **Malformed data is not drift.** The statistics use valid rows only, and malformed rows are counted separately (`nvda_data_validation_failures_total`).
- **Calibration** (5 synthetic seeds: stationary for 800 bars, then 3× volatility and 4× volume):

| Bins | Window | PSI threshold | Stationary alarm rate | Detected after shift |
|---|---|---|---|---|
| 10 | 60 | 0.25 (initial plan) | 75% | 100% |
| 10 | 60 | 0.5 | 24% | 100% |
| 5 | 60 | 0.25 | 13% | 100% |
| **5** | **60** | **0.5 (chosen)** | **2%** | **100%** |
| 5 | 120 | 0.5 | 0% | 89% |

  In the end-to-end rehearsal there were no alerts in 80 pre-shift events, and detection came 27 events after the shift. On the real NVDA snapshot (89 windows of 60 sessions, at least 2 features), the share of windows alarming at PSI thresholds 0.25 / 0.5 / 0.75 / 1.0 was 61.8% / 30.3% / 15.7% / 5.6%. The frozen 0.5 therefore alarms far more often on real data than the 2% seen in synthetic calibration. Some alarms may reflect real regime changes; they were not separated from false alarms. The threshold was left unchanged.

## 5. Retraining, quality gate, deployment, fallback

- **Trigger.** Every new actionable alert (drift going from not detected to detected) immediately writes `RETRAIN_REQUESTED`, linked to the evidence ID of the DRIFT_CHECK that triggered it. A persisting alert re-arms after 20 events, so a rejected candidate is retried on newer data.
- **Insufficient data.** At least 250 labelled valid rows are needed. With fewer, the request is recorded as `BLOCKED_INSUFFICIENT_DATA` and switches to `RESUMED` automatically once enough rows have been seen (tested).
- **Execution.** Training runs in a worker thread, so polling and submissions continue during it. If more alerts queue up meanwhile, one run serves them all and the others are marked `coalesced`.
- **Gate.**
  - The candidate is selected and fitted only on rows before a 120-row past-only window.
  - The candidate, the incumbent and the baseline are then scored on that same window.
  - The candidate passes only if its Brier is below the incumbent's (margin 0) and no worse than the baseline's.
  - The incumbent may have been fitted on part of the window, which biases the test toward keeping it. That is the safe direction.
- **Deployment.** A passing candidate is refitted on all visible valid history, stored under its content hash, and activated by an atomic manifest replace. The agent reloads the active model for every event. PROMOTE evidence includes the old and new versions and hashes and confirms the new hash is the one now serving. A failing candidate never replaces the incumbent (REJECT); a training error leaves the incumbent serving (`TRAIN FAILED` + `ERROR`).
- **Fallback.** Every version keeps its own manifest, and `registry.rollback()` reactivates the previous version after re-checking its hash (tested).
- **Lineage.** MLflow records a run for each offline, warm-up and retrain training, with parameters, metrics, data version, label cutoff and the manifest artifact. The manifest records the model path, version, hash, training cutoff, dataset hash, DVC hash and MLflow run ID.

## 6. Risks and limitations (commercial)

- Next-day direction is close to noise. Expected skill over the baseline is small and may be zero. The probabilities are estimates, not guarantees, and this is not investment advice.
- Only daily OHLCV for one stock is available, with no news, fundamentals or market context.
- A regime change can make every model worse than the baseline. The gate then keeps the baseline-like incumbent rather than chasing noise.
- If the central API is unreachable the agent cannot predict. It keeps retrying within the deadline and the server records MISSED.
- Thresholds were calibrated on synthetic shifts; see the real-data alarm rates above.

## 7. Debugging log (what went wrong and how it was found)

1. **Guessed contract.** The first replay client was written before the spec was available and used guessed routes. After reading the spec it was rewritten against `/v1/session` and `/v1/bars`, with contract tests (`tests/test_central.py`).
2. **PSI false alarms.** The initial plan's PSI threshold (0.25 with deciles) alarmed on 75% of stationary windows. Measured and changed (table above).
3. **Frozen fake clock.** A retry test stayed `pending` because patching `time.time` in one module froze the shared module and the backoff never elapsed. Fixed in the test with an advancing clock.
4. **Off-by-one in the mock.** The first version of the mock released the last warm-up bar again as event 1. It was found while reviewing the code before the first test run and fixed; `test_open_event_releases_next_bar` now guards it.
5. **Name clash.** A module named `trace.py` would have shadowed the standard library's `trace`; renamed to `agent_trace.py`.
6. **Leftover env overrides.** Drift thresholds were first configurable through `.env`. Moved into frozen `policy.py` after re-reading the spec.

## Limitation: served model is the baseline
The served model (nvda-523dbd634376) is the UP-share baseline, chosen because its selection Brier (0.2446) was lower than forest (0.2460) and logistic (0.2512). Both trained models were fitted and evaluated. On the later holdout they scored better than the baseline (logistic 0.2458, forest 0.2490, baseline 0.2517), but we did not switch on holdout results. Serving the baseline is unlikely to earn replay probability skill and may not satisfy the trained-model requirement.
