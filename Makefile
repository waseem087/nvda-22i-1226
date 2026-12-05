PY ?= python
export PYTHONPATH := src
DATASET_PATH ?= data/all_stocks_5yr.csv
EVIDENCE_PATH ?= evidence

.PHONY: test train demo serve

# Full test suite (inside the deployment: docker compose exec api make test)
test:
	$(PY) -m unittest discover -s tests -v

# Train from the development CSV (offline) or from currently visible replay data (replay)
train:
	$(PY) src/train.py

# End-to-end rehearsal against the local mock
demo:
	$(PY) src/demo_replay.py --evidence $${DEMO_EVIDENCE:-/tmp/demo-evidence}

serve:
	$(PY) -m uvicorn --app-dir src api:app --host 0.0.0.0 --port 8000
