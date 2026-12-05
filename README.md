# NVDA Market Intelligence offline checkpoint

Place the supplied CSV in `data/all_stocks_5yr.csv`. Keep the original data available separately. The loader accepts the supplied multi-ticker format and selects NVDA before validating chronological OHLCV records.

```sh
docker compose up --build -d
docker compose exec api python -m unittest -v
docker compose exec api python pipeline.py /data/all_stocks_5yr.csv --output /evidence
curl -fsS http://localhost:8000/ready
```

Without Docker, install requirements.txt and run `python -m unittest -v` and `python pipeline.py data/all_stocks_5yr.csv`.

The API exposes local health, readiness, agent state and Prometheus metrics. Readiness verifies that the stored model hash matches the manifest and that the model can load. The latest replay prediction route returns 404. This implementation supports offline mode. The Docker volume persists the normalized dataset, model and manifest when training inside Compose.

## Remaining graded work

Implement and test the replay listener, durable prediction and evidence outboxes, drift and retraining, and failure recovery against a local mock before the instructor replay. Complete DVC and MLflow lineage, Prometheus/Grafana/Alertmanager and Slack delivery, GitHub Actions and image publication, the individualized exercise, and submission.json. Confirm the instructor accepts the supplied multi-ticker file as the development source. The local record has no remote URL or instructor approval yet.
