"""Optional MLflow tracking and DVC data revision lookup.

Both are best effort: training and promotion never fail because a tracking
server is down. MLflow is used only when MLFLOW_TRACKING_URI is set.
"""
import contextlib
import json
import logging
import os
from pathlib import Path

log = logging.getLogger("nvda.lineage")

# Keep a down tracking server from stalling the agent for minutes.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")


def dvc_revision(dataset):
    """Content hash DVC recorded for the dataset, if it is tracked."""
    if os.environ.get("DVC_REVISION"):
        return os.environ["DVC_REVISION"]
    pointer = Path(f"{dataset}.dvc")
    try:
        text = pointer.read_text()
    except OSError:
        return None
    for line in text.splitlines():
        line = line.strip().lstrip("- ")
        if line.startswith("md5:"):
            return line.split(":", 1)[1].strip()
    return None


class _Run:
    run_id = None

    def params(self, values):
        pass

    def metrics(self, values):
        pass

    def artifact(self, path):
        pass

    def tags(self, values):
        pass


class _MlflowRun(_Run):
    def __init__(self, mlflow, run):
        self.mlflow, self.run_id = mlflow, run.info.run_id

    def _safe(self, fn, *args):
        try:
            fn(*args)
        except Exception as error:  # tracking must not break training
            log.warning("mlflow call failed: %s", error)

    def params(self, values):
        self._safe(self.mlflow.log_params, {k: str(v)[:250] for k, v in values.items()})

    def metrics(self, values):
        self._safe(self.mlflow.log_metrics, {k: float(v) for k, v in values.items()
                                             if isinstance(v, (int, float)) and v == v})

    def artifact(self, path):
        self._safe(self.mlflow.log_artifact, str(path))

    def tags(self, values):
        self._safe(self.mlflow.set_tags, {k: json.dumps(v) if not isinstance(v, str) else v for k, v in values.items()})


@contextlib.contextmanager
def run(name):
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        yield _Run()
        return
    try:
        import mlflow
        mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "nvda"))
        active = mlflow.start_run(run_name=name)
    except Exception as error:
        log.warning("mlflow unavailable, continuing without tracking: %s", error)
        yield _Run()
        return
    handle = _MlflowRun(mlflow, active)
    status = "FINISHED"
    try:
        yield handle
    except BaseException:
        status = "FAILED"
        raise
    finally:
        with contextlib.suppress(Exception):
            mlflow.end_run(status=status)
