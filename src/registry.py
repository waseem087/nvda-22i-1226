"""Versioned model storage with an atomically swapped active manifest."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import joblib

MANIFEST = "model_manifest.json"


def _atomic_write(path, data):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def save_model(directory, model, extra):
    """Store a model under its content hash and make it the active model."""
    directory = Path(directory)
    models = directory / "models"
    models.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=models, prefix=".model.")
    os.close(fd)
    joblib.dump(model, tmp)
    digest = hashlib.sha256(Path(tmp).read_bytes()).hexdigest()
    version = f"nvda-{digest[:12]}"
    final = models / f"{version}.joblib"
    os.replace(tmp, final)
    manifest = {"model_path": str(final.relative_to(directory)), "model_version": version,
                "model_sha256": digest, **extra}
    _atomic_write(models / f"{version}.manifest.json", (json.dumps(manifest, indent=2, default=str) + "\n").encode())
    activate(directory, manifest)
    return manifest


def activate(directory, manifest):
    directory = Path(directory)
    _atomic_write(directory / MANIFEST, (json.dumps(manifest, indent=2, default=str) + "\n").encode())
    with open(directory / "registry.jsonl", "a") as handle:
        handle.write(json.dumps({k: manifest.get(k) for k in (
            "model_version", "method", "trained_through", "promoted_reason")}, default=str) + "\n")


def rollback(directory):
    """Reactivate the previous model recorded in the active manifest (hash re-verified)."""
    directory = Path(directory)
    current = json.loads((directory / MANIFEST).read_text())
    previous = current.get("previous_version")
    if not previous:
        raise ValueError("active model has no previous version")
    manifest = json.loads((directory / "models" / f"{previous}.manifest.json").read_text())
    raw = (directory / manifest["model_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["model_sha256"]:
        raise ValueError("previous model file failed its hash check")
    activate(directory, {**manifest, "promoted_reason": f"rollback from {current['model_version']}"})
    return manifest


_cache = {}


def load_active(directory):
    """Return (model, manifest) after checking the hash, or (None, None)."""
    directory = Path(directory)
    try:
        manifest = json.loads((directory / MANIFEST).read_text())
        path = directory / manifest["model_path"]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["model_sha256"]:
            return None, None
        key = (str(path), manifest["model_sha256"])
        if key not in _cache:
            _cache.clear()
            _cache[key] = joblib.load(path)
        return _cache[key], manifest
    except Exception:
        return None, None
