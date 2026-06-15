from __future__ import annotations

import importlib
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np


def add_gw_catalog_to_path(root: Path) -> None:
    """Make an existing gw-catalog checkout importable for compatibility CLIs."""
    root = Path(root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def load_experiment_base(root: Path):
    """Load experiment 39 from gw-catalog, which owns the original split/cache helpers."""
    add_gw_catalog_to_path(root)
    return importlib.import_module("scripts.experiments.39_waveform_predicted_skymap_rerank")


def default_jobs(root: Path) -> list[dict]:
    """Return the original ET/LIGO SIS/PM job list from gw-catalog."""
    base = load_experiment_base(root)
    return base.JOBS


def ligo_noisy_sis_job(root: Path) -> dict:
    """Convenience selector for the historical LIGO noisy SIS skymap task."""
    for job in default_jobs(root):
        if job["detector"] == "LIGO" and job["mode"] == "noisy" and job["family"] == "SIS":
            return job
    raise RuntimeError("Could not find LIGO noisy SIS job in gw-catalog experiment 39.")


def load_cached_embeddings(cache_dir: Path, detector: str, mode: str, family: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load embedding and score caches produced by the original experiments."""
    prefix = f"{detector}_{mode}_{family}_{split}"
    emb = np.load(Path(cache_dir) / f"{prefix}_embeddings.npy")
    scores = np.load(Path(cache_dir) / f"{prefix}_scores.npy")
    return emb.astype(np.float32), scores.astype(np.float32)
