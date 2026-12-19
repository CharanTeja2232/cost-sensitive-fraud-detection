"""Config loading, seeding and CPU thread limits."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "experiment.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def set_runtime(cfg: dict) -> None:
    """Fix random seeds and cap BLAS/OpenMP threads for reproducible, bounded runs."""
    seed = int(cfg["project"]["seed"])
    n = str(int(cfg["project"]["n_threads"]))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, n)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    try:  # caps threads even when numpy was imported before the env vars were set
        from threadpoolctl import threadpool_limits
        threadpool_limits(int(n))
    except ImportError:
        pass


def path(cfg: dict, key: str) -> Path:
    """Resolve a data path from the config relative to the repo root."""
    d = cfg["data"]
    mapping = {
        "transaction": ROOT / d["raw_dir"] / d["transaction_file"],
        "identity": ROOT / d["raw_dir"] / d["identity_file"],
        "joined": ROOT / d["processed_dir"] / d["joined_cache"],
    }
    return mapping[key]
