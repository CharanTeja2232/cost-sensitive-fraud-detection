"""Freeze the models chosen in Phase 3: checksums, settings and validation identity.

Does not read the test split. Writes reports/frozen_models.json. Refuses to overwrite a freeze that no longer matches.
Usage: python -m scripts.freeze_models
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone

import yaml

from src.config import DEFAULT_CONFIG, ROOT, load_config
from src.data import load_manifest
from src.train import RUNS

ROLES = {"selected_run": "Selected model (all features)",
         "restricted_run": "Restricted model: same settings, without C, D and V features",
         "baseline_run": "Logistic Regression comparison"}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def current(cfg: dict) -> dict:
    """Everything that must stay fixed until the held-out evaluation."""
    models = {}
    for key, role in ROLES.items():
        name = cfg["selection"][key]
        r = json.loads((RUNS / f"{name}.json").read_text())
        models[key] = {"run": name, "role": role, "model": r["model"], "feature_set": r["feature_set"], "weighted": r["weighted"],
                       "n_features": r["n_features"], "params": r["params"], "trees_or_iterations": r["status"].get("best_iteration", r["status"].get("iterations")),
                       "validation_average_precision": r["validation"]["average_precision"],
                       "model_file_sha256": sha((RUNS / f"{name}.joblib").read_bytes()), "validation_scores_sha256": sha((RUNS / f"{name}.npy").read_bytes())}
    keep = ("project", "data", "split", "evaluation", "cost", "features", "selection")
    return {"models": models, "no_skill": "constant score equal to training fraud prevalence",
            "config_sections_sha256": sha(yaml.safe_dump({k: cfg[k] for k in keep}, sort_keys=True).encode()), "config_sections": list(keep),
            "split": {"test_start": load_manifest()["test_start"], "validation_ids_sha256": load_manifest()["splits"]["valid"]["id_sha256"]}}


def main() -> None:
    cfg, out = load_config(DEFAULT_CONFIG), ROOT / "reports" / "frozen_models.json"
    now = current(cfg)
    if out.exists():
        old = json.loads(out.read_text())
        if {k: old[k] for k in now} != now:
            sys.exit("Refusing to overwrite: models or settings differ from the existing freeze.")
        print("Freeze already exists and still matches.")
        return
    out.write_text(json.dumps({"frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "note": "Frozen on validation results only. No model has been scored on the test set and no test statistic has been seen; test labels were only checked for equality with the raw file. Decision thresholds are added in Phase 4.", **now}, indent=1))
    print(json.dumps({k: (v["run"], v["model_file_sha256"][:12]) for k, v in now["models"].items()}, indent=1))


if __name__ == "__main__":
    main()
