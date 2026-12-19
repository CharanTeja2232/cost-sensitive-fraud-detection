"""Phase 5, step 1: score one split with the three frozen models. The test split can be scored only once.

Verifies every freeze checksum first. Labels are dropped before preprocessing. Predictions go to
artifacts/predictions/<split>.parquet; for the test split, reports/test_access.json records when it
was opened, from which commit, and the prediction checksum.
Usage: python -m scripts.score_split valid|test
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from scripts import freeze_decision, freeze_models
from src.config import ROOT, load_config, set_runtime
from src.data import load_split
from src.train import RUNS

PRED = ROOT / "artifacts" / "predictions"
ACCESS = ROOT / "reports" / "test_access.json"


def sha_file(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_freeze(cfg: dict) -> dict:
    """Check models (with their preprocessing), thresholds, settings and code against both freezes."""
    fm = json.loads((ROOT / "reports" / "frozen_models.json").read_text())
    fd = json.loads(freeze_decision.OUT.read_text())
    now_m, now_d = freeze_models.current(cfg), freeze_decision.current(cfg)
    checks = {"model files (model + fitted preprocessing)": all(sha_file(RUNS / f"{m['run']}.joblib") == m["model_file_sha256"] for m in fm["models"].values()),
              "validation scores": all(sha_file(RUNS / f"{m['run']}.npy") == m["validation_scores_sha256"] for m in fm["models"].values()),
              "model settings, split and configuration": {k: fm[k] for k in now_m} == now_m,
              "thresholds, cost model and evaluation settings": fd["content"] == now_d,
              "decision freeze content checksum": freeze_decision.canonical(fd["content"]) == fd["content_sha256"],
              "data, feature, metric and cost code": all(sha_file(ROOT / c) == h for c, h in fd["content"]["code_sha256"].items())}
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        sys.exit(f"Freeze verification FAILED: {bad}. Nothing was scored.")
    return checks


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main(split: str) -> None:
    cfg = load_config()
    set_runtime(cfg)
    checks = verify_freeze(cfg)
    print(*(f"verified: {k}" for k in checks), sep="\n")
    if split == "test":
        if ACCESS.exists():
            sys.exit("The test set has already been scored. Use the saved predictions.")
        if git("status", "--porcelain"):
            sys.exit("Commit all changes before opening the test set.")

    d = cfg["data"]
    X = load_split(cfg, split).drop(columns=d["target_col"])
    out, info = pd.DataFrame({d["id_col"]: X[d["id_col"]]}), {}
    for key in freeze_models.ROLES:
        run = cfg["selection"][key]
        b = joblib.load(RUNS / f"{run}.joblib")
        t = time.perf_counter()
        Z = b["preprocessor"].transform(X)
        t1 = time.perf_counter()
        out[key] = b["model"].predict_proba(Z)[:, 1].astype(float)
        t2 = time.perf_counter()
        info[key] = {"run": run, "preprocess_s": round(t1 - t, 2), "predict_s": round(t2 - t1, 2), "ms_per_1000_rows": round((t2 - t) / len(X) * 1e6, 1)}
    PRED.mkdir(parents=True, exist_ok=True)
    f = PRED / f"{split}.parquet"
    out.to_parquet(f, index=False)
    print(split, len(out), info)
    if split == "valid":
        for key in freeze_models.ROLES:
            assert np.array_equal(out[key].to_numpy(), np.load(RUNS / f"{cfg['selection'][key]}.npy").astype(float)), key
        print("validation scores reproduced exactly from the frozen files")
    else:
        ACCESS.write_text(json.dumps({"opened_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git("rev-parse", "HEAD"),
                                      "times_scored": 1, "rows": len(out), "checks_passed": list(checks), "predictions_sha256": sha_file(f), "inference": info}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
