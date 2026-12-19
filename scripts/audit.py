"""Phase 5, step 3: independent audit of the held-out evaluation.

Recomputes metrics from saved predictions and the RAW CSV using scikit-learn and plain pandas,
without the project's own metric, cost or split code. Writes reports/audit_results.json.
Usage: python -m scripts.audit
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from src.config import ROOT, load_config
from src.train import RUNS

REP, RAW = ROOT / "reports", ROOT / "data" / "raw"
KNOWN_EXCEPTION = "At most 0.1% of test rows exactly repeat a training row's transaction fields"  # original criterion, not met
PHASE4_COMMIT = "55146c8"  # thresholds frozen here, before the test set was opened


def load(name):
    return json.loads((REP / name).read_text())


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def main() -> None:
    cfg, res, log = load_config(), load("test_results.json"), load("test_access.json")
    fd, fm, man = load("frozen_decision.json"), load("frozen_models.json"), load("split_manifest.json")
    checks: dict[str, dict] = {}

    def check(area, name, ok, detail=""):
        checks.setdefault(area, {})[name] = {"pass": bool(ok), "detail": str(detail)}

    # --- Independent data reconstruction from the raw CSV ---
    raw = pd.read_csv(RAW / "train_transaction.csv").sort_values(["TransactionDT", "TransactionID"], ignore_index=True)
    n, dt = len(raw), raw.TransactionDT
    part = np.where(dt < man["valid_start"], "train", np.where(dt < man["test_start"], "valid", "test"))
    test = raw[part == "test"].reset_index(drop=True)
    f = ROOT / "artifacts" / "predictions" / "test.parquet"
    p = pd.read_parquet(f)
    check("Test contamination", "Predictions unchanged since scoring (checksum)", hashlib.sha256(f.read_bytes()).hexdigest() == log["predictions_sha256"])
    check("Test contamination", "Test set scored exactly once", log["times_scored"] == 1, f"opened {log['opened_utc']}")
    check("Test contamination", "Models and thresholds frozen before the test set was opened", fm["frozen_utc"] < fd["frozen_utc"] < log["opened_utc"], f"{fm['frozen_utc']} < {fd['frozen_utc']} < {log['opened_utc']}")
    frozen_files = ["reports/frozen_models.json", "reports/frozen_decision.json", "reports/split_manifest.json", *fd["content"]["code_sha256"]]
    check("Test contamination", "Frozen files identical to the Phase 4 commit", git("diff", "--quiet", PHASE4_COMMIT, "--", *frozen_files).returncode == 0, f"{len(frozen_files)} files")
    check("Test contamination", "Evaluation code was committed before scoring", git("merge-base", "--is-ancestor", log["git_commit"], "HEAD").returncode == 0, log["git_commit"][:7])

    check("Data leakage", "All three models scored the same transactions, in the same order", p.TransactionID.tolist() == test.TransactionID.tolist(), f"{len(p):,} rows")
    ids = {k: set(raw.TransactionID[part == k]) for k in ("train", "valid", "test")}
    check("Data leakage", "No transaction ID in more than one split", not (ids["train"] & ids["test"] or ids["valid"] & ids["test"] or ids["train"] & ids["valid"]) and sum(map(len, ids.values())) == n)
    check("Data leakage", "Every test transaction is later than all training and validation ones", test.TransactionDT.min() > raw.TransactionDT[part != "test"].max())
    train_rows = int((part == "train").sum())
    banned = {"isFraud", "TransactionID", "TransactionDT", "V107"}
    for role, m in fm["models"].items():
        b = joblib.load(RUNS / f"{m['run']}.joblib")["preprocessor"][0]
        names = set(b.get_feature_names_out())
        ok = not names & banned and b.n_fit_rows_ == train_rows and b.fit_time_range_[1] < man["valid_start"]
        if role == "restricted_run":
            ok = ok and not [c for c in names if re.fullmatch(r"[CDV]\d+", c)]
        check("Data leakage", f"{role}: no label, ID or raw time input; fitted on training rows only", ok, f"{len(names)} inputs, {b.n_fit_rows_:,} rows")
    med = raw[part == "train"].groupby("ProductCD").TransactionAmt.median().to_dict()
    check("Data leakage", "Fitted product medians equal the raw training medians", b.product_median_ == med)
    feats = [c for c in raw.columns if c not in ("TransactionID", "TransactionDT", "isFraud")]
    h = pd.util.hash_pandas_object(raw[feats], index=False)
    dup = h[part == "test"].isin(set(h[part == "train"])).to_numpy()
    yy = test.isFraud.to_numpy()
    check("Data leakage", KNOWN_EXCEPTION, dup.mean() <= 0.001, f"{int(dup.sum())} rows ({dup.mean():.2%}), {int(yy[dup].sum())} fraud")
    # Post-hoc: decided on only after seeing the repeats. It describes their effect and does not turn the check above into a pass.
    post_hoc = {"question": "How much do results change if the repeated rows are left out?", "rows_excluded": int(dup.sum()),
                "ap_change": {r: float(average_precision_score(yy[~dup], p[r][~dup]) - average_precision_score(yy, p[r])) for r in res["models"]}}

    # --- Metrics, recomputed with scikit-learn and plain arithmetic ---
    y, a, worst, compared = test.isFraud.to_numpy(), test.TransactionAmt.to_numpy(), 0.0, 0
    for role, m in res["models"].items():
        s, frozen = p[role].to_numpy(), fd["content"]["thresholds"][role]
        pairs = [(m["average_precision"], average_precision_score(y, s)), (m["roc_auc"], roc_auc_score(y, s))]
        for c, rows in m["policies"].items():
            base = a[y == 1].sum()
            for name, r in rows.items():
                flag = np.zeros(len(y), bool) if name == "approve_all" else np.ones(len(y), bool) if name == "flag_all" else s >= frozen[name]
                tn, fp, fn, tp = confusion_matrix(y, flag).ravel()
                cost = a[(y == 1) & ~flag].sum() + float(c) * fp
                half = a[(y == 1) & (s < .5)].sum() + float(c) * ((y == 0) & (s >= .5)).sum()
                pairs += [(r["tp"], tp), (r["fp"], fp), (r["fn"], fn), (r["tn"], tn), (r["recall"], recall_score(y, flag)), (r["f1"], f1_score(y, flag, zero_division=0)),
                          (r["total_cost"], cost), (r["reduction_vs_approve_all"], 1 - cost / base), (r["reduction_vs_default_0.5"], 1 - cost / half)]
                if r["precision"] is not None:
                    pairs.append((r["precision"], precision_score(y, flag)))
        compared += len(pairs)
        worst = max(worst, *(abs(u - v) / max(1, abs(v)) for u, v in pairs))
    check("Metric definitions", "Every reported test metric and cost matches the independent recalculation", worst < 1e-9, f"{compared} values, largest relative difference {worst:.1e}")
    check("Metric definitions", "No-skill AP equals the test fraud rate", abs(average_precision_score(y, np.ones(len(y))) - y.mean()) < 1e-12, f"{y.mean():.5f}")
    check("Threshold selection", "Reported policies use the frozen thresholds exactly", all(r["threshold"] == fd["content"]["thresholds"][k][n] for k, m in res["models"].items() for rows in m["policies"].values() for n, r in rows.items()))
    va = pd.read_parquet(ROOT / "artifacts" / "predictions" / "valid.parquet")
    val = raw[part == "valid"].reset_index(drop=True)
    yv, av, ok = val.isFraud.to_numpy(), val.TransactionAmt.to_numpy(), True
    for role in res["models"]:  # frozen optimum must be a validation optimum, checked on a dense grid of real scores
        s = va[role].to_numpy()
        cost = lambda t: av[(yv == 1) & (s < t)].sum() + 10 * ((yv == 0) & (s >= t)).sum()  # noqa: E731
        grid = np.quantile(s, np.linspace(.5, 1, 400), method="nearest")
        ok &= cost(fd["content"]["thresholds"][role]["cost_optimal_fp10"]) <= min(map(cost, grid)) + 1e-6
    check("Threshold selection", "Frozen cost thresholds are the cheapest on validation", ok, "no validation score on a 400-point grid is cheaper")
    check("Reproducibility", "Frozen models reproduce their saved validation scores exactly",
          all(np.array_equal(va[r].to_numpy(), np.load(RUNS / f"{fm['models'][r]['run']}.npy").astype(float)) for r in res["models"]))
    pins = dict(line.strip().split("==") for line in (ROOT / "requirements.txt").read_text().splitlines() if "==" in line)
    diff = {k: (v, version(k)) for k, v in pins.items() if version(k) != v}
    check("Reproducibility", "Installed packages match requirements.txt", not diff, diff or f"{len(pins)} packages")
    tracked = git("ls-files").stdout.split()
    check("Reproducibility", "No data, models or credentials in Git", not [t for t in tracked if re.search(r"\.(csv|zip|parquet|joblib|npy|pkl)$|kaggle\.json|\.env", t)], f"{len(tracked)} tracked files")

    (REP / "audit_results.json").write_text(json.dumps({"checks": checks, "post_hoc_sensitivity": post_hoc}, indent=1))
    for area, c in checks.items():
        for name, r in c.items():
            print("PASS" if r["pass"] else "FAIL", "|", area, "|", name, "|", r["detail"])
    failed = [name for c in checks.values() for name, r in c.items() if not r["pass"]]
    print(f"{sum(map(len, checks.values())) - len(failed)} met, {len(failed)} not met; post-hoc:", post_hoc["ap_change"])
    sys.exit(failed not in ([], [KNOWN_EXCEPTION]))  # any other failure is an error


if __name__ == "__main__":
    main()
