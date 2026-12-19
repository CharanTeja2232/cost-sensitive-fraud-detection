"""Phase 3: train the experiments listed in configs/experiment.yaml and score them on validation.

Every run uses its own process, so peak memory is per run. Logistic Regression and LightGBM runs
go in separate lanes (one of each at a time). The test split is never loaded here.

Usage: python -m src.train core ablation diagnostic     # groups, any order
       python -m src.train search                       # needs the core results
"""
from __future__ import annotations

import hashlib
import json
import resource
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.config import ROOT, load_config, set_runtime
from src.data import id_hash, load_split
from src.evaluate import evaluate
from src.features import make_preprocessor

RUNS = ROOT / "artifacts" / "runs"


def resolve(cfg: dict, name: str) -> dict:
    """Full specification of one experiment, including final hyperparameters."""
    ex = cfg["experiments"]
    group = next(g for g in ex if name in ex[g])
    spec = {"model": "lightgbm", "feature_set": "engineered", **(ex[group][name] or {})}
    if group == "search":
        ap = {w: json.loads((RUNS / f"lgbm_{w}.json").read_text())["validation"]["average_precision"]
              for w in ("unweighted", "weighted")}
        spec["weighted"] = ap["weighted"] > ap["unweighted"]
    params = {**cfg["models"][spec["model"]], **spec.pop("params", {})}
    return {"name": name, "group": group, **spec, "params": params}


def fit_logreg(spec, cfg, Ztr, ytr, *_):
    p = spec["params"]
    clf = LogisticRegression(**p, class_weight="balanced" if spec["weighted"] else None)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(Ztr, ytr)
    n = int(clf.n_iter_[0])
    return clf, {"converged": not any(issubclass(x.category, ConvergenceWarning) for x in w) and n < p["max_iter"],
                 "iterations": n, "max_iterations": p["max_iter"]}


def fit_lightgbm(spec, cfg, Ztr, ytr, Zva, yva, categorical):
    import lightgbm as lgb

    p = dict(spec["params"])
    patience = p.pop("early_stopping_rounds")
    ratio = float((ytr == 0).sum() / (ytr == 1).sum())
    clf = lgb.LGBMClassifier(**p, scale_pos_weight=ratio if spec["weighted"] else 1.0,
                             random_state=cfg["project"]["seed"], n_jobs=cfg["project"]["n_threads"],
                             deterministic=True, force_col_wise=True, verbose=-1, metric="None")
    clf.fit(Ztr, ytr, eval_set=[(Zva, yva)], categorical_feature=categorical,
            eval_metric=lambda y, s: ("ap", average_precision_score(y, s), True),
            callbacks=[lgb.early_stopping(patience, verbose=False)])
    return clf, {"best_iteration": int(clf.best_iteration_), "max_iterations": p["n_estimators"],
                 "stopped_early": clf.best_iteration_ + patience <= p["n_estimators"],
                 "scale_pos_weight": round(ratio, 3) if spec["weighted"] else 1.0}


def run(spec: dict) -> dict:
    cfg = load_config()
    set_runtime(cfg)
    label, idc = cfg["data"]["target_col"], cfg["data"]["id_col"]
    train, valid = load_split(cfg, "train"), load_split(cfg, "valid")
    ytr, yva = train.pop(label).to_numpy(), valid.pop(label).to_numpy()
    valid_ids = id_hash(valid[idc])

    clock = time.perf_counter
    pre = make_preprocessor(spec["model"], cfg, spec["feature_set"])
    t = clock()
    Ztr = pre.fit_transform(train)
    pre_fit_s = clock() - t
    del train
    t = clock()
    Zva = pre.transform(valid)
    pre_valid_s = clock() - t

    t = clock()
    fit = fit_logreg if spec["model"] == "logreg" else fit_lightgbm
    clf, status = fit(spec, cfg, Ztr, ytr, Zva, yva, pre[0].categorical_)
    train_s = clock() - t
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS
    t = clock()
    score = clf.predict_proba(Zva)[:, 1]
    predict_s = clock() - t

    RUNS.mkdir(parents=True, exist_ok=True)
    np.save(RUNS / f"{spec['name']}.npy", score)
    joblib.dump({"preprocessor": pre, "model": clf, "spec": spec}, RUNS / f"{spec['name']}.joblib", compress=3)
    n = len(yva)
    res = {**spec, "n_features": int(Ztr.shape[1]), "status": status,
           "output_meaning": "risk score (class-weighted, not a probability)" if spec["weighted"] else "uncalibrated probability estimate",
           "validation_ids_sha256": valid_ids, "validation_labels_sha256": hashlib.sha256(yva.astype(np.int8).tobytes()).hexdigest(),
           "validation": evaluate(yva, score, cfg["evaluation"]["precision_targets"]),
           "mean_validation_score": float(score.mean()),
           "train_average_precision": float(average_precision_score(ytr, clf.predict_proba(Ztr)[:, 1])),
           "time_s": {"preprocess_fit_train": pre_fit_s, "preprocess_valid": pre_valid_s, "train": train_s, "predict_valid": predict_s,
                      "inference_ms_per_1000_rows": (pre_valid_s + predict_s) / n * 1e6},
           "peak_memory_gib": peak, "saved_size_mib": (RUNS / f"{spec['name']}.joblib").stat().st_size / 2**20}
    (RUNS / f"{spec['name']}.json").write_text(json.dumps(res, indent=1))
    v = res["validation"]
    print(f"{spec['name']:22s} AP {v['average_precision']:.4f}  ROC-AUC {v['roc_auc']:.4f}  {status}  "
          f"train {train_s:.0f}s  peak {peak:.1f} GiB", flush=True)
    return res


def main(groups: list[str]) -> None:
    cfg = load_config()
    names = [n for g in groups for n in cfg["experiments"][g]]
    specs = [resolve(cfg, n) for n in names]
    lanes = {m: ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) for m in ("logreg", "lightgbm")}
    for f in [lanes[s["model"]].submit(run, s) for s in specs]:
        f.result()


if __name__ == "__main__":
    main(sys.argv[1:] or ["core", "ablation", "diagnostic"])
