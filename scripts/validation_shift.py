"""Phase 3: weekly validation performance, input shift since training, and score calibration.

Uses training and validation data only. Writes artifacts/validation_shift.json, which
scripts.compare_models merges into reports/metrics.json.
Usage: python -m scripts.validation_shift
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.eda import ENTITY
from src.config import ROOT, load_config, set_runtime
from src.data import load_manifest, load_split
from src.evaluate import at_threshold, threshold_for_precision
from src.train import RUNS

BANDS = [0, .01, .05, .1, .3, .5, .8, 1.0000001]


def psi(ref: pd.Series, new: pd.Series) -> float:
    """Population stability index over 10 training-quantile bins plus a missing bin.

    Common rule of thumb: below 0.1 little shift, 0.1-0.25 moderate, above 0.25 large.
    """
    edges = np.unique(np.nanquantile(ref, np.linspace(0, 1, 11)))[1:-1]

    def share(x):
        x = x.to_numpy(float)
        ok = ~np.isnan(x)
        n = np.bincount(np.searchsorted(edges, x[ok], side="right"), minlength=len(edges) + 1)
        return np.maximum(np.r_[n, (~ok).sum()] / len(x), 1e-4)
    a, b = share(ref), share(new)
    return float(((b - a) * np.log(b / a)).sum())


def calibration(y: np.ndarray, s: np.ndarray) -> dict:
    g = pd.DataFrame({"y": y, "s": s}).groupby(pd.cut(s, BANDS, right=False), observed=True)
    return {"mean_score": float(s.mean()), "fraud_rate": float(y.mean()),
            "bands": [{"band": f"{k.left:g}-{min(k.right, 1):g}", "n": len(d), "mean_score": float(d.s.mean()), "fraud_rate": float(d.y.mean())} for k, d in g]}


def main() -> None:
    cfg = load_config()
    set_runtime(cfg)
    sel, m = cfg["selection"], load_manifest()
    bundle = joblib.load(RUNS / f"{sel['selected_run']}.joblib")
    pre, clf = bundle["preprocessor"], bundle["model"]
    gain = pd.Series(clf.booster_.feature_importance("gain"), index=clf.feature_name_).sort_values(ascending=False)
    numeric = [c for c in gain.index if c in pre[0].raw_numeric_][:15]
    cols = ["isFraud", "ProductCD", "card1", "has_identity", "TransactionAmt", *ENTITY, *numeric]
    cols = list(dict.fromkeys(cols))
    train, valid = load_split(cfg, "train", columns=cols), load_split(cfg, "valid", columns=cols)
    runs = {"selected": sel["selected_run"], "restricted": sel["restricted_run"], "logreg": sel["baseline_run"]}
    score = {k: np.load(RUNS / f"{r}.npy") for k, r in runs.items()}
    y = valid.isFraud.to_numpy()
    t80 = threshold_for_precision(y, score["selected"], 0.8)["threshold"]

    week = ((valid.TransactionDT - m["valid_start"]) // (7 * 86400) + 1).to_numpy()
    last28 = train[train.TransactionDT >= m["valid_start"] - 28 * 86400]
    seen = set(train.card1)

    def card_group(d):  # rough card proxy from Phase 1; analysis only, never a model input
        return d[ENTITY].astype(object).where(d[ENTITY].notna(), "NA").astype(str).agg("|".join, axis=1)
    recent = set(card_group(last28[last28.isFraud == 1]))
    linked = card_group(valid).isin(recent).to_numpy()
    out = {}
    for w in np.unique(week):
        i = week == w
        v = valid[i]
        shift = {c: psi(train[c], v[c]) for c in numeric}
        a = at_threshold(y[i], score["selected"][i], t80)
        out[int(w)] = {"n": int(i.sum()), "fraud": int(y[i].sum()), "prevalence": float(y[i].mean()), "days": round(float((v.TransactionDT.max() - v.TransactionDT.min()) / 86400), 1),
                       **{f"ap_{k}": float(average_precision_score(y[i], s[i])) for k, s in score.items()},
                       "roc_auc_selected": float(roc_auc_score(y[i], score["selected"][i])),
                       "precision_at_overall_80_threshold": a["precision"], "recall_at_overall_80_threshold": a["recall"],
                       "share_product_W": float((v.ProductCD == "W").mean()), "share_product_C": float((v.ProductCD == "C").mean()),
                       "share_fraud_product_W": float((v.ProductCD[y[i] == 1] == "W").mean()),
                       "share_of_fraud_linked_to_recent_training_fraud": float(linked[i & (y == 1)].mean()),
                       "ap_selected_linked": float(average_precision_score(y[i & linked], score["selected"][i & linked])),
                       "ap_selected_not_linked": float(average_precision_score(y[i & ~linked], score["selected"][i & ~linked])),
                       "prevalence_linked": float(y[i & linked].mean()), "prevalence_not_linked": float(y[i & ~linked].mean()),
                       "median_amount": float(v.TransactionAmt.median()), "share_card1_unseen": float((~v.card1.isin(seen)).mean()),
                       "psi_max": max(shift.items(), key=lambda t: t[1]), "psi_median": float(np.median(list(shift.values())))}
    ref = {"prevalence": float(train.isFraud.mean()), "prevalence_last_28_days": float(last28.isFraud.mean()),
           "share_product_W": float((train.ProductCD == "W").mean()), "share_product_C": float((train.ProductCD == "C").mean()),
           "share_fraud_product_W": float((train.ProductCD[train.isFraud == 1] == "W").mean()), "median_amount": float(train.TransactionAmt.median())}
    by_prod = {p: {int(w): float(average_precision_score(y[k], score["selected"][k])) for w in np.unique(week)
                   if y[k := (week == w) & (valid.ProductCD == p).to_numpy()].sum() >= 20} for p in ("C", "W")}
    res = {"threshold_note": "Precision and recall use one threshold, chosen on all of validation for 80% precision.",
           "training_reference": ref, "weeks": out, "selected_ap_by_product_and_week": by_prod, "psi_features": numeric,
           "calibration": {k: calibration(y, s) for k, s in {**score, "lgbm_weighted": np.load(RUNS / "lgbm_weighted.npy"), "logreg_weighted": np.load(RUNS / "logreg_weighted.npy")}.items()}}
    (ROOT / "artifacts" / "validation_shift.json").write_text(json.dumps(res, indent=1))
    print(pd.DataFrame(out).T.to_string())
    print(ref, by_prod, sep="\n")
    for k, c in res["calibration"].items():
        print(k, round(c["mean_score"], 4), [(b["band"], b["n"], round(b["mean_score"], 3), round(b["fraud_rate"], 3)) for b in c["bands"]])


if __name__ == "__main__":
    main()
