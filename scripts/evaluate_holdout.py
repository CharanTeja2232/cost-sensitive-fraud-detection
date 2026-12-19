"""Phase 5, step 2: metrics, frozen policies, intervals, weekly results and error analysis.

Works only from saved predictions and frozen thresholds. Nothing is fitted or chosen here.
`valid` is a rehearsal that must reproduce the Phase 3 and 4 numbers; `test` is the final evaluation.
Usage: python -m scripts.evaluate_holdout valid|test
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.freeze_models import ROLES
from scripts.score_split import ACCESS, PRED, sha_file
from src.config import ROOT, load_config, set_runtime
from src.data import load_manifest, load_split
from src.decision import APPROVE_ALL, FLAG_ALL, evaluate_policy, reduction, to_units
from src.evaluate import paired_day_bootstrap

KEYS = list(ROLES)
PAIRS = [("selected_run", "baseline_run"), ("selected_run", "restricted_run"), ("restricted_run", "baseline_run")]
BASELINES = ("approve_all", "flag_all", "default_0.5")
AMOUNT_BANDS = [0, 25, 50, 100, 250, 1000, np.inf]
N_BOOT = 2000


def frozen_thresholds() -> dict:
    t = json.loads((ROOT / "reports" / "frozen_decision.json").read_text())["content"]["thresholds"]
    return {k: {**t[k], "approve_all": APPROVE_ALL, "flag_all": FLAG_ALL} for k in KEYS}


def policies(y, s, a, t: dict, fps) -> dict:
    """Every frozen policy at every false-alarm cost, with reductions against the named baselines."""
    out = {}
    for c in fps:
        names = ["approve_all", "flag_all", "default_0.5", "precision_80", "precision_50", f"cost_optimal_fp{c:g}"]
        rows = {n: evaluate_policy(y, s, a, t[n], c) for n in names}
        for r in rows.values():
            r |= {f"reduction_vs_{b}": reduction(r["total_cost"], rows[b]["total_cost"]) for b in BASELINES}
            r["threshold"] = None if np.isinf(r["threshold"]) else r["threshold"]
        out[f"{c:g}"] = rows
    return out


def daily_cost(y, s, a, t: float, fp_cost: float, di: np.ndarray) -> np.ndarray:
    """Exact policy cost per day, in thousandths."""
    flag = s >= t
    c = np.where((y == 1) & ~flag, to_units(a), 0) + np.where((y == 0) & flag, int(to_units(fp_cost)), 0)
    return np.bincount(di, weights=c.astype(float))


def cost_bootstrap(y, a, day, scores: dict, T: dict, fps, seed: int) -> dict:
    """Paired day bootstrap of cost reductions. Thresholds stay fixed; all policies share the same days."""
    di = np.unique(day, return_inverse=True)[1]
    k = di.max() + 1
    W = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=N_BOOT).astype(float)

    def ci(v):
        return [float(x) for x in np.percentile(v, [2.5, 97.5])]
    out = {}
    for c in fps:
        boot = {m: W @ daily_cost(y, s, a, T[m][f"cost_optimal_fp{c:g}"], c, di) for m, s in scores.items()}
        none = W @ daily_cost(y, scores[KEYS[0]], a, APPROVE_ALL, c, di)
        out[f"{c:g}"] = {"vs_approve_all": {m: ci(1 - boot[m] / none) for m in scores},
                         "vs_default_0.5": {m: ci(1 - boot[m] / (W @ daily_cost(y, s, a, 0.5, c, di))) for m, s in scores.items()},
                         "model_vs_model": {f"{p} vs {q}": ci(1 - boot[p] / boot[q]) for p, q in PAIRS}}
    return out


def segments(y, flag, a, group: pd.Series) -> dict:
    """Where errors fall: missed fraud and false alarms per group."""
    d = pd.DataFrame({"y": y, "flag": flag, "a": a, "g": group.to_numpy()})
    out = {}
    for g, x in d.groupby("g", observed=True, sort=True):
        f, l = x[x.y == 1], x[x.y == 0]
        out[str(g)] = {"n": len(x), "fraud": len(f), "prevalence": float(x.y.mean()), "missed": int((~f.flag).sum()), "miss_rate": float((~f.flag).mean()) if len(f) else None,
                       "fraud_amount": float(f.a.sum()), "missed_amount": float(f.a[~f.flag].sum()), "false_alarms": int(l.flag.sum()), "false_alarm_rate": float(l.flag.mean()) if len(l) else None,
                       "precision": float(x.y[x.flag].mean()) if x.flag.any() else None}
    return out


def bands(a) -> pd.Series:
    names = ["under 25", "25-50", "50-100", "100-250", "250-1,000", "1,000 and over"]
    return pd.Series(pd.cut(a, AMOUNT_BANDS, right=False, labels=names))


def run(split: str) -> dict:
    cfg = load_config()
    set_runtime(cfg)
    d, m, seed = cfg["data"], load_manifest(), cfg["project"]["seed"]
    fps, primary = cfg["cost"]["fp_cost_sensitivity"], cfg["cost"]["fp_cost_primary"]
    f = PRED / f"{split}.parquet"
    if split == "test":
        assert sha_file(f) == json.loads(ACCESS.read_text())["predictions_sha256"], "saved test predictions were altered"
    p = pd.read_parquet(f)
    v = load_split(cfg, split, columns=[d["target_col"], d["amount_col"], "ProductCD"])
    assert (p[d["id_col"]].to_numpy() == v[d["id_col"]].to_numpy()).all()  # same transactions, same order, for all models
    y, a, dt = v[d["target_col"]].to_numpy(), v[d["amount_col"]].to_numpy(), v[d["time_col"]].to_numpy()
    day, start = dt // 86400, m["valid_start"] if split == "valid" else m["test_start"]
    week = (dt - start) // (7 * 86400) + 1
    S, T = {k: p[k].to_numpy() for k in KEYS}, frozen_thresholds()
    opt = f"cost_optimal_fp{primary:g}"

    res = {"split": split, "n": len(y), "fraud": int(y.sum()), "prevalence": float(y.mean()), "fraud_amount": float(round(a[y == 1].sum(), 3)),
           "days_after_training_ended": [round((dt.min() - m["valid_start"]) / 86400, 1), round((dt.max() - m["valid_start"]) / 86400, 1)], "models": {}}
    for k, s in S.items():
        wk = {}
        for w in np.unique(week):
            i = week == w
            r = evaluate_policy(y[i], s[i], a[i], T[k][opt], primary)
            p80 = evaluate_policy(y[i], s[i], a[i], T[k]["precision_80"], primary)
            wk[int(w)] = {"n": int(i.sum()), "days": round(float((dt[i].max() - dt[i].min()) / 86400), 1), "fraud": int(y[i].sum()), "prevalence": float(y[i].mean()),
                          "average_precision": float(average_precision_score(y[i], s[i])), "roc_auc": float(roc_auc_score(y[i], s[i])), "precision": r["precision"], "recall": r["recall"],
                          "share_flagged": r["flagged"] / int(i.sum()), "reduction_vs_approve_all": reduction(r["total_cost"], float(to_units(a[i][y[i] == 1]).sum()) / 1000),
                          "precision_at_80_threshold": p80["precision"], "recall_at_80_threshold": p80["recall"]}
        flag = s >= T[k][opt]
        res["models"][k] = {"average_precision": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)), "mean_score": float(s.mean()),
                            "policies": policies(y, s, a, T[k], fps), "weekly": wk,
                            "errors_at_primary_policy": {"amount": segments(y, flag, a, bands(a)), "product": segments(y, flag, a, v["ProductCD"]), "week": segments(y, flag, a, pd.Series(week))}}
    boot = paired_day_bootstrap(y, day, S, PAIRS, N_BOOT, seed)
    res["bootstrap"] = {"average_precision": boot, "cost_reduction": cost_bootstrap(y, a, day, S, T, fps, seed)}
    s = S["selected_run"]
    miss = np.sort(a[(y == 1) & (s < T["selected_run"][opt])])[::-1]
    res["missed_fraud_concentration"] = {"missed": len(miss), "share_of_missed_amount_in_largest_10pct": float(miss[: max(1, round(len(miss) * .1))].sum() / miss.sum()), "largest": miss[:5].tolist()}
    return res


def main(split: str) -> None:
    res = run(split)
    if split == "valid":  # rehearsal: must equal what Phases 3 and 4 reported
        J = json.loads((ROOT / "reports" / "metrics.json").read_text())
        cfg = load_config()
        for k in KEYS:
            old = J["validation"]["models"][cfg["selection"][k]]["validation"]
            for x in ("average_precision", "roc_auc"):  # Logistic Regression scores were first summed in 32-bit (4e-11 apart)
                assert abs(old[x] - res["models"][k][x]) < 1e-9, (k, x)
            for c, rows in J["decision"]["models"][k]["policies"].items():
                for n, r in rows.items():
                    assert all(res["models"][k]["policies"][c][n][x] == r[x] for x in r), (k, c, n)
        (ROOT / "artifacts" / "rehearsal_valid.json").write_text(json.dumps(res, indent=1))
        print("Rehearsal reproduces every Phase 3 and Phase 4 validation number.")
        return
    (ROOT / "reports" / "test_results.json").write_text(json.dumps(res, indent=1))
    print("wrote reports/test_results.json")


if __name__ == "__main__":
    main(sys.argv[1])
