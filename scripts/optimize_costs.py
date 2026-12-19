"""Phase 4: choose decision thresholds on saved validation scores and compare policies by simulated cost.

Loads the frozen models' validation scores (checksums verified) and never the models' training code
or the test split. Writes the "decision" section of reports/metrics.json and figures 11-13.
Usage: python -m scripts.optimize_costs
"""
from __future__ import annotations

import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

from scripts.eda_figures import FRAUD, LEGIT, MUTED  # shared plot style
from src.config import ROOT, load_config, set_runtime
from src.data import id_hash, load_manifest, load_split
from src.decision import APPROVE_ALL, FLAG_ALL, UNIT, cost_curve, evaluate_policy, optimal_threshold, reduction
from src.evaluate import threshold_for_precision
from src.train import RUNS

AQUA = "#00b894"
MODELS = {"selected_run": ("LightGBM (selected)", FRAUD), "restricted_run": ("LightGBM without C, D, V", AQUA), "baseline_run": ("Logistic Regression", LEGIT)}
BASELINES = ("approve_all", "flag_all", "default_0.5")
N_BOOT = 1000


def frozen_scores() -> dict[str, np.ndarray]:
    """Validation scores of the frozen models, after checking model and score files are unchanged."""
    frozen = json.loads((ROOT / "reports" / "frozen_models.json").read_text())["models"]
    out = {}
    for key, f in frozen.items():
        for ext, want in (("joblib", f["model_file_sha256"]), ("npy", f["validation_scores_sha256"])):
            if hashlib.sha256((RUNS / f"{f['run']}.{ext}").read_bytes()).hexdigest() != want:
                raise ValueError(f"{f['run']}.{ext} differs from the Phase 3 freeze")
        out[key] = np.load(RUNS / f"{f['run']}.npy").astype(float)
    return out


def thresholds(y, s, a, cfg) -> dict[str, float]:
    """Every policy threshold for one model. Uses only the rows passed in."""
    t = {"approve_all": APPROVE_ALL, "flag_all": FLAG_ALL, "default_0.5": 0.5}
    for c in cfg["cost"]["fp_cost_sensitivity"]:
        t[f"cost_optimal_fp{c:g}"] = optimal_threshold(y, s, a, c)
    for target in cfg["evaluation"]["precision_targets"].values():
        r = threshold_for_precision(y, s, target)
        t[f"precision_{int(round(target * 100))}"] = r["threshold"] if r["attained"] else None
    return t


def policy_table(y, s, a, t: dict, fp_cost: float) -> dict:
    """All policies at one false-alarm cost, with reductions against each named baseline."""
    names = ["approve_all", "flag_all", "default_0.5", f"cost_optimal_fp{fp_cost:g}", "precision_50", "precision_80"]
    rows = {n: evaluate_policy(y, s, a, t[n], fp_cost) for n in names if t[n] is not None}
    for r in rows.values():
        for b in BASELINES:
            r[f"reduction_vs_{b}"] = reduction(r["total_cost"], rows[b]["total_cost"])
    return rows


def weekly(y, s, a, week, t_frozen: float, fp_cost: float) -> dict:
    """Diagnostics only: how the frozen threshold compares with each week's own best in hindsight."""
    out = {}
    for w in np.unique(week):
        i, rest = week == w, week != w
        r = evaluate_policy(y[i], s[i], a[i], t_frozen, fp_cost)
        base = evaluate_policy(y[i], s[i], a[i], APPROVE_ALL, fp_cost)["total_cost"]
        own = optimal_threshold(y[i], s[i], a[i], fp_cost)
        own_cost = evaluate_policy(y[i], s[i], a[i], own, fp_cost)["total_cost"]
        loo = optimal_threshold(y[rest], s[rest], a[rest], fp_cost)
        loo_cost = evaluate_policy(y[i], s[i], a[i], loo, fp_cost)["total_cost"]
        out[int(w)] = {"n": int(i.sum()), "approve_all_cost": base, "cost_at_frozen": r["total_cost"], "reduction_at_frozen": reduction(r["total_cost"], base),
                       "precision": r["precision"], "recall": r["recall"], "share_flagged": r["flagged"] / int(i.sum()), "share_of_fraud_amount_caught": r["share_of_fraud_amount_caught"],
                       "own_best_threshold": own, "own_best_cost": own_cost, "extra_cost_vs_own_best": r["total_cost"] / own_cost - 1,
                       "threshold_from_other_weeks": loo, "cost_with_other_weeks_threshold": loo_cost, "reduction_with_other_weeks_threshold": reduction(loo_cost, base)}
    early, late = week <= 2, week > 2
    te = optimal_threshold(y[early], s[early], a[early], fp_cost)
    c = {k: evaluate_policy(y[late], s[late], a[late], t, fp_cost)["total_cost"] for k, t in (
        ("early_threshold", te), ("frozen_threshold", t_frozen), ("hindsight_best", optimal_threshold(y[late], s[late], a[late], fp_cost)), ("approve_all", APPROVE_ALL))}
    return {"weeks": out, "forward_check": {"threshold_from_weeks_1_2": te, "cost_on_weeks_3_5": c, "reduction_on_weeks_3_5": reduction(c["early_threshold"], c["approve_all"])}}


def bootstrap(y, s, a, day, t: float, fp_cost: float, seed: int) -> dict:
    """Resample whole days: spread of the re-chosen threshold, and of the cost reduction at the fixed one."""
    rows = [np.flatnonzero(day == d) for d in np.unique(day)]
    rng, ts, red = np.random.default_rng(seed), [], []
    for _ in range(N_BOOT):
        i = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
        ts.append(optimal_threshold(y[i], s[i], a[i], fp_cost))
        red.append(reduction(evaluate_policy(y[i], s[i], a[i], t, fp_cost)["total_cost"], float(a[i][y[i] == 1].sum())))
    return {"n_boot": N_BOOT, "threshold_ci95": np.percentile(ts, [2.5, 97.5]).tolist(), "reduction_vs_approve_all_ci95": np.percentile(red, [2.5, 97.5]).tolist()}


def near_optimal_range(y, s, a, fp_cost: float, slack: float) -> dict:
    """Thresholds around the optimum whose cost stays within `slack` of the minimum (one unbroken range)."""
    c = cost_curve(y, s, a, fp_cost)
    k, ok = int(np.argmin(c["cost_units"])), c["cost_units"] <= c["cost_units"].min() * (1 + slack)
    lo = hi = k
    while hi + 1 < len(ok) and ok[hi + 1]:
        hi += 1
    while lo > 1 and ok[lo - 1]:
        lo -= 1
    return {"slack": slack, "lowest_threshold": float(c["threshold"][hi]), "highest_threshold": float(c["threshold"][lo]),
            "flagged_range": [int(c["flagged"][lo]), int(c["flagged"][hi])]}


def save(fig, title, name, note):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.005, "Validation period (days 121–152). Simulated costs. " + note, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(ROOT / "reports" / "figures" / name, dpi=150, facecolor="white")
    plt.close(fig)


def figures(y, a, scores, T, res, fps):
    money = FuncFormatter(lambda v, _: f"{v / 1000:,.0f}K" if v else "0")
    base = float(a[y == 1].sum())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    s = scores["selected_run"]
    for c, col in zip(fps, (AQUA, FRAUD, LEGIT)):
        k = cost_curve(y, s, a, c)
        a1.plot(k["threshold"][1:], k["cost_units"][1:] / UNIT, color=col, lw=2, label=f"False alarm costs {c:g}")
        t = T["selected_run"][f"cost_optimal_fp{c:g}"]
        a1.plot(t, evaluate_policy(y, s, a, t, c)["total_cost"], "o", ms=10, color=col, mec="white", mew=1.5)
    a1.set_xscale("log")
    a1.set(xlim=(1e-5, 1), xlabel="Score threshold (log scale)", ylabel="Total simulated cost", title="Selected model: cost by threshold")
    for key, (lab, col) in MODELS.items():
        k = cost_curve(y, scores[key], a, 10)
        a2.plot(k["flagged"] / len(y), k["cost_units"] / UNIT, color=col, lw=2, label=lab)
        r = evaluate_policy(y, scores[key], a, T[key]["cost_optimal_fp10"], 10)
        a2.plot(r["flagged"] / len(y), r["total_cost"], "o", ms=10, color=col, mec="white", mew=1.5)
    a2.set(xlim=(0, 0.4), xlabel="Share of transactions flagged", title="All frozen models, false alarm costs 10")
    a2.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for ax, x, ha in ((a1, 4e-3, "left"), (a2, 0.395, "right")):
        ax.axhline(base, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
        ax.text(x, base * 1.015, f"approve all: {base / 1000:,.0f}K", color=MUTED, fontsize=9, ha=ha)
        ax.set_ylim(0, base * 1.6)
        ax.yaxis.set_major_formatter(money)
    a1.legend(loc="upper right")
    a2.legend(loc="lower right")
    save(fig, "Simulated cost against threshold", "11_cost_vs_threshold.png", "Dots mark the lowest-cost threshold")

    labels = {"approve_all": "Approve all", "flag_all": "Flag all", "default_0.5": "Threshold 0.5", "precision_80": "80% precision", "precision_50": "50% precision", "cost_optimal_fp10": "Cost-optimal"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True, sharey=True)
    for ax, (key, (lab, _)) in zip(axes, MODELS.items()):
        p = res[key]["policies"]["10"]
        yy = np.arange(len(labels))[::-1]
        m, f = (np.array([p[n][k] for n in labels]) for k in ("fraud_amount_missed", "false_positive_cost"))
        ax.barh(yy, m, color=FRAUD, height=0.55, edgecolor="white", lw=1, label="Missed fraud")
        ax.barh(yy, f, left=m, color=LEGIT, height=0.55, edgecolor="white", lw=1, label="False alarms")
        for i, v in zip(yy, m + f):
            ax.text(v + 12000, i, f"{v / 1000:,.0f}K", va="center", fontsize=9)
        ax.set_yticks(yy, labels.values())
        ax.set(title=lab, xlabel="Total simulated cost", xlim=(0, 1_000_000))
        ax.xaxis.set_major_formatter(money)
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="center right", bbox_to_anchor=(1, 0.45))
    save(fig, "Cost of each policy when a false alarm costs 10", "12_policy_costs.png", "")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.9))
    w = res["selected_run"]["weekly"]["weeks"]
    x = [int(k) for k in w]
    a1.plot(x, [v["own_best_threshold"] for v in w.values()], "o", color=LEGIT, ms=10, mec="white", mew=1.5, label="Best threshold for that week (hindsight)")
    t = T["selected_run"]["cost_optimal_fp10"]
    a1.axhline(t, color=FRAUD, lw=2, label=f"Frozen threshold ({t:.4f})")
    a1.set_yscale("log")
    a1.set(ylim=(t / 20, t * 20), xticks=x, xlabel="Week after training ends (week 5 is partial)", ylabel="Score threshold (log scale)", title="Selected model: threshold by week")
    a1.legend(loc="upper left")
    for key, (lab, col) in MODELS.items():
        a2.plot(x, [v["reduction_at_frozen"] for v in res[key]["weekly"]["weeks"].values()], "o-", color=col, lw=2, ms=8, mec="white", mew=1.5, label=lab)
    a2.set(ylim=(0, 1), xticks=x, xlabel="Week after training ends (week 5 is partial)", title="Cost reduction vs approve-all at each frozen threshold")
    a2.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a2.legend(loc="lower left")
    save(fig, "Threshold stability by week", "13_weekly_thresholds.png", "Diagnostic only: weekly results did not change the frozen thresholds. False alarm costs 10")


def main() -> None:
    cfg = load_config()
    set_runtime(cfg)
    d, m, seed = cfg["data"], load_manifest(), cfg["project"]["seed"]
    scores = frozen_scores()
    v = load_split(cfg, "valid", columns=[d["target_col"], d["amount_col"]])
    assert id_hash(v[d["id_col"]]) == m["splits"]["valid"]["id_sha256"]
    y, a = v[d["target_col"]].to_numpy(), v[d["amount_col"]].to_numpy()
    day = v[d["time_col"]].to_numpy() // 86400
    week = (v[d["time_col"]].to_numpy() - m["valid_start"]) // (7 * 86400) + 1
    fps, primary = cfg["cost"]["fp_cost_sensitivity"], cfg["cost"]["fp_cost_primary"]

    T = {k: thresholds(y, s, a, cfg) for k, s in scores.items()}
    res = {}
    for k, s in scores.items():
        t = T[k][f"cost_optimal_fp{primary:g}"]
        res[k] = {"thresholds": {n: (None if x is None or np.isinf(x) else x) for n, x in T[k].items()}, "distinct_scores": int(len(np.unique(s))),
                  "policies": {f"{c:g}": policy_table(y, s, a, T[k], c) for c in fps},
                  "weekly": weekly(y, s, a, week, t, primary), "bootstrap": bootstrap(y, s, a, day, t, primary, seed),
                  "near_optimal": near_optimal_range(y, s, a, primary, 0.10)}
        for rows in res[k]["policies"].values():  # JSON has no infinity
            for n, r in rows.items():
                r["threshold"] = None if np.isinf(r["threshold"]) else r["threshold"]
    top = np.sort(a[y == 1])[::-1]
    out = {"note": "Validation only. Simulated costs under a hypothetical cost model, not real losses or savings.",
           "cost_model": {"missed_fraud": "transaction amount", "false_positive_primary": primary, "false_positive_sensitivity": fps, "correct_decisions": 0},
           "rule": "flag when score >= threshold; thresholds minimise observed validation cost; equal costs use the highest threshold",
           "validation": {"n": len(y), "fraud": int(y.sum()), "fraud_amount": float(round(a[y == 1].sum(), 3)),
                          "share_of_fraud_amount_in_largest_10pct": float(top[: round(len(top) * 0.1)].sum() / top.sum())}, "models": res}
    f = ROOT / "reports" / "metrics.json"
    full = json.loads(f.read_text())
    full["decision"] = out
    f.write_text(json.dumps(full, indent=1))
    figures(y, a, scores, T, res, fps)

    pd.set_option("display.width", 250)
    cols = ["threshold", "tp", "fp", "fn", "tn", "precision", "recall", "fraud_amount_missed", "false_positive_cost", "total_cost", *[f"reduction_vs_{b}" for b in BASELINES]]
    print(out["validation"])
    for k in res:
        for c in res[k]["policies"]:
            print(f"\n{k} | false alarm {c}\n" + pd.DataFrame(res[k]["policies"][c]).T[cols].astype(float).round(4).to_string())
        print(pd.DataFrame(res[k]["weekly"]["weeks"]).T.round(4).to_string(), res[k]["weekly"]["forward_check"], res[k]["bootstrap"], res[k]["near_optimal"], sep="\n")


if __name__ == "__main__":
    main()
