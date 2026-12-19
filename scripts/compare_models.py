"""Phase 3: compare all trained runs on the same validation transactions.

Never loads the test split. Two independent parts, so they can run at the same time:
  python -m scripts.compare_models importance <run>   # -> artifacts/importance_<run>.json
  python -m scripts.compare_models report <run>       # -> reports/metrics.json ("validation") and figures 07-09
"""
from __future__ import annotations

import hashlib
import json
import re
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import average_precision_score

from scripts.eda import ENTITY
from scripts.eda_figures import FRAUD, GREY, INK, LEGIT, MUTED  # shared plot style
from src.config import ROOT, load_config, set_runtime
from src.data import load_manifest, load_split
from src.evaluate import _cumulative, evaluate, paired_day_bootstrap
from src.train import RUNS

AQUA = "#00b894"
PAIRS = [("lgbm_unweighted", "logreg_unweighted"), ("lgbm_weighted", "lgbm_unweighted"), ("logreg_weighted", "logreg_unweighted"),
         ("lgbm_unweighted", "lgbm_raw"), ("lgbm_unweighted", "lgbm_no_frequency"), ("lgbm_s3_leaves255", "lgbm_restricted_matched"),
         ("lgbm_restricted_matched", "logreg_unweighted"), ("lgbm_s3_leaves255", "logreg_unweighted"), ("logreg_unweighted", "logreg_raw"), ("lgbm_unweighted", "lgbm_restricted"),
         ("lgbm_restricted", "logreg_unweighted"), ("lgbm_additive", "logreg_unweighted"), ("lgbm_unweighted", "lgbm_additive")]


def feature_group(c: str, engineered: list[str]) -> str:
    if c in engineered:
        return "Engineered features"
    if m := re.fullmatch(r"([CDMV])\d+", c):
        return {"C": "C (counts)", "D": "D (time gaps)", "M": "M (matches)", "V": "V (provider-built)"}[m.group(1)]
    if c.startswith("id_") or c.startswith("Device"):
        return "Identity and device"
    if c.startswith("card"):
        return "Card"
    if c.endswith("emaildomain"):
        return "Email domain"
    if c.startswith(("addr", "dist")):
        return "Address and distance"
    return {"TransactionAmt": "Amount", "ProductCD": "Product"}[c]


def importance(name: str, valid: pd.DataFrame, y: np.ndarray, seed: int) -> dict:
    """Gain per feature, and the validation AP lost when a whole group of features is shuffled."""
    b = joblib.load(RUNS / f"{name}.joblib")
    pre, clf = b["preprocessor"], b["model"]
    Z = pre.transform(valid)
    gain = pd.Series(clf.booster_.feature_importance("gain", iteration=clf.best_iteration_), index=Z.columns)
    groups = pd.Series({c: feature_group(c, pre[0].engineered_) for c in Z})
    base = average_precision_score(y, clf.predict_proba(Z)[:, 1])
    rng, out = np.random.default_rng(seed), {}
    for g, cols in groups.groupby(groups).groups.items():
        drops = []
        for _ in range(3):
            S = Z.copy()
            S[list(cols)] = Z[list(cols)].iloc[rng.permutation(len(Z))].set_axis(Z.index)  # rows of the group move together
            drops.append(base - average_precision_score(y, clf.predict_proba(S)[:, 1]))
        out[g] = {"n_features": len(cols), "ap_drop_mean": float(np.mean(drops)), "ap_drop_min": min(drops), "ap_drop_max": max(drops),
                  "gain_share": float(gain[list(cols)].sum() / gain.sum())}
    top = (gain / gain.sum()).sort_values(ascending=False).head(20)
    return {"model": name, "top_gain_share": top.to_dict(), "groups": dict(sorted(out.items(), key=lambda t: -t[1]["ap_drop_mean"]))}


def breakdown(y: pd.Series, group: pd.Series, scores: dict, names: list[str]) -> dict:
    return {str(k): {"n": len(i), "fraud": int(y[i].sum()), "prevalence": float(y[i].mean()),
                     **{m: float(average_precision_score(y[i], scores[m][i])) for m in names}}
            for k, i in y.groupby(group).groups.items()}


def card_history(train: pd.DataFrame, valid: pd.DataFrame) -> pd.Series:
    """Was this rough card group seen in training, and did it have fraud there? Analysis only, never an input."""
    def key(d):
        return d[ENTITY].astype(object).where(d[ENTITY].notna(), "NA").astype(str).agg("|".join, axis=1)
    past = key(valid).map(train.isFraud.groupby(key(train)).sum())
    return pd.Series(np.select([past.isna(), past == 0], ["not seen in training", "seen, no training fraud"], "seen, had training fraud"), index=valid.index)


def save(fig, title, name, note):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.005, "Validation period (days 121–152). " + note, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(ROOT / "reports" / "figures" / name, dpi=150, facecolor="white")
    plt.close(fig)


def plots(y, scores, res, imp, chosen, shift, restricted):
    prev = y.mean()
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for k, lab, c in ((chosen, "LightGBM (selected)", FRAUD), (restricted, "LightGBM without C, D, V", AQUA),
                      ("logreg_unweighted", "Logistic Regression", LEGIT)):
        _, tp, n = _cumulative(y, scores[k])
        keep = n >= 20  # precision of the first few transactions is too noisy to draw
        ax.plot((tp / y.sum())[keep], (tp / n)[keep], color=c, lw=2, label=f"{lab}: AP {res[k]['validation']['average_precision']:.3f}")
    ax.axhline(prev, color=GREY, lw=2, label=f"No-skill: AP {prev:.3f}")
    for t in (0.8, 0.5):
        ax.axhline(t, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
        ax.text(1.0, t + 0.012, f"{t:.0%} precision target", ha="right", fontsize=9, color=MUTED)
    ax.set(xlabel="Recall (share of fraud caught)", ylabel="Precision (share of flags that are fraud)", xlim=(0, 1), ylim=(0, 1.02))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.75))
    save(fig, "Precision-recall curves", "07_pr_curves.png", "Curves start once 20 transactions are flagged")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6))
    g = pd.DataFrame(imp["groups"]).T.sort_values("ap_drop_mean")
    a1.barh(g.index, g.ap_drop_mean, color=LEGIT, height=0.55)
    a1.hlines(range(len(g)), g.ap_drop_min, g.ap_drop_max, color=INK, lw=1.5)
    a1.set_yticks(range(len(g)), [f"{i} ({int(n)})" for i, n in g.n_features.items()])
    a1.set(title="AP lost when a feature group is shuffled", xlabel="Drop in validation AP")
    t = pd.Series(imp["top_gain_share"]).head(15)[::-1]
    a2.barh(t.index, t.values, color=LEGIT, height=0.55)
    a2.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a2.set(title="Top 15 features by share of training gain", xlabel="Share of total gain")
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
    save(fig, "What the selected LightGBM model relies on", "08_feature_importance.png",
         "Left: number of features in brackets; black line = range over 3 shuffles. Gain favours features with many distinct values")

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    labels = {"lgbm_s3_leaves255 - logreg_unweighted": "Selected LightGBM vs Logistic Regression", "lgbm_unweighted - lgbm_additive": "LightGBM: interactions vs none",
              "lgbm_additive - logreg_unweighted": "Additive trees vs Logistic Regression",
              "lgbm_s3_leaves255 - lgbm_restricted_matched": "Selected LightGBM: with vs without C, D, V",
              "lgbm_restricted_matched - logreg_unweighted": "LightGBM without C, D, V vs Logistic Regression",
              "lgbm_unweighted - lgbm_no_frequency": "LightGBM: with vs without count features",
              "lgbm_unweighted - lgbm_raw": "LightGBM: engineered vs raw features", "logreg_unweighted - logreg_raw": "Logistic Regression: engineered vs raw",
              "lgbm_weighted - lgbm_unweighted": "LightGBM: weighted vs unweighted", "logreg_weighted - logreg_unweighted": "Logistic Regression: weighted vs unweighted"}
    d = res["_bootstrap"]["differences"]
    for i, (k, lab) in enumerate(reversed(labels.items())):
        ax.hlines(i, *d[k]["ci95"], color=LEGIT, lw=2)
        ax.plot(d[k]["diff"], i, "o", ms=8, color=LEGIT, mec="white", mew=1.5)
    ax.set_yticks(range(len(labels)), list(labels.values())[::-1])
    ax.axvline(0, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Difference in validation AP (first minus second)")
    save(fig, "Which modelling choices changed Average Precision", "09_ap_differences.png", "Lines: 95% intervals from resampling whole days")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    w = pd.DataFrame(shift["weeks"]).T
    cal = shift["calibration"]
    for k, lab, c in (("selected", "LightGBM (selected)", FRAUD), ("restricted", "LightGBM without C, D, V", AQUA), ("logreg", "Logistic Regression", LEGIT)):
        a1.plot(w.index.astype(int), w[f"ap_{k}"].astype(float), "o-", color=c, lw=2, ms=8, mec="white", mew=1.5, label=lab)
        b = pd.DataFrame(cal[k]["bands"])
        a2.plot(b.mean_score, b.fraud_rate, "o-", color=c, lw=2, ms=8, mec="white", mew=1.5, label=lab)
    a1.set(title="Average Precision by validation week", xlabel="Week after training ends (week 5 is partial)", ylabel="Average Precision", ylim=(0, 1), xticks=range(1, 6))
    a1.legend(loc="lower left")
    a2.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
    a2.text(0.98, 0.05, "Dashed line: score equals fraud rate", color=MUTED, fontsize=9, ha="right")
    a2.set(title="Average score vs actual fraud rate, by score band", xlabel="Average score in band", ylabel="Actual fraud rate", xlim=(0, 1), ylim=(0, 1))
    save(fig, "Performance fades after training ends, and LightGBM scores are not probabilities", "10_weekly_and_calibration.png", "Right: above the dashed line, the score understates risk")


def main() -> None:
    part, chosen = sys.argv[1:3]
    cfg = load_config()
    set_runtime(cfg)
    m, seed = load_manifest(), cfg["project"]["seed"]
    imp_file = ROOT / "artifacts" / f"importance_{chosen}.json"
    if part == "importance":
        v = load_split(cfg, "valid")
        imp_file.write_text(json.dumps(importance(chosen, v, v.isFraud.to_numpy(), seed), indent=1))
        return
    valid = load_split(cfg, "valid")
    y, day = valid.isFraud.to_numpy(), valid.TransactionDT.to_numpy() // 86400
    label_hash = hashlib.sha256(y.astype(np.int8).tobytes()).hexdigest()
    res = {p.stem: json.loads(p.read_text()) for p in sorted(RUNS.glob("*.json"))}
    for k, r in res.items():  # every model must have been scored on exactly these transactions
        assert r["validation_ids_sha256"] == m["splits"]["valid"]["id_sha256"] and r["validation_labels_sha256"] == label_hash, k
    scores = {k: np.load(RUNS / f"{k}.npy") for k in res}

    train = load_split(cfg, "train", columns=["isFraud", *ENTITY])
    tr = train.isFraud.mean()
    noskill = evaluate(y, np.full(len(y), tr), cfg["evaluation"]["precision_targets"])
    candidates = [k for k, r in res.items() if r["group"] in ("core", "search")]
    best = max(candidates, key=lambda k: res[k]["validation"]["average_precision"])
    pairs = [p for p in PAIRS if set(p) <= set(res)] + [(k, "lgbm_unweighted") for k in res if res[k]["group"] == "search"]
    boot = paired_day_bootstrap(y, day, scores, pairs, 1000, seed)

    restricted = cfg["selection"]["restricted_run"]
    names = list(dict.fromkeys((chosen, restricted, "lgbm_unweighted", "lgbm_additive", "logreg_unweighted")))
    yy = valid.isFraud
    by = {"product": breakdown(yy, valid.ProductCD, scores, names),
          "week": breakdown(yy, (valid.TransactionDT - m["valid_start"]) // (7 * 86400) + 1, scores, names),
          "card_history": breakdown(yy, card_history(train, valid), scores, names)}
    imp = json.loads(imp_file.read_text())
    shift = json.loads((ROOT / "artifacts" / "validation_shift.json").read_text())
    for r in res.values():
        r["output_meaning"] = "risk score (class-weighted)" if r["weighted"] else "risk score (uncalibrated)"
    out = {"note": "Validation only. These numbers are optimistic: validation also drove early stopping and model selection.",
           "same_transactions_for_all_models": True, "no_skill": {"constant_score": float(tr), **noskill},
           "highest_ap_candidate": best, "selected": chosen, "models": res, "bootstrap": boot, "ap_by": by, "weekly_shift_and_calibration": shift, "importance": imp}
    f = ROOT / "reports" / "metrics.json"
    full = json.loads(f.read_text()) if f.exists() else {}
    full["validation"] = out
    f.write_text(json.dumps(full, indent=1))
    plots(y, scores, {**res, "_bootstrap": boot}, imp, chosen, shift, restricted)

    rows = {k: {"AP": r["validation"]["average_precision"], "lo": boot["ap_ci95"][k][0], "hi": boot["ap_ci95"][k][1], "AUC": r["validation"]["roc_auc"],
                "train_AP": r["train_average_precision"], **{f"R@{t}": r["validation"][f"precision_target_{t}"].get("recall") for t in (80, 50)},
                "P.5": r["validation"]["at_0.5"]["precision"], "R.5": r["validation"]["at_0.5"]["recall"], "F1.5": r["validation"]["at_0.5"]["f1"],
                "train_s": r["time_s"]["train"], "GiB": r["peak_memory_gib"]} for k, r in res.items()}
    print(pd.DataFrame(rows).T.sort_values("AP", ascending=False).astype(float).round(4).to_string())
    for k, v in boot["differences"].items():
        print(f"{k:45s} {v['diff']:+.4f}  [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    for k, v in by.items():
        print(k, pd.DataFrame(v).T.astype(float).round(3).to_string(), sep="\n")
    print(pd.DataFrame(imp["groups"]).T.round(4).to_string())
    print("best candidate:", best, "| selected:", chosen)


if __name__ == "__main__":
    main()
