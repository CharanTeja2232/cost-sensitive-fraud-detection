"""Write reports/validation_report.md. Every table is generated from reports/metrics.json."""
from __future__ import annotations

import json

from src.config import ROOT

V = json.loads((ROOT / "reports" / "metrics.json").read_text())["validation"]
M, D, CI = V["models"], V["bootstrap"]["differences"], V["bootstrap"]["ap_ci95"]
SHIFT = V["weekly_shift_and_calibration"]
NAMES = {"lgbm_s3_leaves255": "**LightGBM, 255 leaves (selected)**", "lgbm_weighted": "LightGBM, class-weighted", "lgbm_s5_slow": "LightGBM, 127 leaves, slower learning",
         "lgbm_s2_leaves127": "LightGBM, 127 leaves", "lgbm_no_frequency": "LightGBM, no count features", "lgbm_raw": "LightGBM, raw features",
         "lgbm_unweighted": "LightGBM, default settings", "lgbm_s4_regularized": "LightGBM, more regularized", "lgbm_s1_leaves31": "LightGBM, 31 leaves",
         "lgbm_restricted_matched": "**LightGBM without C, D, V (frozen)**", "lgbm_additive": "LightGBM, additive (diagnostic)",
         "logreg_unweighted": "**Logistic Regression (frozen)**", "logreg_raw": "Logistic Regression, raw features",
         "lgbm_restricted": "LightGBM without C, D, V, default settings", "logreg_weighted": "Logistic Regression, class-weighted"}


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def pct(x, n=1):
    return "–" if x is None else f"{100 * x:.{n}f}%"


def diff(k):
    d = D[k]
    return f"{d['diff']:+.4f}", f"{d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}"


order = sorted(M, key=lambda k: -M[k]["validation"]["average_precision"])
ns = V["no_skill"]
main = table(["Model", "AP", "95% interval", "ROC-AUC", "Precision at 0.5", "Recall at 0.5", "F1 at 0.5", "Recall at 80% precision", "Recall at 50% precision"],
             [[NAMES[k], f"**{(v := M[k]['validation'])['average_precision']:.4f}**", f"{CI[k][0]:.3f}–{CI[k][1]:.3f}", f"{v['roc_auc']:.4f}", pct(v["at_0.5"]["precision"]),
               pct(v["at_0.5"]["recall"]), f"{v['at_0.5']['f1']:.3f}", pct(v["precision_target_80"]["recall"]), pct(v["precision_target_50"]["recall"])] for k in order]
             + [["No-skill (constant score)", f"{ns['average_precision']:.4f}", "–", "0.5000", "– (nothing flagged)", "0.0%", "0.000", "Not attainable", "Not attainable"]])
conf = []
for k in ("lgbm_s3_leaves255", "lgbm_restricted_matched", "logreg_unweighted", "lgbm_weighted", "logreg_weighted"):
    for key, lab in (("at_0.5", "0.5"), ("precision_target_80", "80% precision"), ("precision_target_50", "50% precision")):
        a = M[k]["validation"][key]
        conf.append([NAMES[k].replace("*", ""), lab, f"{a['threshold']:.4f}", f"{a['tp']:,}", f"{a['fp']:,}", f"{a['fn']:,}", f"{a['tn']:,}", pct(a["precision"]), pct(a["recall"])])
conf.append(["No-skill", "0.5", "0.5000", 0, 0, f"{ns['at_0.5']['fn']:,}", f"{ns['at_0.5']['tn']:,}", "–", "0.0%"])
confusion = table(["Model", "Threshold rule", "Threshold", "Fraud caught (TP)", "False alarms (FP)", "Fraud missed (FN)", "Correctly passed (TN)", "Precision", "Recall"], conf)
abl = table(["Question", "Comparison (same hyperparameters)", "AP difference", "95% interval", "Reading"], [
    ["Do all 10 engineered features help LightGBM?", "Engineered − raw", *diff("lgbm_unweighted - lgbm_raw"), "No measurable effect"],
    ["Do the 6 category-count features help LightGBM?", "Engineered − engineered without counts", *diff("lgbm_unweighted - lgbm_no_frequency"), "No measurable effect"],
    ["Do engineered features help Logistic Regression?", "Engineered − raw", *diff("logreg_unweighted - logreg_raw"), "Small; not distinguishable from zero"],
    ["How much depends on C, D and V? (selected settings)", "Full − restricted", *diff("lgbm_s3_leaves255 - lgbm_restricted_matched"), "Very large"],
    ["Same, default settings", "Full − restricted", *diff("lgbm_unweighted - lgbm_restricted"), "Very large"],
    ["Does class weighting help LightGBM?", "Weighted − unweighted", *diff("lgbm_weighted - lgbm_unweighted"), "Small gain, about 4 times the trees"],
    ["Does class weighting help Logistic Regression?", "Weighted − unweighted", *diff("logreg_weighted - logreg_unweighted"), "Small loss"]])
W = SHIFT["weeks"]
weekly = table(["Week after training", "Transactions", "Fraud rate", "AP, selected", "AP, restricted", "AP, Logistic Regression", "Precision*", "Recall*", "Largest input shift (PSI)"],
               [[f"{w}{' (partial)' if v['days'] < 6 else ''}", f"{v['n']:,}", pct(v["prevalence"], 2), f"**{v['ap_selected']:.3f}**", f"{v['ap_restricted']:.3f}", f"{v['ap_logreg']:.3f}",
                 pct(v["precision_at_overall_80_threshold"]), pct(v["recall_at_overall_80_threshold"]), f"{v['psi_max'][1]:.2f} (`{v['psi_max'][0]}`)"] for w, v in W.items()])
C = SHIFT["calibration"]
cal = table(["Score band", "Selected: transactions", "Selected: average score", "Selected: actual fraud rate", "Logistic Regression: average score", "Logistic Regression: actual fraud rate"],
            [[a["band"].replace("-", "–"), f"{a['n']:,}", pct(a["mean_score"]), pct(a["fraud_rate"]), pct(b["mean_score"]), pct(b["fraud_rate"])] for a, b in zip(C["selected"]["bands"], C["logreg"]["bands"])])
means = table(["Model", "Average score", "Actual fraud rate"], [[lab, pct(C[k]["mean_score"], 2), pct(C[k]["fraud_rate"], 2)] for k, lab in (
    ("selected", "Selected LightGBM"), ("restricted", "Restricted LightGBM"), ("logreg", "Logistic Regression"), ("lgbm_weighted", "LightGBM, class-weighted"), ("logreg_weighted", "Logistic Regression, class-weighted"))])


def status(m):
    s = m["status"]
    if m["model"] == "logreg":
        return f"Converged, {s['iterations']:,} iterations" if s["converged"] else f"**Not converged** at {s['iterations']:,}"
    return f"Stopped early, {s['best_iteration']:,} trees" if s["stopped_early"] else f"**Near the 4,000-tree limit** (best {s['best_iteration']:,})"


cost = table(["Model", "Inputs", "Preprocessing (s)", "Training (s)", "Status", "Inference (ms per 1,000 rows)", "Peak memory (GiB)", "Saved size (MiB)"],
             [[NAMES[k].replace("*", ""), f"{(m := M[k])['n_features']:,}", f"{m['time_s']['preprocess_fit_train']:.1f}", f"{m['time_s']['train']:.0f}", status(m),
               f"{m['time_s']['inference_ms_per_1000_rows']:.0f}", f"{m['peak_memory_gib']:.1f}", f"{m['saved_size_mib']:.1f}"] for k in order])
P = V["ap_by"]["product"]
prod = table(["Product", "Transactions", "Fraud", "Selected LightGBM", "Additive LightGBM", "Logistic Regression"],
             [[p, f"{v['n']:,}", f"{v['fraud']:,}", f"{v['lgbm_s3_leaves255']:.3f}", f"{v['lgbm_additive']:.3f}", f"{v['logreg_unweighted']:.3f}"] for p, v in P.items()])
imp = table(["Feature group", "Features", "AP lost when shuffled", "Share of training gain"], [[g, v["n_features"], f"{v['ap_drop_mean']:.3f}", pct(v["gain_share"])] for g, v in V["importance"]["groups"].items()])
sel, low = M["lgbm_s3_leaves255"], C["selected"]["bands"][1]
H = V["ap_by"]["card_history"]
d1, d2, d3 = D["lgbm_additive - logreg_unweighted"], D["lgbm_unweighted - lgbm_additive"], D["lgbm_restricted_matched - logreg_unweighted"]

(ROOT / "reports" / "validation_report.md").write_text(f"""# Model training and selection (Phase 3)

All results are on the **validation period**: {ns['n']:,} transactions, {ns['fraud']:,} of them fraud. Every model was scored on exactly the same transactions, checked by hash. **No model has been scored on the test set, no test features have been built, and no test statistic has been seen.** The only contact with test labels is an integrity check that they match the raw file, which reports just yes or no.

Validation was also used for early stopping and for choosing among these runs, so **these numbers are optimistic**. Only the Phase 5 test results will count as final.

## Outcome
- **Selected:** LightGBM with 255 leaves, unweighted. AP {sel['validation']['average_precision']:.3f}, against {M['logreg_unweighted']['validation']['average_precision']:.3f} for Logistic Regression and {ns['average_precision']:.3f} for no skill.
- **Also frozen for the test set:** the same LightGBM without `C`, `D` and `V`, and Logistic Regression.
- **Biggest concern:** AP falls from {W['1']['ap_selected']:.2f} in the first week after training to {W['4']['ap_selected']:.2f} in the fourth. Test results will probably be lower than {sel['validation']['average_precision']:.2f}.

## Comparison
Primary metric: Average Precision (AP). The no-skill AP equals the validation fraud rate, {pct(ns['average_precision'], 2)}. Intervals resample whole days (1,000 times).

{main}

![Precision-recall curves](figures/07_pr_curves.png)

## Precision targets and confusion matrices
**How thresholds are chosen.** A transaction is flagged when its score is at or above the threshold.
- Every distinct score is a possible threshold. Tied scores are always flagged together, never split.
- Among thresholds whose validation precision reaches the target, the one with the **highest recall** is used. If several give the same recall, the highest threshold is used.
- If no threshold reaches the target, it is reported as not attainable, and the target is never lowered.

Both targets (80% and 50%) were fixed in Phase 0. Every trained model reaches both; the no-skill baseline reaches neither.

{confusion}

These thresholds are for comparing models. Operating thresholds are chosen in Phase 4.

## Ablations
Each comparison changes one thing and keeps the hyperparameters fixed. The number of trees is still set by the same early-stopping rule.

{abl}

![AP differences](figures/09_ap_differences.png)

- **Engineered features did not improve LightGBM,** and neither did the count features alone. Shuffling them hurts the trained model ({V['importance']['groups']['Engineered features']['ap_drop_mean']:.3f} AP), because it uses them, but the raw inputs carry the same information when they are left out. They stay in the frozen model because the search was run with them; a simpler model without them would likely do as well.
- **Removing `C`, `D` and `V` costs about 0.16 AP.** This shows how much the result depends on inputs whose timing can't be verified. It does not show whether they leak: a large drop fits both genuine signal and leakage. Removing them **reduces but does not eliminate** the risk, because identity, match and card fields could also contain information recorded later.
- Without them, LightGBM performs about the same as Logistic Regression *with* them ({d3['diff']:+.3f}, {d3['ci95'][0]:+.3f} to {d3['ci95'][1]:+.3f}).

## Why the models differ
**Evidence that feature combinations matter.** I trained an additive LightGBM whose trees have a single split, so it can bend each feature's effect but cannot combine features.
- It scores the same as Logistic Regression ({d1['diff']:+.4f}, {d1['ci95'][0]:+.3f} to {d1['ci95'][1]:+.3f}).
- The default LightGBM, which can combine features, is {d2['diff']:.3f} higher ({d2['ci95'][0]:.3f} to {d2['ci95'][1]:.3f}).

This **supports** the view that LightGBM's advantage comes mainly from interactions. It is **not conclusive**: the additive model used a different learning rate (0.2 instead of 0.05), one configuration and one seed, and was measured on one period.

**The advantage is largest in products W and S** (AP by product):

{prod}

In product C the models are close. In product W, where most transactions occur and no identity record exists, Logistic Regression ranks fraud poorly.

**What the selected model relies on:**

{imp}

![Feature importance](figures/08_feature_importance.png)

Groups overlap, so these values don't add up, and a low value doesn't mean a group is useless. Product, for example, can be inferred from other inputs.

## Weekly performance and possible shift
{weekly}

*At one threshold, chosen on all of validation for 80% precision.

![Weekly performance and calibration](figures/10_weekly_and_calibration.png)

AP falls for all three models, so this is not specific to the selected one. What was checked:

| Possible cause | Evidence | Verdict |
|---|---|---|
| Change in the fraud rate | Stays between {pct(min(v['prevalence'] for v in W.values()))} and {pct(max(v['prevalence'] for v in W.values()))} | Unlikely |
| Shift in individual inputs since training | Largest stability index {max(v['psi_max'][1] for v in W.values()):.2f} (0.1–0.25 is usually called moderate), and it does not grow week by week. Covers the 15 most-used numeric inputs | Present, but doesn't explain the decline |
| Change in product mix | Product W rises from {pct(SHIFT['training_reference']['share_product_W'], 0)} in training to {pct(min(v['share_product_W'] for v in W.values()), 0)}–{pct(max(v['share_product_W'] for v in W.values()), 0)} in validation, then stays level. AP falls within products C and W too | Doesn't explain the decline |
| Fraud linked to cards with recent training fraud | {pct(min(v['share_of_fraud_linked_to_recent_training_fraud'] for v in W.values()), 0)}–{pct(max(v['share_of_fraud_linked_to_recent_training_fraud'] for v in W.values()), 0)} of fraud each week. AP falls for linked and unlinked transactions alike | Not the main cause |
| Fraud behaviour changing over time (concept drift) | Consistent with the pattern, not tested directly | Plausible |

**The cause is not established.** The practical consequences are clear:
- Precision at a fixed threshold slips from {pct(W['1']['precision_at_overall_80_threshold'])} to {pct(W['4']['precision_at_overall_80_threshold'])}, so a threshold chosen on validation may miss its target on test.
- The first week flatters the model. Labels can take up to 120 days to mature, so a real system couldn't train right up to the day before.
- The test period starts about 31 days after training ends and the models are not retrained, so expect results nearer the later weeks.

## Calibration: outputs are risk scores
**All model outputs are treated as risk scores, not fraud probabilities.** They rank transactions; they don't state the chance of fraud.

{means}

{cal}

- **The selected model understates risk at low and middle scores.** Transactions scored {low['band'].replace('-', '–')} average {pct(low['mean_score'])} but are fraud {pct(low['fraud_rate'])} of the time. A likely reason is overfitting: it ranks the training data perfectly (training AP {sel['train_average_precision']:.3f}), so scores are pushed toward 0.
- Logistic Regression is closer to calibrated at low scores. Class weighting inflates its scores heavily.
- **For Phase 4:** thresholds must come from validation costs, not from a formula that assumes calibrated probabilities.

## Computational cost
{cost}

- Inference includes preprocessing, in one batch of {ns['n']:,} rows.
- Peak memory covers the whole process, including loading the data.
- Runs shared the machine with other jobs, so times are approximate. Logistic Regression times are the most affected.

## Why this model
- **Performance:** highest validation AP, {D['lgbm_s3_leaves255 - lgbm_unweighted']['diff']:+.3f} over the default settings ({D['lgbm_s3_leaves255 - lgbm_unweighted']['ci95'][0]:.3f} to {D['lgbm_s3_leaves255 - lgbm_unweighted']['ci95'][1]:.3f}), and ahead of them in every validation week.
- **Complexity:** {sel['status']['best_iteration']:,} trees and {sel['saved_size_mib']:.0f} MiB. Inference takes {sel['time_s']['inference_ms_per_1000_rows']:.0f} ms per 1,000 rows, about 4 times the default model. Acceptable offline; a live system might prefer the default model, at a cost of {D['lgbm_s3_leaves255 - lgbm_unweighted']['diff']:.3f} AP.
- **Feature availability:** this is its main weakness. The choice assumes `C`, `D` and `V` are known at transaction time. The restricted model shows what remains if they are not, which is why both go to the test set.

## Changes made after seeing some validation results
1. **Logistic Regression iteration limit** raised from 2,000 to 10,000, because the two unweighted runs had not converged. Their unconverged AP was 0.4860 (engineered) and 0.4931 (raw), which would have reversed that ablation. The weighted run had converged within the original limit.
2. **Search weighting.** The plan was to search with whichever weighting scored higher. Weighted runs hit the tree limit, so all five alternatives used the unweighted loss instead.
3. **Two runs added on request:** the count-feature ablation, and the restricted model with the selected settings.

The selective log transform was decided on training data before any model was scored.

## Limitations
- The winner was picked from several candidates on the same validation data, which inflates its score.
- One seed and one validation period. Day resampling doesn't capture longer trends.
- The search was deliberately small (5 alternatives).
- The selected model fits the training data perfectly, so it may age faster than a simpler one.
""")
print("written")
