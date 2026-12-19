"""Write reports/decision_report.md. Every number is taken from reports/metrics.json and the freeze files."""
from __future__ import annotations

import json

from scripts.report_utils import pct, table
from src.config import ROOT

J = json.loads((ROOT / "reports" / "metrics.json").read_text())
D, V = J["decision"], J["validation"]["models"]
F = json.loads((ROOT / "reports" / "frozen_decision.json").read_text())
R = D["models"]
NAMES = {"selected_run": "LightGBM (selected)", "restricted_run": "LightGBM without C, D, V", "baseline_run": "Logistic Regression"}
RUN = {k: F["content"]["thresholds"][k]["run"] for k in NAMES}
POL = {"approve_all": "Approve all", "flag_all": "Flag all", "default_0.5": "Threshold 0.5", "precision_80": "80% precision", "precision_50": "50% precision"}
money = lambda x: f"{x:,.0f}"  # noqa: E731


def thr(p, name):
    return {"approve_all": "flags nothing", "flag_all": "flags everything"}.get(name) or f"{p['threshold']:.5f}"


def policies(key, c):
    p = R[key]["policies"][c]
    names = [*POL, f"cost_optimal_fp{c}"]
    head = ["Policy", "Threshold", "TP", "FP", "FN", "TN", "Precision", "Recall", "Fraud amount missed", "False-alarm cost", "Total cost", "vs approve all", "vs flag all", "vs 0.5"]
    rows = []
    for n in names:
        r = p[n]
        cells = [POL.get(n, "Cost-optimal"), thr(r, n), *(f"{r[k]:,}" for k in ("tp", "fp", "fn", "tn")), pct(r["precision"]), pct(r["recall"]),
                 *(money(r[k]) for k in ("fraud_amount_missed", "false_positive_cost", "total_cost")), *(pct(r[f"reduction_vs_{b}"]) for b in ("approve_all", "flag_all", "default_0.5"))]
        rows.append([f"**{x}**" if n.startswith("cost") else x for x in cells])
    return table(head, rows)


sens = table(["Model", "False-alarm cost", "Frozen threshold", "Transactions flagged", "Precision", "Recall", "Total cost", "vs approve all", "vs flag all", "vs 0.5"],
             [[NAMES[k], c, f"{(r := R[k]['policies'][c][f'cost_optimal_fp{c}'])['threshold']:.5f}", pct(r["flagged"] / D["validation"]["n"]), pct(r["precision"]), pct(r["recall"]), money(r["total_cost"]),
               *(pct(r[f"reduction_vs_{b}"]) for b in ("approve_all", "flag_all", "default_0.5"))] for k in NAMES for c in ("5", "10", "25")])
W = R["selected_run"]["weekly"]
week = table(["Week", "Cost if all approved", "Cost at frozen threshold", "Reduction", "Precision", "Recall", "Flagged", "That week's best threshold", "Extra cost vs that week's best", "Reduction using a threshold from the other weeks"],
             [[w + (" (partial)" if w == "5" else ""), money(v["approve_all_cost"]), money(v["cost_at_frozen"]), f"**{pct(v['reduction_at_frozen'])}**", pct(v["precision"]), pct(v["recall"]), pct(v["share_flagged"]),
               f"{v['own_best_threshold']:.5f}", pct(v["extra_cost_vs_own_best"]), pct(v["reduction_with_other_weeks_threshold"])] for w, v in W["weeks"].items()])
wk_all = table(["Week", *NAMES.values()], [[w, *(pct(R[k]["weekly"]["weeks"][w]["reduction_at_frozen"]) for k in NAMES)] for w in W["weeks"]])
gap = table(["Model", "Training AP", "Validation AP", "Gap"], [[NAMES[k], f"{(a := V[RUN[k]]['train_average_precision']):.3f}", f"{(b := V[RUN[k]]['validation']['average_precision']):.3f}", f"{a - b:.3f}"] for k in NAMES])
boot = table(["Model", "Frozen threshold", "95% range when re-chosen on resampled days", "Cost reduction vs approve all", "95% interval"],
             [[NAMES[k], f"{R[k]['thresholds']['cost_optimal_fp10']:.5f}", "{:.5f} – {:.5f}".format(*R[k]["bootstrap"]["threshold_ci95"]), pct(R[k]["policies"]["10"]["cost_optimal_fp10"]["reduction_vs_approve_all"]),
               "{} – {}".format(*map(pct, R[k]["bootstrap"]["reduction_vs_approve_all_ci95"]))] for k in NAMES])
froz = table(["Policy", *NAMES.values()], [[lab, *(f"`{R[k]['thresholds'][n]!r}`" for k in NAMES)] for n, lab in (
    ("cost_optimal_fp5", "Cost-optimal, false alarm 5"), ("cost_optimal_fp10", "**Cost-optimal, false alarm 10 (primary)**"), ("cost_optimal_fp25", "Cost-optimal, false alarm 25"),
    ("precision_50", "50% precision"), ("precision_80", "80% precision"), ("default_0.5", "Default"))])

P = R["selected_run"]["policies"]["10"]
o, a80, half = P["cost_optimal_fp10"], P["precision_80"], P["default_0.5"]
legit = D["validation"]["n"] - D["validation"]["fraud"]
loo = 1 - sum(v["cost_with_other_weeks_threshold"] for v in W["weeks"].values()) / sum(v["approve_all_cost"] for v in W["weeks"].values())
fw, no = W["forward_check"], R["selected_run"]["near_optimal"]
c35 = fw["cost_on_weeks_3_5"]
perfect = 1 - sum(v["own_best_cost"] for v in W["weeks"].values()) / sum(v["cost_at_frozen"] for v in W["weeks"].values())
assert all(W["weeks"][w]["extra_cost_vs_own_best"] < 0.03 for w in ("1", "2", "4"))  # stated in the text below
by_cost = table(["Policy (selected model)", "Total cost at 5", "Total cost at 10", "Total cost at 25"], [[lab, *(money(R["selected_run"]["policies"][c][n.format(c)]["total_cost"]) for c in ("5", "10", "25"))]
                for n, lab in [*((k, v) for k, v in POL.items()), ("cost_optimal_fp{}", "**Cost-optimal for that false-alarm cost**")]])

(ROOT / "reports" / "decision_report.md").write_text(f"""# Cost-sensitive decisions (Phase 4)

> Written before the test set was opened. Final results are in the [evaluation report](evaluation_report.md).

**All costs are simulated** under a hypothetical cost model. They are not PayPal's costs, real losses or real savings. Results are on the validation period ({D['validation']['n']:,} transactions, {D['validation']['fraud']:,} fraud). No model has been scored on the test set.

## Outcome
- **Primary policy:** flag when the selected model's score is at least **{o['threshold']:.5f}**.
- At a false-alarm cost of 10, it cuts simulated cost by **{pct(o['reduction_vs_approve_all'])} compared with approving everything**, {pct(o['reduction_vs_flag_all'])} compared with flagging everything, and {pct(o['reduction_vs_default_0.5'])} compared with the same model at a 0.5 threshold.
- **The trade-off:** it catches {pct(o['recall'])} of fraud, but flags {pct(o['flagged'] / D['validation']['n'])} of all transactions, and only {pct(o['precision'])} of those flags are fraud. {o['fp']:,} legitimate transactions ({pct(o['fp'] / legit)} of them) are flagged.

## Cost model
| Outcome | Simulated cost |
|---|---|
| Missed fraud (false negative) | The transaction amount |
| False alarm (false positive) | 10 units (5 and 25 in the sensitivity analysis) |
| Correctly passed or correctly caught | 0 |

**What this leaves out:** recovered money, chargeback fees, review costs, and customers lost after a wrong decline. A false alarm costs the same for every customer and amount. Amounts are documented as USD by the data provider.

## How thresholds are chosen
- **Every distinct score is tried,** plus "flag nothing". Transactions with tied scores are always decided together.
- The threshold with the lowest **observed validation cost** wins. If costs are equal, the highest threshold is used, which flags the fewest transactions. Costs are added up in exact thousandths, so rounding can't create or hide a tie.
- **No probability formula is used.** With calibrated probabilities, a threshold could be calculated from the costs directly. These scores are not calibrated, so it would be wrong here.

## Policy comparison (false alarm costs 10)
TP = fraud caught, FP = false alarms, FN = fraud missed, TN = correctly passed. The last three columns show the reduction in total cost against each named baseline; negative means more expensive.

**LightGBM (selected)**

{policies('selected_run', '10')}

**LightGBM without `C`, `D`, `V`**

{policies('restricted_run', '10')}

**Logistic Regression**

{policies('baseline_run', '10')}

![Policy costs](figures/12_policy_costs.png)

- **High precision is expensive here.** The 80% precision policy raises only {a80['fp']:,} false alarms but misses fraud worth {money(a80['fraud_amount_missed'])}, so it costs {a80['total_cost'] / o['total_cost']:.1f} times as much as the cost-optimal policy. A missed fraud averages {D['validation']['fraud_amount'] / D['validation']['fraud']:.0f} units against 10 for a false alarm.
- **A 0.5 threshold is a poor default.** It leaves {pct(1 - half['share_of_fraud_amount_caught'])} of the fraud amount undetected.
- **The better model matters, not just the threshold.** With each at its own best threshold, the selected model costs {money(o['total_cost'])}, against {money(R['restricted_run']['policies']['10']['cost_optimal_fp10']['total_cost'])} for the restricted model and {money(R['baseline_run']['policies']['10']['cost_optimal_fp10']['total_cost'])} for Logistic Regression.

![Cost against threshold](figures/11_cost_vs_threshold.png)

## Sensitivity to the false-alarm cost
{sens}

As false alarms get more expensive, the best threshold rises and fewer transactions are flagged. The selected model is the cheapest at all three costs. The saving depends heavily on the assumed cost: {pct(R['selected_run']['policies']['5']['cost_optimal_fp5']['reduction_vs_approve_all'])} at 5, but {pct(R['selected_run']['policies']['25']['cost_optimal_fp25']['reduction_vs_approve_all'])} at 25.

{by_cost}

Full results for every policy and model at all three costs are in `reports/metrics.json`.

## How stable is the threshold?
**Week by week** (selected model, false alarm costs 10). This is a diagnostic only. It did not change any frozen threshold.

{week}

- **The threshold holds up; the model's ranking weakens.** Savings fall from {pct(W['weeks']['1']['reduction_at_frozen'])} in week 1 to {pct(W['weeks']['4']['reduction_at_frozen'])} in week 4. The frozen threshold is within 3% of the best possible cost in weeks 1, 2 and 4, but {pct(W['weeks']['3']['extra_cost_vs_own_best'])} and {pct(W['weeks']['5']['extra_cost_vs_own_best'])} above it in weeks 3 and 5. Overall, a perfect threshold every week would lower cost by only {pct(perfect)}.
- **Looking forward in time:** a threshold chosen on weeks 1–2 alone is {'identical to' if fw['threshold_from_weeks_1_2'] == o['threshold'] else 'close to'} the frozen one. On weeks 3–5 it costs {pct(c35['early_threshold'] / c35['hindsight_best'] - 1)} more than the best possible threshold for those weeks.
- **Little optimism from choosing the threshold on the same data:** scoring each week with a threshold from the other weeks gives a {pct(loo)} reduction overall, against {pct(o['reduction_vs_approve_all'])}.
- **The optimum is fairly flat.** Any threshold from {no['lowest_threshold']:.5f} to {no['highest_threshold']:.5f} stays within 10% of the lowest cost, although the share of transactions flagged changes from {pct(no['flagged_range'][1] / D['validation']['n'])} to {pct(no['flagged_range'][0] / D['validation']['n'])}.

{boot}

Cost reduction against approve-all by week, each model at its own frozen threshold:

{wk_all}

![Weekly thresholds](figures/13_weekly_thresholds.png)

## Training fit and generalization gap
{gap}

The selected model ranks its training data perfectly (AP 1.000) but reaches {V[RUN['selected_run']]['validation']['average_precision']:.3f} on validation. Two consequences:
- **Its training scores say nothing about real performance,** so no threshold was set on them.
- **Memorized patterns may fade faster with time,** and scores are squeezed toward 0, which is why the best threshold is so small.

A large gap alone doesn't make it the wrong choice: it still beat the default LightGBM settings and Logistic Regression in every validation week. Logistic Regression's gap is much smaller, but its validation AP is lower.

**The restricted model is kept as a leakage-sensitivity benchmark.** Its training gap is even larger, so overfitting is not specific to the `C`, `D` and `V` features. On the test set, the difference between the two models will show how much results depend on those features. It can't prove or rule out leakage, because leaked information would help on the test set too.

## Frozen for Phase 5
Saved in `reports/frozen_decision.json` with a checksum over the thresholds, cost settings, model file hashes and evaluation code. A test fails if any of them changes.

{froz}

"Approve all" and "flag all" need no threshold. Content checksum: `{F['content_sha256']}`.

## Limitations
- **Costs are assumptions.** A false-alarm cost of 10 leads to flagging about 1 in {D['validation']['n'] / o['flagged']:.0f} transactions, which may be unacceptable in practice. Flagging for review rather than declining would change the costs.
- **A few large frauds dominate.** The largest 10% of frauds make up {pct(D['validation']['share_of_fraud_amount_in_largest_10pct'])} of the fraud amount, so totals depend heavily on a small number of transactions.
- **The policy ignores the transaction amount.** One score threshold treats a 20-unit and a 2,000-unit transaction alike, although missing the second costs 100 times more. A rule combining score and amount could be cheaper; it was not tested.
- **Expect smaller savings on the test set.** It starts about 31 days after training ends, and savings were already falling by then.
- Validation also guided model choice, so these results are optimistic.
""")
print("written")
