# Model training and selection (Phase 3)

> Written before the test set was opened. Final results are in the [evaluation report](evaluation_report.md).

All results are on the **validation period**: 88,581 transactions, 3,042 of them fraud. Every model was scored on exactly the same transactions, checked by hash. **No model has been scored on the test set, no test features have been built, and no test statistic has been seen.** The only contact with test labels is an integrity check that they match the raw file, which reports just yes or no.

Validation was also used for early stopping and for choosing among these runs, so **these numbers are optimistic**. Only the Phase 5 test results will count as final.

## Outcome
- **Selected:** LightGBM with 255 leaves, unweighted. AP 0.656, against 0.492 for Logistic Regression and 0.034 for no skill.
- **Also frozen for the test set:** the same LightGBM without `C`, `D` and `V`, and Logistic Regression.
- **Biggest concern:** AP falls from 0.80 in the first week after training to 0.54 in the fourth. Test results will probably be lower than 0.66.

## Comparison
Primary metric: Average Precision (AP). The no-skill AP equals the validation fraud rate, 3.43%. Intervals resample whole days (1,000 times).

| Model | AP | 95% interval | ROC-AUC | Precision at 0.5 | Recall at 0.5 | F1 at 0.5 | Recall at 80% precision | Recall at 50% precision |
|---|---|---|---|---|---|---|---|---|
| **LightGBM, 255 leaves (selected)** | **0.6563** | 0.616–0.701 | 0.9320 | 88.5% | 40.6% | 0.557 | 50.6% | 66.4% |
| LightGBM, class-weighted | **0.6497** | 0.609–0.695 | 0.9266 | 78.3% | 50.8% | 0.616 | 49.5% | 65.5% |
| LightGBM, 127 leaves, slower learning | **0.6467** | 0.606–0.692 | 0.9335 | 89.1% | 38.8% | 0.540 | 48.9% | 64.9% |
| LightGBM, 127 leaves | **0.6430** | 0.602–0.687 | 0.9324 | 88.7% | 40.0% | 0.551 | 49.2% | 64.5% |
| LightGBM, no count features | **0.6420** | 0.601–0.688 | 0.9329 | 87.0% | 39.2% | 0.540 | 48.2% | 65.9% |
| LightGBM, raw features | **0.6414** | 0.599–0.687 | 0.9327 | 87.4% | 39.6% | 0.545 | 47.2% | 65.1% |
| LightGBM, default settings | **0.6413** | 0.599–0.686 | 0.9312 | 87.9% | 40.0% | 0.550 | 48.0% | 65.4% |
| LightGBM, more regularized | **0.6395** | 0.598–0.685 | 0.9313 | 88.3% | 39.5% | 0.546 | 47.3% | 65.0% |
| LightGBM, 31 leaves | **0.6362** | 0.595–0.680 | 0.9312 | 87.4% | 40.2% | 0.550 | 47.1% | 64.0% |
| **LightGBM without C, D, V (frozen)** | **0.4966** | 0.455–0.543 | 0.8911 | 84.0% | 24.1% | 0.375 | 26.9% | 47.3% |
| LightGBM, additive (diagnostic) | **0.4923** | 0.450–0.536 | 0.8798 | 77.7% | 29.4% | 0.426 | 27.7% | 48.4% |
| **Logistic Regression (frozen)** | **0.4921** | 0.452–0.533 | 0.8781 | 78.3% | 32.7% | 0.461 | 30.9% | 45.4% |
| Logistic Regression, raw features | **0.4893** | 0.449–0.531 | 0.8777 | 78.0% | 31.3% | 0.447 | 30.3% | 45.6% |
| LightGBM without C, D, V, default settings | **0.4780** | 0.433–0.525 | 0.8837 | 82.6% | 23.9% | 0.370 | 25.3% | 46.0% |
| Logistic Regression, class-weighted | **0.4763** | 0.433–0.519 | 0.8813 | 16.0% | 74.5% | 0.263 | 27.0% | 44.5% |
| No-skill (constant score) | 0.0343 | – | 0.5000 | – (nothing flagged) | 0.0% | 0.000 | Not attainable | Not attainable |

![Precision-recall curves](figures/07_pr_curves.png)

## Precision targets and confusion matrices
**How thresholds are chosen.** A transaction is flagged when its score is at or above the threshold.
- Every distinct score is a possible threshold. Tied scores are always flagged together, never split.
- Among thresholds whose validation precision reaches the target, the one with the **highest recall** is used. If several give the same recall, the highest threshold is used.
- If no threshold reaches the target, it is reported as not attainable, and the target is never lowered.

Both targets (80% and 50%) were fixed in Phase 0. Every trained model reaches both; the no-skill baseline reaches neither.

| Model | Threshold rule | Threshold | Fraud caught (TP) | False alarms (FP) | Fraud missed (FN) | Correctly passed (TN) | Precision | Recall |
|---|---|---|---|---|---|---|---|---|
| LightGBM, 255 leaves (selected) | 0.5 | 0.5000 | 1,235 | 161 | 1,807 | 85,378 | 88.5% | 40.6% |
| LightGBM, 255 leaves (selected) | 80% precision | 0.1635 | 1,538 | 381 | 1,504 | 85,158 | 80.1% | 50.6% |
| LightGBM, 255 leaves (selected) | 50% precision | 0.0140 | 2,021 | 2,015 | 1,021 | 83,524 | 50.1% | 66.4% |
| LightGBM without C, D, V (frozen) | 0.5 | 0.5000 | 734 | 140 | 2,308 | 85,399 | 84.0% | 24.1% |
| LightGBM without C, D, V (frozen) | 80% precision | 0.4277 | 819 | 202 | 2,223 | 85,337 | 80.2% | 26.9% |
| LightGBM without C, D, V (frozen) | 50% precision | 0.1132 | 1,438 | 1,435 | 1,604 | 84,104 | 50.1% | 47.3% |
| Logistic Regression (frozen) | 0.5 | 0.5000 | 994 | 276 | 2,048 | 85,263 | 78.3% | 32.7% |
| Logistic Regression (frozen) | 80% precision | 0.5529 | 940 | 235 | 2,102 | 85,304 | 80.0% | 30.9% |
| Logistic Regression (frozen) | 50% precision | 0.2162 | 1,382 | 1,382 | 1,660 | 84,157 | 50.0% | 45.4% |
| LightGBM, class-weighted | 0.5 | 0.5000 | 1,545 | 427 | 1,497 | 85,112 | 78.3% | 50.8% |
| LightGBM, class-weighted | 80% precision | 0.5543 | 1,505 | 375 | 1,537 | 85,164 | 80.1% | 49.5% |
| LightGBM, class-weighted | 50% precision | 0.0699 | 1,994 | 1,987 | 1,048 | 83,552 | 50.1% | 65.5% |
| Logistic Regression, class-weighted | 0.5 | 0.5000 | 2,267 | 11,902 | 775 | 73,637 | 16.0% | 74.5% |
| Logistic Regression, class-weighted | 80% precision | 0.9786 | 820 | 203 | 2,222 | 85,336 | 80.2% | 27.0% |
| Logistic Regression, class-weighted | 50% precision | 0.8849 | 1,353 | 1,351 | 1,689 | 84,188 | 50.0% | 44.5% |
| No-skill | 0.5 | 0.5000 | 0 | 0 | 3,042 | 85,539 | – | 0.0% |

These thresholds are for comparing models. Operating thresholds are chosen in Phase 4.

## Ablations
Each comparison changes one thing and keeps the hyperparameters fixed. The number of trees is still set by the same early-stopping rule.

| Question | Comparison (same hyperparameters) | AP difference | 95% interval | Reading |
|---|---|---|---|---|
| Do all 10 engineered features help LightGBM? | Engineered − raw | -0.0001 | -0.004 to +0.005 | No measurable effect |
| Do the 6 category-count features help LightGBM? | Engineered − engineered without counts | -0.0007 | -0.007 to +0.005 | No measurable effect |
| Do engineered features help Logistic Regression? | Engineered − raw | +0.0028 | -0.001 to +0.008 | Small; not distinguishable from zero |
| How much depends on C, D and V? (selected settings) | Full − restricted | +0.1598 | +0.133 to +0.192 | Very large |
| Same, default settings | Full − restricted | +0.1633 | +0.138 to +0.193 | Very large |
| Does class weighting help LightGBM? | Weighted − unweighted | +0.0084 | +0.002 to +0.015 | Small gain, about 4 times the trees |
| Does class weighting help Logistic Regression? | Weighted − unweighted | -0.0158 | -0.025 to -0.008 | Small loss |

![AP differences](figures/09_ap_differences.png)

- **Engineered features did not improve LightGBM,** and neither did the count features alone. Shuffling them hurts the trained model (0.034 AP), because it uses them, but the raw inputs carry the same information when they are left out. They stay in the frozen model because the search was run with them; a simpler model without them would likely do as well.
- **Removing `C`, `D` and `V` costs about 0.16 AP.** This shows how much the result depends on inputs whose timing can't be verified. It does not show whether they leak: a large drop fits both genuine signal and leakage. Removing them **reduces but does not eliminate** the risk, because identity, match and card fields could also contain information recorded later.
- Without them, LightGBM performs about the same as Logistic Regression *with* them (+0.004, -0.030 to +0.034).

## Why the models differ
**Evidence that feature combinations matter.** I trained an additive LightGBM whose trees have a single split, so it can bend each feature's effect but cannot combine features.
- It scores the same as Logistic Regression (+0.0002, -0.012 to +0.013).
- The default LightGBM, which can combine features, is 0.149 higher (0.131 to 0.170).

This **supports** the view that LightGBM's advantage comes mainly from interactions. It is **not conclusive**: the additive model used a different learning rate (0.2 instead of 0.05), one configuration and one seed, and was measured on one period.

**The advantage is largest in products W and S** (AP by product):

| Product | Transactions | Fraud | Selected LightGBM | Additive LightGBM | Logistic Regression |
|---|---|---|---|---|---|
| C | 9,125 | 1,150 | 0.809 | 0.775 | 0.785 |
| H | 2,350 | 140 | 0.733 | 0.655 | 0.652 |
| R | 3,365 | 160 | 0.872 | 0.781 | 0.733 |
| S | 1,450 | 107 | 0.785 | 0.272 | 0.316 |
| W | 72,291 | 1,485 | 0.486 | 0.171 | 0.179 |

In product C the models are close. In product W, where most transactions occur and no identity record exists, Logistic Regression ranks fraud poorly.

**What the selected model relies on:**

| Feature group | Features | AP lost when shuffled | Share of training gain |
|---|---|---|---|
| C (counts) | 14 | 0.185 | 14.5% |
| Card | 6 | 0.174 | 15.6% |
| V (provider-built) | 338 | 0.137 | 28.9% |
| Address and distance | 4 | 0.058 | 5.9% |
| D (time gaps) | 15 | 0.046 | 9.5% |
| Identity and device | 40 | 0.046 | 9.1% |
| Engineered features | 10 | 0.034 | 10.8% |
| M (matches) | 9 | 0.020 | 1.9% |
| Email domain | 2 | 0.018 | 1.8% |
| Amount | 1 | 0.006 | 2.0% |
| Product | 1 | 0.000 | 0.0% |

![Feature importance](figures/08_feature_importance.png)

Groups overlap, so these values don't add up, and a low value doesn't mean a group is useless. Product, for example, can be inferred from other inputs.

## Weekly performance and possible shift
| Week after training | Transactions | Fraud rate | AP, selected | AP, restricted | AP, Logistic Regression | Precision* | Recall* | Largest input shift (PSI) |
|---|---|---|---|---|---|---|---|---|
| 1 | 23,132 | 3.37% | **0.802** | 0.608 | 0.600 | 86.6% | 67.1% | 0.14 (`D15`) |
| 2 | 18,907 | 3.93% | **0.674** | 0.546 | 0.532 | 81.9% | 50.1% | 0.16 (`D15`) |
| 3 | 18,623 | 3.33% | **0.569** | 0.378 | 0.408 | 78.8% | 41.5% | 0.09 (`D1`) |
| 4 | 18,645 | 3.23% | **0.539** | 0.438 | 0.417 | 71.5% | 41.1% | 0.10 (`D15`) |
| 5 (partial) | 9,274 | 3.19% | **0.602** | 0.446 | 0.395 | 73.4% | 46.6% | 0.14 (`D15`) |

*At one threshold, chosen on all of validation for 80% precision.

![Weekly performance and calibration](figures/10_weekly_and_calibration.png)

AP falls for all three models, so this is not specific to the selected one. What was checked:

| Possible cause | Evidence | Verdict |
|---|---|---|
| Change in the fraud rate | Stays between 3.2% and 3.9% | Unlikely |
| Shift in individual inputs since training | Largest stability index 0.16 (0.1–0.25 is usually called moderate), and it does not grow week by week. Covers the 15 most-used numeric inputs | Present, but doesn't explain the decline |
| Change in product mix | Product W rises from 72% in training to 81%–83% in validation, then stays level. AP falls within products C and W too | Doesn't explain the decline |
| Fraud linked to cards with recent training fraud | 60%–71% of fraud each week. AP falls for linked and unlinked transactions alike | Not the main cause |
| Fraud behaviour changing over time (concept drift) | Consistent with the pattern, not tested directly | Plausible |

**The cause is not established.** The practical consequences are clear:
- Precision at a fixed threshold slips from 86.6% to 71.5%, so a threshold chosen on validation may miss its target on test.
- The first week flatters the model. Labels can take up to 120 days to mature, so a real system couldn't train right up to the day before.
- The test period starts about 31 days after training ends and the models are not retrained, so expect results nearer the later weeks.

## Calibration: outputs are risk scores
**All model outputs are treated as risk scores, not fraud probabilities.** They rank transactions; they don't state the chance of fraud.

| Model | Average score | Actual fraud rate |
|---|---|---|
| Selected LightGBM | 1.74% | 3.43% |
| Restricted LightGBM | 1.89% | 3.43% |
| Logistic Regression | 3.41% | 3.43% |
| LightGBM, class-weighted | 2.63% | 3.43% |
| Logistic Regression, class-weighted | 25.98% | 3.43% |

| Score band | Selected: transactions | Selected: average score | Selected: actual fraud rate | Logistic Regression: average score | Logistic Regression: actual fraud rate |
|---|---|---|---|---|---|
| 0–0.01 | 84,002 | 0.0% | 1.1% | 0.4% | 0.6% |
| 0.01–0.05 | 1,948 | 2.2% | 16.6% | 2.2% | 2.4% |
| 0.05–0.1 | 486 | 7.2% | 30.9% | 6.9% | 6.8% |
| 0.1–0.3 | 493 | 18.3% | 43.4% | 16.7% | 16.8% |
| 0.3–0.5 | 256 | 39.7% | 65.2% | 38.3% | 28.1% |
| 0.5–0.8 | 358 | 65.8% | 72.6% | 64.0% | 60.9% |
| 0.8–1 | 1,038 | 96.4% | 93.9% | 95.4% | 88.6% |

- **The selected model understates risk at low and middle scores.** Transactions scored 0.01–0.05 average 2.2% but are fraud 16.6% of the time. A likely reason is overfitting: it ranks the training data perfectly (training AP 1.000), so scores are pushed toward 0.
- Logistic Regression is closer to calibrated at low scores. Class weighting inflates its scores heavily.
- **For Phase 4:** thresholds must come from validation costs, not from a formula that assumes calibrated probabilities.

## Computational cost
| Model | Inputs | Preprocessing (s) | Training (s) | Status | Inference (ms per 1,000 rows) | Peak memory (GiB) | Saved size (MiB) |
|---|---|---|---|---|---|---|---|
| LightGBM, 255 leaves (selected) | 440 | 1.9 | 281 | Stopped early, 2,144 trees | 88 | 3.7 | 26.9 |
| LightGBM, class-weighted | 440 | 1.5 | 287 | **Near the 4,000-tree limit** (best 3,937) | 95 | 4.0 | 13.3 |
| LightGBM, 127 leaves, slower learning | 440 | 1.2 | 121 | Stopped early, 1,577 trees | 47 | 4.7 | 10.2 |
| LightGBM, 127 leaves | 440 | 1.9 | 98 | Stopped early, 714 trees | 22 | 3.4 | 4.8 |
| LightGBM, no count features | 434 | 2.2 | 96 | Stopped early, 720 trees | 15 | 5.3 | 2.5 |
| LightGBM, raw features | 430 | 1.4 | 82 | Stopped early, 931 trees | 21 | 4.3 | 3.2 |
| LightGBM, default settings | 440 | 1.6 | 79 | Stopped early, 1,019 trees | 20 | 3.1 | 3.6 |
| LightGBM, more regularized | 440 | 1.3 | 71 | Stopped early, 750 trees | 21 | 4.3 | 5.2 |
| LightGBM, 31 leaves | 440 | 2.3 | 116 | Stopped early, 1,596 trees | 28 | 2.8 | 2.9 |
| LightGBM without C, D, V (frozen) | 73 | 0.7 | 48 | Stopped early, 650 trees | 20 | 3.9 | 8.4 |
| LightGBM, additive (diagnostic) | 440 | 1.7 | 63 | Stopped early, 1,632 trees | 6 | 4.1 | 0.3 |
| Logistic Regression (frozen) | 1,960 | 16.1 | 464 | Converged, 2,706 iterations | 18 | 5.4 | 0.1 |
| Logistic Regression, raw features | 1,928 | 23.1 | 499 | Converged, 2,773 iterations | 18 | 4.2 | 0.0 |
| LightGBM without C, D, V, default settings | 73 | 1.1 | 56 | Stopped early, 1,268 trees | 23 | 3.8 | 4.5 |
| Logistic Regression, class-weighted | 1,960 | 21.3 | 263 | Converged, 1,619 iterations | 17 | 4.8 | 0.1 |

- Inference includes preprocessing, in one batch of 88,581 rows.
- Peak memory covers the whole process, including loading the data.
- Runs shared the machine with other jobs, so times are approximate. Logistic Regression times are the most affected.

## Why this model
- **Performance:** highest validation AP, +0.015 over the default settings (0.010 to 0.021), and ahead of them in every validation week.
- **Complexity:** 2,144 trees and 27 MiB. Inference takes 88 ms per 1,000 rows, about 4 times the default model. Acceptable offline; a live system might prefer the default model, at a cost of 0.015 AP.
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
