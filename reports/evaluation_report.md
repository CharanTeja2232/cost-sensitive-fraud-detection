# Held-out evaluation (Phase 5)

The test set holds the last 88,581 transactions (3,083 fraud, 3.48%), from 31 to 62 days after training ends. Three models and all thresholds were frozen first. **The test set was scored once**, on 2026-12-19 19:30 UTC, with nothing retrained, recalibrated or adjusted.

## Results
|  | LightGBM, all features (selected) | LightGBM without C, D, V | Logistic Regression | No skill |
|---|---|---|---|---|
| **Average Precision** | **0.552** (0.508 to 0.591) | **0.368** (0.333 to 0.408) | **0.435** (0.396 to 0.477) | 0.035 |
| ROC-AUC | 0.895 | 0.841 | 0.863 | 0.500 |
| Cost reduction vs approve all* | 48.9% (42.2% to 54.8%) | 39.2% (31.5% to 46.0%) | 45.6% (40.8% to 50.3%) | 0.0% |
| Recall at the cost-optimal threshold* | 75.7% | 68.3% | 68.3% | – |
| Precision at the cost-optimal threshold* | 17.7% | 14.7% | 17.4% | – |

*Threshold chosen on validation for a false-alarm cost of 10. Brackets show 95% intervals from resampling whole days. **All costs are simulated**, not real losses or savings.

1. **Results are clearly worse than on validation.** The selected model's AP fell from 0.656 to 0.552, and its simulated saving from 67.5% to 48.9%.
2. **The selected model still ranks fraud best:** AP +0.116 against Logistic Regression (0.085 to 0.145).
3. **Its cost advantage over Logistic Regression is not established at the primary setting:** 6.1%, with an interval from -5.0% to 15.1%. At false-alarm costs of 5 and 25 the intervals are above zero (15.8% and 12.9%).
4. **Both precision targets were missed** by all three models.
5. **Without `C`, `D` and `V`, LightGBM falls below Logistic Regression.** The result depends heavily on features whose timing can't be verified.

![Precision-recall curves](figures/14_test_pr_curves.png)

## Full-feature and restricted models side by side
| | All features | Without `C`, `D`, `V` |
|---|---|---|
| Test AP | **0.552** | **0.368** |
| Change from validation | -0.105 | -0.128 |
| Cost reduction vs approve all | 48.9% | 39.2% |
| Inputs | 440 | 73 |

**Neither model is proven free of leakage.** The data provider doesn't say whether `C`, `D` and `V` use only information available at transaction time. If they don't, the full model's results are inflated, and the test set would not reveal it, because leaked information helps there too. The restricted model avoids those three groups, but its identity, match and card fields are not fully documented either.

## From validation to test
| Model | AP: validation | AP: test | Change (95% interval) | ROC-AUC: validation → test | Cost reduction: validation | Cost reduction: test | Change in points (95% interval) |
|---|---|---|---|---|---|---|---|
| LightGBM, all features (selected) | 0.656 | **0.552** | -0.105 (-0.165 to -0.044) | 0.932 → 0.895 | 67.5% | **48.9%** | -18.6 (-26.4 to -11.1) |
| LightGBM without C, D, V | 0.497 | **0.368** | -0.128 (-0.185 to -0.070) | 0.891 → 0.841 | 56.8% | **39.2%** | -17.6 (-26.9 to -8.6) |
| Logistic Regression | 0.492 | **0.435** | -0.057 (-0.115 to +0.005) | 0.878 → 0.863 | 55.5% | **45.6%** | -9.8 (-16.3 to -3.3) |

All three models got worse. The interval for Logistic Regression's drop in AP just includes zero; all the others exclude it.

**What this does and doesn't show**
- Validation results were expected to be optimistic, because validation was used to choose models, early stopping and thresholds.
- The models were 31–62 days old by the test period.
- The drop is **consistent with** changing fraud patterns (concept drift), but that is **not established**. Selection optimism, a changing transaction mix and the longer gap since training are alternative or overlapping explanations, and this analysis can't separate them.

### Week by week (selected model)
| Week | Transactions | Fraud rate | AP, all features | AP, without C, D, V | AP, Logistic Regression | Precision* | Recall* | Flagged* | Cost reduction* |
|---|---|---|---|---|---|---|---|---|---|
| Validation 1 | 23,132 | 3.4% | **0.802** | 0.608 | 0.600 | 25.9% | 89.1% | 11.6% | 74.4% |
| Validation 2 | 18,907 | 3.9% | **0.674** | 0.546 | 0.532 | 29.2% | 83.0% | 11.2% | 73.5% |
| Validation 3 | 18,623 | 3.3% | **0.569** | 0.378 | 0.408 | 23.2% | 77.9% | 11.2% | 61.5% |
| Validation 4 | 18,645 | 3.2% | **0.539** | 0.438 | 0.417 | 21.0% | 75.8% | 11.6% | 58.4% |
| Validation 5 (partial) | 9,274 | 3.2% | **0.602** | 0.446 | 0.395 | 20.7% | 81.1% | 12.5% | 62.4% |
| Test 1 | 21,975 | 3.1% | **0.593** | 0.374 | 0.436 | 19.2% | 75.6% | 12.1% | 46.6% |
| Test 2 | 20,656 | 3.1% | **0.501** | 0.392 | 0.379 | 15.2% | 75.7% | 15.2% | 39.6% |
| Test 3 | 20,508 | 3.5% | **0.493** | 0.317 | 0.398 | 13.9% | 71.4% | 18.0% | 36.3% |
| Test 4 | 17,818 | 4.1% | **0.602** | 0.389 | 0.485 | 22.9% | 79.8% | 14.4% | 59.5% |
| Test 5 (partial) | 7,624 | 4.2% | **0.590** | 0.403 | 0.538 | 22.2% | 76.8% | 14.5% | 67.1% |

*At the frozen cost-optimal threshold.

![Weekly performance](figures/15_weekly_validation_and_test.png)

**Performance does not fall steadily with time.** After the first validation weeks, AP moves between 0.49 and 0.60 in the test weeks, and weeks 4 and 5 are better than weeks 2 and 3. Weekly values rest on about 300–750 frauds each, so some of the movement is noise.

## Precision targets
Thresholds were chosen on validation and applied unchanged.

| Model | Target | Frozen threshold | Precision on validation | Precision on test | Target met? | Recall on validation | Recall on test |
|---|---|---|---|---|---|---|---|
| LightGBM, all features (selected) | 80% | 0.1635 | 80.1% | **71.5%** | **No** | 50.6% | 45.1% |
| LightGBM, all features (selected) | 50% | 0.0140 | 50.1% | **40.0%** | **No** | 66.4% | 61.0% |
| LightGBM without C, D, V | 80% | 0.4277 | 80.2% | **66.4%** | **No** | 26.9% | 19.9% |
| LightGBM without C, D, V | 50% | 0.1132 | 50.1% | **37.9%** | **No** | 47.3% | 40.2% |
| Logistic Regression | 80% | 0.5529 | 80.0% | **66.0%** | **No** | 30.9% | 31.2% |
| Logistic Regression | 50% | 0.2162 | 50.0% | **41.2%** | **No** | 45.4% | 45.1% |

**Every target was missed.** For the selected model, the 80% threshold delivered 71.5% and the 50% threshold 40.0%. A fixed threshold does not guarantee precision on later data, so a real system would need monitoring and regular re-tuning.

## All frozen policies (false alarm costs 10)
TP = fraud caught, FP = false alarms, FN = fraud missed, TN = correctly passed.

**LightGBM, all features (selected)**

| Policy | TP | FP | FN | TN | Precision | Recall | F1 | Fraud amount missed | False-alarm cost | Total cost | vs approve all | vs 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Approve all | 0 | 0 | 3,083 | 85,498 | – | 0.0% | 0.000 | 469,609 | 0 | 469,609 | 0.0% | -28.8% |
| Flag all | 3,083 | 85,498 | 0 | 0 | 3.5% | 100.0% | 0.067 | 0 | 854,980 | 854,980 | -82.1% | -134.5% |
| 0.5 threshold | 1,093 | 236 | 1,990 | 85,262 | 82.2% | 35.5% | 0.495 | 362,223 | 2,360 | 364,583 | 22.4% | 0.0% |
| 80% precision target | 1,390 | 554 | 1,693 | 84,944 | 71.5% | 45.1% | 0.553 | 321,048 | 5,540 | 326,588 | 30.5% | 10.4% |
| 50% precision target | 1,880 | 2,816 | 1,203 | 82,682 | 40.0% | 61.0% | 0.483 | 220,891 | 28,160 | 249,051 | 47.0% | 31.7% |
| **Cost-optimal** | **2,335** | **10,835** | **748** | **74,663** | **17.7%** | **75.7%** | **0.287** | **131,403** | **108,350** | **239,753** | **48.9%** | **34.2%** |

**LightGBM without C, D, V**

| Policy | TP | FP | FN | TN | Precision | Recall | F1 | Fraud amount missed | False-alarm cost | Total cost | vs approve all | vs 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Approve all | 0 | 0 | 3,083 | 85,498 | – | 0.0% | 0.000 | 469,609 | 0 | 469,609 | 0.0% | -17.0% |
| Flag all | 3,083 | 85,498 | 0 | 0 | 3.5% | 100.0% | 0.067 | 0 | 854,980 | 854,980 | -82.1% | -113.0% |
| 0.5 threshold | 534 | 223 | 2,549 | 85,275 | 70.5% | 17.3% | 0.278 | 399,079 | 2,230 | 401,309 | 14.5% | 0.0% |
| 80% precision target | 613 | 310 | 2,470 | 85,188 | 66.4% | 19.9% | 0.306 | 385,184 | 3,100 | 388,284 | 17.3% | 3.2% |
| 50% precision target | 1,239 | 2,032 | 1,844 | 83,466 | 37.9% | 40.2% | 0.390 | 305,719 | 20,320 | 326,039 | 30.6% | 18.8% |
| **Cost-optimal** | **2,107** | **12,181** | **976** | **73,317** | **14.7%** | **68.3%** | **0.243** | **163,797** | **121,810** | **285,607** | **39.2%** | **28.8%** |

**Logistic Regression**

| Policy | TP | FP | FN | TN | Precision | Recall | F1 | Fraud amount missed | False-alarm cost | Total cost | vs approve all | vs 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Approve all | 0 | 0 | 3,083 | 85,498 | – | 0.0% | 0.000 | 469,609 | 0 | 469,609 | 0.0% | -27.9% |
| Flag all | 3,083 | 85,498 | 0 | 0 | 3.5% | 100.0% | 0.067 | 0 | 854,980 | 854,980 | -82.1% | -132.8% |
| 0.5 threshold | 1,021 | 573 | 2,062 | 84,925 | 64.1% | 33.1% | 0.437 | 361,458 | 5,730 | 367,188 | 21.8% | 0.0% |
| 80% precision target | 962 | 496 | 2,121 | 85,002 | 66.0% | 31.2% | 0.424 | 369,696 | 4,960 | 374,656 | 20.2% | -2.0% |
| 50% precision target | 1,391 | 1,983 | 1,692 | 83,515 | 41.2% | 45.1% | 0.431 | 294,380 | 19,830 | 314,210 | 33.1% | 14.4% |
| **Cost-optimal** | **2,105** | **9,976** | **978** | **75,522** | **17.4%** | **68.3%** | **0.278** | **155,498** | **99,760** | **255,258** | **45.6%** | **30.5%** |

**The cost-optimal threshold is an offline, simulated policy, not a recommendation to decline real transactions automatically.** It flags 14.9% of transactions, and 82.3% of those flags are legitimate transactions. The assumed costs leave out lost customers, review effort, recovered money and regulation.

## Sensitivity to the false-alarm cost
Each row uses the threshold frozen for that cost.

| Model | False-alarm cost | Flagged | Precision | Recall | Total cost | vs approve all (95% interval) | vs 0.5 (95% interval) | On validation, vs approve all |
|---|---|---|---|---|---|---|---|---|
| LightGBM, all features (selected) | 5 | 19.8% | 14.1% | 80.2% | 168,956 | 64.0% (59.5% to 67.9%) | 53.5% (47.2% to 58.8%) | 77.5% |
| LightGBM, all features (selected) | 10 | 14.9% | 17.7% | 75.7% | 239,753 | 48.9% (42.2% to 54.8%) | 34.2% (25.8% to 41.5%) | 67.5% |
| LightGBM, all features (selected) | 25 | 6.3% | 35.3% | 63.5% | 294,873 | 37.2% (30.2% to 43.8%) | 19.9% (12.4% to 26.8%) | 54.0% |
| LightGBM without C, D, V | 5 | 18.0% | 13.7% | 70.8% | 221,658 | 52.8% (46.2% to 58.6%) | 44.6% (37.1% to 50.9%) | 67.2% |
| LightGBM without C, D, V | 10 | 16.1% | 14.7% | 68.3% | 285,607 | 39.2% (31.5% to 46.0%) | 28.8% (20.1% to 36.4%) | 56.8% |
| LightGBM without C, D, V | 25 | 4.5% | 33.6% | 43.2% | 359,800 | 23.4% (17.4% to 28.8%) | 11.1% (5.6% to 15.8%) | 42.7% |
| Logistic Regression | 5 | 21.2% | 12.5% | 76.0% | 200,776 | 57.2% (52.5% to 61.7%) | 44.9% (39.1% to 50.1%) | 66.9% |
| Logistic Regression | 10 | 13.6% | 17.4% | 68.3% | 255,258 | 45.6% (40.8% to 50.3%) | 30.5% (24.7% to 35.8%) | 55.5% |
| Logistic Regression | 25 | 7.4% | 26.9% | 56.9% | 338,637 | 27.9% (21.5% to 33.8%) | 9.9% (2.6% to 16.7%) | 41.4% |

For every model and cost, the cost-optimal threshold remained cheaper than approving everything, flagging everything and a 0.5 threshold. **It was not always the cheapest policy on the test set:**

- LightGBM, all features (selected) at a cost of 25: 50% precision target cost 291,291 against 294,873
- LightGBM without C, D, V at a cost of 25: 50% precision target cost 356,519 against 359,800

The thresholds were optimal for validation, not for this later period. Results for all policies at costs of 5 and 25 are in `reports/test_results.json`.

## Differences between models
| Comparison | AP difference (95% interval) | Cost saving, false alarm 5 (95% interval) | Cost saving, false alarm 10 (95% interval) | Cost saving, false alarm 25 (95% interval) |
|---|---|---|---|---|
| LightGBM, all features (selected) vs Logistic Regression | +0.116 (+0.085 to +0.145) | 15.8% (6.8% to 23.9%) | 6.1% (-5.0% to 15.1%) | 12.9% (3.0% to 21.2%) |
| LightGBM, all features (selected) vs LightGBM without C, D, V | +0.183 (+0.156 to +0.208) | 23.8% (16.5% to 30.3%) | 16.1% (10.0% to 21.7%) | 18.0% (13.1% to 22.6%) |
| LightGBM without C, D, V vs Logistic Regression | -0.067 (-0.102 to -0.030) | -10.4% (-24.4% to 1.8%) | -11.9% (-23.2% to -1.8%) | -6.2% (-16.0% to 2.4%) |

A positive cost saving means the first model is cheaper.

**How to read the intervals.** Whole days were resampled 2,000 times, using the same days for every model, so comparisons are paired. They have limits:
- Only 31 days are available.
- Neighbouring days and repeated cards are related, so intervals are somewhat too narrow.
- A few large frauds drive costs.
- They cover variation within this month, not a different month, new fraud tactics, retraining or other cost assumptions.

## Error analysis (selected model, cost-optimal threshold)
It missed 748 of 3,083 frauds, worth 131,403, and flagged 10,835 legitimate transactions.

### By product
| Product | Transactions | Fraud | Missed | Share of fraud missed | (validation) | Fraud amount missed | False alarms | Share of legitimate flagged | (validation) |
|---|---|---|---|---|---|---|---|---|---|
| W | 69,468 | 1,293 | 535 | **41.4%** | 26.5% | 117,202 | 6,049 | **8.9%** | 7.4% |
| C | 9,388 | 1,270 | 95 | **7.5%** | 9.7% | 3,806 | 2,469 | **30.4%** | 22.4% |
| R | 4,190 | 212 | 24 | **11.3%** | 5.0% | 4,325 | 442 | **11.1%** | 7.7% |
| S | 2,973 | 144 | 51 | **35.4%** | 16.8% | 2,095 | 1,460 | **51.6%** | 12.6% |
| H | 2,562 | 164 | 43 | **26.2%** | 13.6% | 3,975 | 415 | **17.3%** | 13.5% |

- **Product W holds 89% of the missed fraud amount.** It misses 41.4% of fraud there, up from 26.5%. In training, this product never had an identity record.
- **Product S changed most.** Its volume roughly doubled (1,450 to 2,973), and 51.6% of its legitimate transactions were flagged, up from 12.6%.

### By amount
| Amount | Transactions | Fraud | Missed | Share of fraud missed | (validation) | Fraud amount missed | False alarms | Share of legitimate flagged | (validation) |
|---|---|---|---|---|---|---|---|---|---|
| under 25 | 6,548 | 544 | 54 | **9.9%** | 16.9% | 835 | 1,159 | **19.3%** | 13.5% |
| 25-50 | 21,782 | 664 | 162 | **24.4%** | 16.9% | 5,858 | 1,823 | **8.6%** | 6.9% |
| 50-100 | 23,943 | 660 | 189 | **28.6%** | 18.8% | 12,597 | 2,247 | **9.7%** | 7.4% |
| 100-250 | 26,770 | 732 | 215 | **29.4%** | 19.9% | 29,167 | 3,926 | **15.1%** | 9.0% |
| 250-1,000 | 8,243 | 440 | 107 | **24.3%** | 16.3% | 50,941 | 1,431 | **18.3%** | 14.5% |
| 1,000 and over | 1,295 | 43 | 21 | **48.8%** | 18.2% | 32,004 | 249 | **19.9%** | 19.2% |

- **Large frauds are missed most often:** 21 of 43 at 1,000 or more. The group is small, but costly.
- **Small frauds are caught best,** with only 9.9% missed under 25.
- The largest 10% of missed frauds make up 50% of the missed amount. The policy looks only at the score, so it can't give large transactions extra caution.

### By week
| Test week | Transactions | Fraud | Missed | Share of fraud missed | (validation) | Fraud amount missed | False alarms | Share of legitimate flagged | (validation) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 21,975 | 675 | 165 | **24.4%** | 10.9% | 31,567 | 2,144 | **10.1%** | 8.9% |
| 2 | 20,656 | 633 | 154 | **24.3%** | 17.0% | 24,704 | 2,669 | **13.3%** | 8.3% |
| 3 | 20,508 | 720 | 206 | **28.6%** | 22.1% | 34,323 | 3,184 | **16.1%** | 8.9% |
| 4 | 17,818 | 736 | 149 | **20.2%** | 24.2% | 30,373 | 1,980 | **11.6%** | 9.5% |
| 5 | 7,624 | 319 | 74 | **23.2%** | 18.9% | 10,435 | 858 | **11.7%** | 10.2% |

The validation columns show the same week number of the validation period.

![Error analysis](figures/16_error_analysis.png)

## Features and computing cost
Feature importance was measured on validation in Phase 3 and was not recomputed on the test set. The groups that mattered most were `C` (counts), card fields and `V` (see `validation_report.md`).

| Model | Training time | Scoring the test set | Per 1,000 transactions |
|---|---|---|---|
| LightGBM, all features (selected) | 281 s | 6.4 s | 72 ms |
| LightGBM without C, D, V | 48 s | 1.5 s | 16 ms |
| Logistic Regression | 464 s | 1.0 s | 12 ms |

## Audit
**19 of 20 checks met their original criterion; one did not** (see the disclosures). Metrics were recomputed from the raw CSV and saved predictions with scikit-learn and plain arithmetic, without the project's own metric code.

| Area | Check | Result | Detail |
|---|---|---|---|
| Test contamination | Predictions unchanged since scoring (checksum) | Met |  |
| Test contamination | Test set scored exactly once | Met | opened 2026-12-19T19:30:00+00:00 |
| Test contamination | Models and thresholds frozen before the test set was opened | Met | 2026-12-19T19:18:59+00:00 < 2026-12-19T19:24:07+00:00 < 2026-12-19T19:30:00+00:00 |
| Test contamination | Frozen files identical to the Phase 4 commit | Met | 7 files |
| Test contamination | Evaluation code was committed before scoring | Met | 78f490b |
| Data leakage | All three models scored the same transactions, in the same order | Met | 88,581 rows |
| Data leakage | No transaction ID in more than one split | Met |  |
| Data leakage | Every test transaction is later than all training and validation ones | Met |  |
| Data leakage | selected_run: no label, ID or raw time input; fitted on training rows only | Met | 440 inputs, 413,378 rows |
| Data leakage | restricted_run: no label, ID or raw time input; fitted on training rows only | Met | 73 inputs, 413,378 rows |
| Data leakage | baseline_run: no label, ID or raw time input; fitted on training rows only | Met | 440 inputs, 413,378 rows |
| Data leakage | Fitted product medians equal the raw training medians | Met |  |
| Data leakage | At most 0.1% of test rows exactly repeat a training row's transaction fields | **Not met** | 180 rows (0.20%), 1 fraud |
| Metric definitions | Every reported test metric and cost matches the independent recalculation | Met | 537 values, largest relative difference 2.5e-16 |
| Metric definitions | No-skill AP equals the test fraud rate | Met | 0.03480 |
| Threshold selection | Reported policies use the frozen thresholds exactly | Met |  |
| Threshold selection | Frozen cost thresholds are the cheapest on validation | Met | no validation score on a 400-point grid is cheaper |
| Reproducibility | Frozen models reproduce their saved validation scores exactly | Met |  |
| Reproducibility | Installed packages match requirements.txt | Met | 13 packages |
| Reproducibility | No data, models or credentials in Git | Met | 78 tracked files |

### Disclosures
- **Test-set reuse: none.** It was scored once, and no model, threshold or setting changed afterwards. The analysis code ran again on the saved predictions to produce this report.
- **Earlier contact with test labels.** Phase 0 counted fraud over the whole labeled file, and Phase 2 checked that labels matched the raw file. Neither influenced a decision, but together with training and validation counts, the test fraud rate could have been worked out.
- **One audit criterion was not met, and I changed it after seeing the result.** The original check allowed at most 0.1% of test rows to repeat a training row's transaction fields exactly. It found 0.20% (180 rows, 1 fraud). I first replaced it with an effect-based check that passed, and reported 20 of 20. That was misleading, so the original criterion is restored here as not met.
- **Post-hoc sensitivity check.** Leaving those 180 rows out changes AP by at most 0.0003. This analysis was chosen after seeing the repeats, so it describes their effect but doesn't count as a passed check. Why the rows repeat is unknown; repeat purchases are one possibility.
- **Rounding.** The rehearsal on validation showed a difference of 4 × 10⁻¹¹ in Logistic Regression's AP between 32-bit and 64-bit sums. It has no effect on reported values.
- **No bug affecting the results was found.**

### Methodology review
| Question | Finding |
|---|---|
| Was anything tuned on test data? | No. The code refuses to score the test set twice, and frozen files match the Phase 4 commit |
| Are metrics correctly defined? | Yes. AP is the step-wise summary of the precision-recall curve, and no-skill AP equals the fraud rate |
| Are statistical conclusions sound? | Differences are reported with paired intervals, and the one that includes zero is described as not established |
| Are business claims justified? | Only as simulated costs under stated assumptions |
| Can it be reproduced? | Package versions are pinned, and frozen models reproduce their saved scores exactly. Retraining from scratch was not repeated |

## Limitations
- Results come from one data provider, one test month and one random seed.
- `C`, `D` and `V` may include information not available at transaction time.
- Labels can take up to 120 days to mature, so a real system could not train on data this recent.
- The same cards appear in training and test, so this doesn't measure performance on entirely new customers.
- Costs are assumptions, and they drive both the thresholds and the savings.
