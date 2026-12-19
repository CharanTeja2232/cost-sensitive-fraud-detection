# Experiment protocol (pre-registered)

Written in Phase 0 on 2026-12-19, **before any label distribution, feature relationship or model result was inspected.**
The frozen values live in `configs/experiment.yaml` (items marked `[FROZEN Phase 0]`).
Any later change is logged in `PROGRESS.md` with its reason and whether it happened before or after test labels were opened.

## 1. Data
- Source: Kaggle competition `ieee-fraud-detection` (data by Vesta Corporation). Files used: `train_transaction.csv` and `train_identity.csv`.
- Licence (competition rules s.7): non-commercial use, including academic research and education. No redistribution. Raw data is never committed to Git.
- `test_*.csv` from the competition is unlabeled and is never downloaded or used.
- Join: transactions LEFT JOIN identity on `TransactionID`, validated as one-to-one. Transactions without identity are kept, flagged by `has_identity`.
- Definitions from the competition host's data post (discussion/101203):
  - `TransactionDT` is a timedelta in seconds from an undisclosed reference time. It is not a real timestamp.
  - `TransactionAmt` is described as a payment amount in USD.
  - **Labels:** a reported chargeback marks that card's transaction as fraud (`isFraud=1`). Later transactions linked by user account, email or billing address are also labeled fraud. A transaction is labeled legitimate (`isFraud=0`) if nothing is reported within 120 days.

## 2. Split (chronological)
- Rows are sorted by `TransactionDT`, then `TransactionID`.
- The split is 70% train, 15% validation and 15% test by row count.
- Each boundary moves forward to the next change in `TransactionDT`, so no timestamp is split across two sets.
- Split prevalence is reported for validation and test, but those labels are not used for any analysis before Phase 3 (validation) or Phase 5 (test).
- EDA and statistical tests of labels and feature relationships use the **training period only**.

## 3. What each split may be used for
| Use | Train | Validation | Test |
|---|---|---|---|
| Fit imputers, encoders, frequency maps, scalers | ✓ | ✗ | ✗ |
| Fit model weights | ✓ | ✗ | ✗ |
| Early stopping, the small hyperparameter search, model selection (AP) | ✗ | ✓ | ✗ |
| Choosing thresholds (cost-optimal, precision-constrained) | ✗ | ✓ | ✗ |
| Final reported metrics | ✗ | ✗ | ✓ (once, after freeze) |

Validation is reused for early stopping, tuning, model selection and thresholds, so **validation metrics are optimistically biased.** Only test-set numbers are reported as final.

## 4. Models
1. No-skill baseline: a constant score equal to the training fraud prevalence.
2. Logistic Regression (sparse one-hot encoding plus scaled numerics), unweighted vs `class_weight="balanced"`.
3. LightGBM (native handling of NaN and categoricals), unweighted vs class-weighted, with early stopping on validation and a small predefined search of at most 6 configurations.
4. No SMOTE or other resampling.
5. One ablation: the same model with and without engineered features.

## 5. Metrics
- **Primary:** Average Precision (AP), the step-wise summary of the precision-recall curve (`sklearn.metrics.average_precision_score`).
- **Secondary:** ROC-AUC, plus precision, recall, F1 and the confusion matrix at each frozen threshold.
- **Precision targets:** the primary target is precision ≥ 0.80. A secondary target of precision ≥ 0.50 is pre-registered now, so a fallback is not picked after seeing results. For each target, the threshold with the highest validation recall whose validation precision reaches the target is chosen on validation, then applied unchanged to test, where the actual test precision is reported. If a target is not reachable with meaningful recall, that is reported as is.

## 6. Cost model (hypothetical)
- `Total cost = Σ_missed fraud TransactionAmt + FP_cost × #false positives`
- FP_cost is 10 (primary), with sensitivity runs at 5, 10 and 25. These are simulated costs, not PayPal's costs or realized losses.
- Policies compared: approve-all, threshold 0.5, cost-optimal threshold (chosen on validation), and precision-constrained threshold (chosen on validation).
- All thresholds are frozen before test evaluation. Cost reductions are always stated relative to a named baseline.

## 7. Freeze and test
- Before opening test labels, the model choice, feature pipeline, hyperparameters, thresholds and metric code are frozen and saved to `artifacts/frozen_config.json`.
- The test set is scored once. Logistic Regression and LightGBM are both reported, but the test results are not used to reselect the model.
- If a bug forces a change after the test set has been seen, the test reuse is disclosed and the holdout is no longer called untouched.

## 8. Known methodological risks (decided in Phase 0)
1. **Label propagation and entity overlap.** Fraud labels spread to linked later transactions, and the same cards and accounts appear across time. Chronological splitting avoids training on the future. However, the test set still contains entities seen in training. That is realistic for a production model, but it is not a "new customer" estimate.
2. **Label delay.** Labels mature over up to 120 days. A contiguous split assumes the last training-period labels were already known when training happened, which is optimistic. No gap (embargo) is used; this is disclosed as a limitation.
3. **Anonymized Vesta features (C, D, M, V).** How they were built is undisclosed, so we cannot prove they use only past data. They are used as provided, with this caveat.
4. **Non-independent rows.** Repeated cards and users make p-values and naive bootstrap intervals overconfident. Statistical tests report effect sizes, and any confidence intervals use time-block bootstrap.
5. **Large n.** With hundreds of thousands of rows, tiny effects come out "significant". Conclusions rely on effect sizes, not p-values, and associations are not read as causal.
6. **Relative time.** Hour-of-day and day features assume `TransactionDT` mod 86400 corresponds to a daily cycle, which is unverified because the reference time is unknown.
7. **Cost model.** The missed-fraud cost is the full amount (no recovery, no fees). The false-positive cost is flat (no churn, no margin). Both are simplifications; the sensitivity runs cover only the false-positive cost.
