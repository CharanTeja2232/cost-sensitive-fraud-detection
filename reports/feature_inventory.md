# Feature inventory and preprocessing (Phase 2, log transform revised in Phase 3)

Code: `src/features.py`. Measurements: `reports/preprocessing_summary.json`, produced by `python -m scripts.build_features`.
All statistics are fitted on the 413,378 training rows only.

## Feature sets
Both sets share the same preprocessing, so the Phase 3 ablation changes one thing: the engineered features.

| | Raw | Engineered |
|---|---|---|
| Numeric inputs | 381 | 381 |
| Categorical inputs | 49 | 49 |
| Engineered features | 0 | 10 |
| **LightGBM input columns** | **430** | **440** |
| **Logistic Regression columns after encoding** | **1,928** | **1,960** |
| "No identity record" and "blank field" | Treated the same | Kept separate |

## Engineered features
| Feature | Definition | Learned from training | Missing or unseen values | Why |
|---|---|---|---|---|
| `amt_vs_product_log_ratio` | log(amount ÷ product's median amount) | 5 product medians, plus the overall median | Unseen or missing product: overall training median | Fraud amounts are higher *within* product (delta 0.21) but not overall |
| `has_identity` | 1 if an identity record exists | – | Always known after the join | Product-adjusted odds ratio 2.20 |
| `id_fields_missing` | Number of blank identity fields, out of 40 | – | Left missing when there is no record | Blank fields carry different information from a missing record |
| `*_log_count` (6 features) | log(1 + training count of the value) for `card1`, `card2`, `addr1`, `P_emaildomain`, `R_emaildomain`, `DeviceInfo` | Value counts | Unseen: 0. Missing: left missing | Keeps "how common is this value" for categories pooled as rare |
| `relative_hour` | (`TransactionDT` ÷ 3600) mod 24 | – | Always known | Fraud rate varies from about 2% to 10% by hour |

- **`relative_hour` is not a local clock hour.** The reference time and the customers' time zones are undisclosed.
- **Log amount is not a separate column.** The Logistic Regression pipeline already logs the amount in both feature sets (see the audit below). LightGBM splits on order, so a log would not change its choices.
- **`amt_vs_product_log_ratio` should help LightGBM more.** For Logistic Regression it is almost a combination of log amount and the product indicators, which the model already has.

## Excluded columns
| Column | Reason |
|---|---|
| `isFraud` | The label. Never read by the feature code (tested) |
| `TransactionID` | Identifier that increases with time |
| `TransactionDT` | Raw time. Later periods fall outside the training range. Used only to derive `relative_hour` |
| `V107` | Constant in training |
| Past fraud labels of the same card, account or email | Not built. Chargebacks can arrive weeks later, so they may not be known at transaction time |

## Missing identity record vs blank identity field
| | No identity record | Record exists, field blank |
|---|---|---|
| Category code (engineered set) | 0 | 1 |
| `has_identity` | 0 | 1 |
| `id_fields_missing` | Missing (not applicable) | Count of blanks |
| Logistic Regression flag on numeric identity fields | Off | On |

## Categorical values
- Categories seen fewer than 100 times in training are pooled as "rare". **A category never seen in training gets the same code.**
- Logistic Regression: if a column had no rare or missing values in training, such a value becomes all zeros, so that column adds nothing to the score.
- In validation, 25.8% of rows have a `card1` value that is rare or unseen (1.1% unseen). `card1_log_count` still separates the rare values from each other.

## Pipelines
**Logistic Regression** (sparse matrix)
1. Raw numerics: signed log for selected skewed columns (see the audit below), median imputation, scaling without centring, so zeros stay zero.
2. One missing-value flag per block of columns that go missing together (32 flags instead of hundreds).
3. Sparse one-hot encoding of categories and relative hour.

**LightGBM:** numeric gaps are passed through as missing, and categories as integer codes for native categorical splits.

## Log-transform audit (Logistic Regression only)
Phase 2 logged all 381 raw numeric inputs. The audit, on training data only, found that this **increased absolute skewness in 23 columns**, mostly small counts and `V` ranks that were already roughly symmetric. The rule is now selective.

- **Rule:** log a column only if its absolute training skewness is above 2 **and** the log reduces it. Both conditions are fitted on training data. The cut-off of 2 is a rule of thumb and was not tuned.
- **Result:** 331 columns are logged and 50 are left as they are (37 `V`, 7 `D`, 6 `id_`).
- **Example:** the amount's skewness falls from 17.6 to 0.5, and it is logged. `id_03` would have gone from 0.3 to 3.2, so it is not.

| Values | Handling by sign(x) · log(1 + \|x\|) |
|---|---|
| Zero | Stays exactly 0, so the matrix stays sparse |
| Positive | log(1 + x): large values are compressed, order is kept |
| Negative (15 columns have some) | Mirror image of the positive side, so no shift or clipping is needed and order is kept |
| Missing | Stays missing until imputation |

**Why log at all:** Logistic Regression is linear in its inputs, so a few extreme values can dominate a coefficient. Median skewness before the log was 20.6 for `C` and 11.8 for `V`. LightGBM does not need this step and does not use it.

## Measured cost
Each run had its own process, two at a time, with 8 threads configured.

| Pipeline | Fit + transform training | Transform validation (88,581 rows) | Training matrix | Peak process memory |
|---|---|---|---|---|
| Logistic Regression, raw | 24.9 s | 1.0 s | 741 MiB | 4.5 GiB |
| Logistic Regression, engineered | 24.0 s | 1.4 s | 689 MiB | 5.5 GiB |
| LightGBM, raw | 1.3 s | 0.1 s | 678 MiB | 2.2 GiB |
| LightGBM, engineered | 1.6 s | 0.1 s | 694 MiB | 3.5 GiB |

The engineered Logistic Regression matrix is 11% non-zero. Stored densely, it would need 3,091 MiB instead of 689.

## Availability and leakage risk of the provided features
For a feature to be legitimate, its value must have been known when the transaction was scored. Most of these fields are masked, so this often **cannot be verified**.

| Family (inputs) | Provider's description | Known at transaction time? | Risk |
|---|---|---|---|
| Amount, product, card, address, email (12) | Payment details | Reasonable to assume | Low |
| `dist1`–`dist2` (2) | "Distance" | Likely, but undefined | Low to medium |
| `M1`–`M9` (9) | Matches, such as names on card and address | Likely, from authorization checks | Low to medium |
| Identity and device fields (40), `has_identity` | Network and digital-signature data collected by the provider's fraud system | Probably, but we don't know *when* or *why* a record is created | Medium: if records were collected more often for suspicious cases, the flag partly reflects earlier screening |
| `C1`–`C14` (14) | Counts, such as addresses linked to the card; meaning masked | **Unverified.** Counts might include later transactions | Medium to high |
| `D1`–`D15` (15) | Time gaps, such as days since the previous transaction | **Unverified.** 28 training values are negative, which a simple "days since" would not produce | Medium to high |
| `V` (338) | "Ranking, counting, and other entity relations" | **Unverified.** Windows and sources undisclosed | Medium to high |

**The single-feature screen in Phase 1 does not show there is no leakage.** Its best ROC-AUC was 0.746, which rules out only an obvious copy of the label. It cannot detect leakage that is spread over several features, appears only in combination, or comes from counts that include future transactions.

**What this means for results:** performance depends on the provider having computed `C`, `D` and `V` using past data only. A LightGBM model without these families shows how much the result depends on them: on the held-out test set its Average Precision is 0.368, against 0.552 with them (see the [evaluation report](evaluation_report.md)).

## Guards that are tested
- Transforming later data leaves every fitted value unchanged (4 pipeline combinations on test data, and on the real validation set). A control confirms the check does react when later rows are allowed into fitting.
- Each row is transformed independently of the others.
- Flipping or removing the label changes nothing.
- The saved real preprocessor has the training period's row count, time range, product medians and `card1` count total.

## Limitations
- **Counts look ahead within training.** An early training row sees counts from the full training period. Validation and test are unaffected, but training rows can never show a count of 0, while unseen values later can.
- **Fixed statistics age.** Medians and counts are not updated over the validation and test periods.
- **One flag per missing block.** If columns in a block stop going missing together later, Logistic Regression won't notice.
- **The threshold of 100 is a judgment call,** set before any validation result.
- **No gap between periods.** Training labels near the boundary may not have been known yet in practice.
