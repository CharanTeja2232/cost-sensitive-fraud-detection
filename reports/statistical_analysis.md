# Statistical analysis (Phase 1)

Scope: **training period only**: n = 413,378 transactions, of which 14,538 are fraud (3.52%). All numbers come from `python -m scripts.eda` (`reports/eda_results.json`).

## How to read these results
- **Rows are not independent.** Fraud clusters by day and by card, so p-values are far too small and ordinary confidence intervals too narrow. Conclusions rest on effect sizes.
- **Intervals marked "day bootstrap"** resample whole days (1,000 resamples), which keeps within-day dependence. They are still somewhat narrow, because neighbouring days are correlated and cards reappear across days.
- **Associations are not causes.** Nothing here shows that a product, device or amount causes fraud.
- **Planned vs exploratory.** The amount test, chi-square tests and identity analysis were planned. The product-stratified amount effect, the Kolmogorov–Smirnov distance and the week-adjusted check were added after seeing the first results, so they are exploratory.

## 1. Class imbalance and dependence
| Measure | Value |
|---|---|
| Fraud rate | 3.52% |
| 95% interval assuming independent rows | 3.46% – 3.57% |
| 95% interval, day bootstrap | 3.31% – 3.73% (**3.8 times wider**) |
| Daily fraud rate, lowest to highest | 1.10% – 6.99% |
| Correlation of the daily rate with the previous day | 0.45 |

Using a rough card proxy (`card1`–`card6` plus `addr1`, 37,073 distinct values):
- 96% of rows belong to a proxy that appears more than once.
- The fraud rate is **48.1%** when the proxy's previous transaction was fraud (n = 13,463) and **1.96%** when it was not.

This matches the documented labeling rule, where later linked transactions are also marked as fraud. The proxy is coarse: its largest value covers 7,156 rows, so it can merge different customers.

## 2. Transaction amount: fraud vs legitimate
| | n | 5th pct | 25th | Median | 75th | 95th | Mean |
|---|---|---|---|---|---|---|---|
| Fraud | 14,538 | 13.29 | 34.75 | 75.00 | 171.00 | 490.00 | 145.64 |
| Legitimate | 398,840 | 20.76 | 43.95 | 68.95 | 125.00 | 437.00 | 134.20 |

**Test:** two-sided Mann-Whitney U. It compares ranks: does a random fraud amount tend to exceed a random legitimate amount? It is a test of medians only if both distributions have the same shape, which is not the case here.

| Comparison | P(fraud amount higher)* | Cliff's delta | 95% interval (day bootstrap) | p-value |
|---|---|---|---|---|
| **All transactions** | 0.499 | **−0.001** | −0.022 to 0.021 | 0.80 |
| **Within product** (pair-weighted) | 0.607 | **0.214** | 0.194 to 0.234 | – |
| Product W | 0.613 | 0.226 | – | 2 × 10⁻²⁰³ |
| Product C | 0.529 | 0.058 | – | 2 × 10⁻¹² |
| Product H | 0.789 | 0.578 | – | 3 × 10⁻²⁷⁶ |
| Product R | 0.713 | 0.426 | – | 3 × 10⁻¹²⁷ |
| Product S | 0.571 | 0.143 | – | 5 × 10⁻⁷ |

*Ties count as half.

**Interpretation**
1. **Overall, fraud amounts do not tend to rank higher or lower** than legitimate ones, even though the medians differ (75.00 vs 68.95).
2. **That does not mean the distributions are equal.** Fraud is more spread out: the fraud rate is 5.5% in the lowest amount decile and 5.1% in the highest, against 1.9–2.0% in two of the middle deciles (figure 2). These opposite effects cancel in a rank test. The largest gap between the cumulative distributions (Kolmogorov–Smirnov D) is 0.077, at an amount of 136.
3. **Product mix hides a within-product pattern (Simpson's paradox).** In every product, fraud amounts tend to be higher. But product C has low amounts and makes up 38% of fraud against 11% of legitimate transactions, which pulls the overall comparison back to zero.

**Sensitivity:** with one random transaction per card proxy (1,081 fraud, 35,992 legitimate), the overall delta becomes 0.195. This sample contains far less product C fraud (19% of fraud instead of 38%), so the overall figure depends on which unit is counted. The within-product result is the safer statement.

## 3. Categorical features and fraud
**Test:** Pearson chi-square on category × fraud tables, with missing values as their own category. Where an expected cell count was below 5, the smallest categories were pooled until every expected count was at least 5. Effect size is bias-corrected Cramér's V. Holm correction covers the 10 tests.

| Feature | Levels (before → after pooling) | Smallest expected count (before → after) | Chi-square (df) | Holm p | Cramér's V | 95% interval (day bootstrap) |
|---|---|---|---|---|---|---|
| `R_emaildomain` | 61 → 28 | 0.25 → 5.06 | 11,254 (27) | < 10⁻³⁰⁰ | **0.165** | 0.145 – 0.187 |
| `ProductCD` | 5 | 253 | 10,677 (4) | < 10⁻³⁰⁰ | **0.161** | 0.148 – 0.175 |
| `M4` | 4 | 1,257 | 8,637 (3) | < 10⁻³⁰⁰ | **0.145** | 0.134 – 0.157 |
| `DeviceType` | 3 | 1,457 | 7,757 (2) | < 10⁻³⁰⁰ | **0.137** | 0.116 – 0.158 |
| `has_identity` | 2 | 3,865 | 6,356 (1) | < 10⁻³⁰⁰ | **0.124** | 0.103 – 0.146 |
| `card6` (card type) | 5 → 3 | 0.53 → 30.6 | 4,142 (2) | < 10⁻³⁰⁰ | **0.100** | 0.088 – 0.113 |
| `P_emaildomain` | 60 → 41 | 0.91 → 5.13 | 2,503 (40) | < 10⁻³⁰⁰ | 0.077 | 0.070 – 0.088 |
| Amount decile | 10 | 846 | 1,592 (9) | < 10⁻³⁰⁰ | 0.062 | 0.055 – 0.070 |
| Relative hour | 24 | 55.6 | 1,561 (23) | < 10⁻³⁰⁰ | 0.061 | 0.053 – 0.072 |
| `card4` (card network) | 5 | 29.2 | 145 (4) | 3 × 10⁻³⁰ | 0.018 | 0.012 – 0.027 |

- **`card4` shows why p-values mislead here:** p is about 10⁻³⁰, yet the association is close to nothing (V = 0.018).
- V looks small throughout because fraud is rare. The practical gaps can still be large: 11.2% of product C transactions are fraud against 2.1% of product W, a 5.4-fold difference.
- **Pooling:** for `card6`, "charge card" and "debit or credit" had only 44 rows between them, too few even when combined, so the 826 missing values joined the pool. The email features pooled 20 and 34 rare domains (1,599 and 1,392 rows).
- These features overlap. `DeviceType`, `has_identity` and `R_emaildomain` all partly encode the product.

## 4. Does having an identity record predict fraud?
| Comparison | With record | Without record | Odds ratio | 95% interval |
|---|---|---|---|---|
| All transactions | 7.31% (n = 109,911) | 2.14% (n = 303,467) | 3.60 | 3.49 – 3.73 (independent rows) |
| Adjusted for product (Mantel-Haenszel) | – | – | **2.20** | 1.81 – 2.66 (day bootstrap) |
| Product C only | 11.82% (n = 44,699) | 5.71% (n = 5,307) | **2.21** | 1.82 – 2.69 (day bootstrap) |
| Product C, adjusted for week | – | – | 2.15 | – |

- **Part of the raw effect is product mix.** Product W is 72% of transactions, has the lowest fraud rate and never has an identity record.
- **An association remains in product C,** and adjusting for week barely changes it.
- **This is effectively a product C finding.** Products H, R and S have only 98, 125 and 26 transactions without a record, too few to say anything. Product W has no comparison at all.

### Missing individual fields (only transactions that have a record)
| Field | Fraud rate, field missing | Fraud rate, field present | Raw odds ratio | Product-adjusted odds ratio (day bootstrap 95%) |
|---|---|---|---|---|
| `id_30` | 11.2% | 4.3% | 2.85 | **0.90** (0.63 – 1.18) |
| `DeviceInfo` | 9.9% | 6.8% | 1.51 | **0.92** (0.80 – 1.06) |
| `id_14` | 11.5% | 4.3% | 2.92 | 1.64 (1.34 – 2.05) |
| `id_02` | 1.7% | 7.4% | 0.21 | 0.23 (0.14 – 0.36) |

For `id_30` and `DeviceInfo`, the apparent effect disappears once product is accounted for. For `id_02` it remains: a record with this field blank (2,480 rows) is associated with much *less* fraud. So the two kinds of missingness carry different information and should be separate inputs.

## 5. Fraud over time
- The weekly fraud rate ranges from 2.1% (week 4) to 5.1% (week 17), so a model will face changing conditions.
- By relative hour, the rate peaks at 10.0% in hour 8, when volume is near its lowest (1,969 transactions). Fraud *counts* are lower then too (197, against 1,079 in hour 23). The rate rises because legitimate volume falls faster.
- The true clock hour is unknown, because the reference time is undisclosed.

## Main findings
1. Fraud is 3.5% of transactions and strongly clustered, so treating rows as independent overstates certainty (interval 3.8 times too narrow).
2. Amount has no overall rank difference (delta −0.001) but a consistent within-product one (delta 0.21). **Amount relative to the product's typical amount** should be more informative than amount alone.
3. Having an identity record is associated with about twice the odds of fraud in product C. The raw odds ratio of 3.6 is inflated by product mix.
4. Missing records and missing fields behave differently, and some apparent field effects are only product effects.
5. Statistical significance is uninformative at this sample size; effect sizes separate useful features from negligible ones.

## Limitations
- Labels mature over up to 120 days and spread to linked transactions. There is no gap between training and validation, so the evaluation assumes recent labels were already known.
- The stratified results adjust for product, or product C by week, only. Other confounders remain.
- All findings describe one provider's data over 120 days.
