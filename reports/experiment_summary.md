# One-page experiment summary

**Question.** Can a model rank online transactions by fraud risk well enough to lower the combined cost of missed fraud and false alarms? This is an offline study with simulated costs, not a deployed system.

**Data.** IEEE-CIS Fraud Detection: 590,540 labeled transactions over 182 days, 20,663 of them fraud (3.5%).

**Test method.** A chronological split: 413,378 training, 88,581 validation and 88,581 test transactions. Preprocessing and models used training data only. Model choice and thresholds used validation only. Models, thresholds and code were then frozen, and the test set was scored once.

## Held-out results

| | LightGBM (selected) | LightGBM without `C`, `D`, `V` | Logistic Regression | No skill |
|---|---|---|---|---|
| Average Precision | **0.552** | 0.368 | 0.435 | 0.035 |
| Validation Average Precision | 0.656 | 0.497 | 0.492 | 0.034 |
| ROC-AUC | 0.895 | 0.841 | 0.863 | 0.500 |
| Simulated cost reduction vs approving everything | **48.9%** | 39.2% | 45.6% | – |
| Recall / precision at that threshold | 75.7% / 17.7% | 68.3% / 14.7% | 68.3% / 17.4% | – |

**Cost model (assumed).** A missed fraud costs the transaction amount, a false alarm costs 10 units, and correct decisions cost nothing. The saving is 64.0% if a false alarm costs 5, and 37.2% if it costs 25.

**Statistical findings (training period)**
- Fraud amounts are higher within every product (Cliff's delta 0.21), but product mix hides this overall (−0.001).
- Transactions with an identity record have 2.20 times the odds of fraud after adjusting for product, down from 3.60 unadjusted.
- Fraud clusters by day and card, so ordinary confidence intervals are far too narrow.

**Main trade-offs**
- **Catching fraud vs disturbing customers.** The cost-optimal threshold catches 75.7% of fraud but flags 14.9% of transactions. The 80% precision threshold flags far fewer (2.2%) but catches only 45.1%.
- **Accuracy of ranking vs simplicity.** LightGBM ranks fraud better than Logistic Regression (+0.116 AP, 95% interval 0.085 to 0.145). Its 6.1% cost advantage is within noise (−5.0% to 15.1%).
- **Performance vs trust in features.** Removing the features whose timing can't be verified costs 0.183 AP.

**What to be careful about**
- Results fell from validation to test, and the cause is not established.
- Both precision targets were missed: 71.5% instead of 80%, and 40.0% instead of 50%.
- `C`, `D` and `V` may contain information that wasn't available at transaction time. No model here is proven free of leakage.
- One of 20 audit criteria was not met: 180 test rows repeat a training row's transaction fields. A post-hoc check found leaving them out changes AP by 0.0003.
- The engineered features made no measurable difference to LightGBM.

Full details: [evaluation report](evaluation_report.md).
