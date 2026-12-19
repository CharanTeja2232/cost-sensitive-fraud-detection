# Cost-Sensitive Financial Fraud Detection and Risk Scoring

An offline research project that scores online transactions for fraud risk and turns the scores into decisions under an explicit, simulated cost model. It uses the IEEE-CIS Fraud Detection dataset: 590,540 labeled transactions, 3.5% fraud.

**This is a research prototype.** It has not been deployed. All costs are simulated, not real losses or savings.

## Results at a glance
Held-out test set: the last 88,581 transactions (3,083 fraud), from 31 to 62 days after training ends. Models and thresholds were frozen first, and the test set was scored once.

| | LightGBM, all features (selected) | LightGBM without `C`, `D`, `V` | Logistic Regression | No skill |
|---|---|---|---|---|
| **Average Precision** (95% interval) | **0.552** (0.508–0.591) | **0.368** (0.333–0.408) | **0.435** (0.396–0.477) | 0.035 |
| ROC-AUC | 0.895 | 0.841 | 0.863 | 0.500 |
| **Simulated cost reduction vs approving everything** | **48.9%** (42.2–54.8%) | 39.2% (31.5–46.0%) | 45.6% (40.8–50.3%) | – |

**Please read these alongside the results:**
1. **Results fell from validation to test.** The selected model's Average Precision dropped from 0.656 to 0.552, and its simulated saving from 67.5% to 48.9%. The cause is not established.
2. **Both precision targets were missed on the test set:** 71.5% instead of 80%, and 40.0% instead of 50%.
3. **Some features may not have been available at transaction time.** The data provider doesn't say whether the anonymized `C`, `D` and `V` features use only past information. The model without them shows how much depends on them. Neither model is proven free of leakage.
4. **The cost advantage over Logistic Regression is not established** at the primary setting: 6.1%, with an interval from −5.0% to 15.1%.
5. **Savings depend on assumed costs:** a missed fraud costs the transaction amount, and a false alarm costs 10 units.

## Business problem
A payment company has to balance two mistakes: letting fraud through, and stopping legitimate customers. Fraud is rare, so a model that approves everything is 96.5% accurate on the test set and catches nothing. This project therefore measures ranking quality (Average Precision) and simulated cost, not accuracy.

## Architecture
```mermaid
flowchart TD
    A["Raw CSVs<br/>transactions + identity"] --> B["Validated one-to-one join<br/>590,540 rows"]
    B --> C["Chronological split, locked first<br/>70% / 15% / 15%"]
    C --> D["Training period<br/>413,378 rows"]
    C --> E["Validation period<br/>88,581 rows"]
    C --> F["Test period<br/>88,581 rows"]
    D --> G["EDA and statistics"]
    D --> H["Fit preprocessing and features"]
    H --> I["Train Logistic Regression and LightGBM"]
    E --> J["Choose model and thresholds<br/>by AP and simulated cost"]
    I --> J
    J --> K["Freeze models, thresholds and code<br/>with checksums"]
    K --> L["Score the test set once"]
    F --> L
    L --> M["Metrics, error analysis, audit"]
```

## Data
- **Source:** Kaggle competition [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data). Files used: `train_transaction.csv` and `train_identity.csv`.
- **Terms:** non-commercial and academic use only, with no redistribution. No data is included in this repository.
- **Join:** one-to-one on `TransactionID`, keeping transactions without an identity record. Only 24.4% of transactions have one.
- **Labels:** the provider marks reported chargebacks as fraud, along with later transactions linked by account, email or billing address. A transaction counts as legitimate if nothing is reported within 120 days.

## Method
**Split.** By time, with no timestamp divided between periods. It was locked and committed before any label analysis. Preprocessing and models are fitted on training data only; validation is used for early stopping, model choice and thresholds.

**Features.** 430 raw inputs plus 10 engineered ones, including amount relative to the product's training median, relative hour, and category counts. "No identity record" and "blank identity field" are kept separate. Past fraud labels are never used as inputs, because chargebacks arrive late.

**Preprocessing.**
- *Logistic Regression:* log transform only where it reduces skew, median imputation, scaling, and sparse one-hot encoding. The matrix takes 689 MiB instead of 3,091 MiB.
- *LightGBM:* native handling of missing values and categories.

**Why these models.** Logistic Regression is a well-understood baseline that scores quickly. LightGBM handles missing values, mixed types and feature interactions. The selected version had the highest validation Average Precision among the candidates.

**Thresholds.** Every distinct validation score was tried, and the one with the lowest simulated cost was kept. No formula assumes the scores are probabilities, because they are not calibrated.

## Statistical findings
Training period only (413,378 transactions). Rows are not independent, so conclusions rest on effect sizes rather than p-values.

| Finding | Evidence |
|---|---|
| **Product mix hides the link between amount and fraud** | Overall, fraud amounts don't rank higher (Mann-Whitney p = 0.80, Cliff's delta −0.001). Within products they do (delta 0.21, 95% interval 0.19 to 0.23) |
| **An identity record is linked to fraud, but less than it first appears** | Odds ratio 3.60 raw, 2.20 after adjusting for product. The evidence comes almost entirely from one product |
| **Significance is not importance** | Card network: p ≈ 10⁻³⁰, but almost no effect (Cramér's V = 0.018). Product: V = 0.161 |
| **Fraud is clustered** | Resampling whole days gives an interval 3.8 times wider than treating rows as independent |

![Fraud rate by amount](reports/figures/02_amount.png)

## Model comparison (validation)
Validation also guided model choice, so these numbers are optimistic.

| Experiment | Validation AP |
|---|---|
| LightGBM, 255 leaves (selected) | 0.656 |
| LightGBM, class-weighted | 0.650 |
| LightGBM, default settings | 0.641 |
| LightGBM without `C`, `D`, `V` | 0.497 |
| Logistic Regression | 0.492 |
| No skill | 0.034 |

- **The engineered features made no measurable difference to LightGBM** (AP change −0.0001, interval −0.004 to 0.005).
- **Feature interactions probably explain most of LightGBM's advantage.** A version that can't combine features scored the same as Logistic Regression (both 0.492). This supports the idea but doesn't prove it.

## Held-out evaluation
![Precision-recall curves on the test set](reports/figures/14_test_pr_curves.png)

Selected model, with thresholds frozen on validation and a false-alarm cost of 10:

| Policy | Precision | Recall | Fraud caught | False alarms | Simulated cost | vs approving everything |
|---|---|---|---|---|---|---|
| Approve everything | – | 0% | 0 | 0 | 469,609 | – |
| 0.5 threshold | 82.2% | 35.5% | 1,093 | 236 | 364,583 | 22.4% |
| 80% precision target | 71.5% | 45.1% | 1,390 | 554 | 326,588 | 30.5% |
| 50% precision target | 40.0% | 61.0% | 1,880 | 2,816 | 249,051 | 47.0% |
| **Cost-optimal** | 17.7% | 75.7% | 2,335 | 10,835 | 239,753 | **48.9%** |

- **The cost-optimal policy is a simulation, not advice to decline real transactions.** It flags 14.9% of them, and 82.3% of those flags are legitimate.
- **Sensitivity:** the saving is 64.0% if a false alarm costs 5, and 37.2% if it costs 25. At 25, the 50% precision threshold was slightly cheaper than the one chosen as cost-optimal.
- **Where it fails:** one product (`W`) holds 89% of the missed fraud amount. In another (`S`), 51.6% of legitimate transactions were flagged.
- **Over time:** weekly Average Precision was 0.59, 0.50, 0.49, 0.60 and 0.59, so it doesn't decline steadily.

## Limitations
- **Feature timing is unverified** for `C`, `D` and `V`. If they contain later information, results are inflated, and the test set would not show it.
- **Labels arrive late.** There is no gap between training and later periods, which assumes recent labels were already known.
- **The validation-to-test decline is unexplained.** Optimistic model selection, a longer gap since training, a changing transaction mix and changing fraud patterns are all possible.
- **Costs are assumptions.** They leave out recovered money, review effort and lost customers.
- **One dataset, one test month, one random seed.** The same cards appear in training and test, so this doesn't measure performance on new customers.
- **One of 20 audit criteria was not met.** 180 test rows (0.20%) exactly repeat a training row's transaction fields, above the original 0.1% limit. I first replaced that criterion after seeing the result, then restored it. A post-hoc sensitivity check shows that leaving those rows out changes Average Precision by 0.0003.

## Reproduce
Tested on macOS (Apple Silicon, 16 GB RAM) with Python 3.14.

**1. Set up**
```bash
brew install libomp                     # OpenMP runtime LightGBM needs on macOS
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest              # tests that need data or models are skipped without them
```

**2. Get the data.** Accept the [competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules), choose "Download All", then extract the two training files:
```bash
unzip -j ieee-fraud-detection.zip train_transaction.csv train_identity.csv -d data/raw
```

**3. Data checks, analysis and features**
```bash
.venv/bin/python -m scripts.verify_data
.venv/bin/python -m scripts.make_split
.venv/bin/python -m scripts.eda
.venv/bin/python -m scripts.build_features
```

**4. Training and model comparison** (about 30 minutes)
```bash
.venv/bin/python -m src.train core ablation diagnostic search ablation_added
.venv/bin/python -m scripts.validation_shift
.venv/bin/python -m scripts.compare_models importance lgbm_s3_leaves255
.venv/bin/python -m scripts.compare_models report lgbm_s3_leaves255
.venv/bin/python -m scripts.write_validation_report
.venv/bin/python -m scripts.freeze_models
```

**5. Thresholds**
```bash
.venv/bin/python -m scripts.optimize_costs
.venv/bin/python -m scripts.write_decision_report
.venv/bin/python -m scripts.freeze_decision
```

**6. Held-out evaluation and audit**
```bash
.venv/bin/python -m scripts.score_split valid
.venv/bin/python -m scripts.evaluate_holdout valid
.venv/bin/python -m scripts.score_split test
.venv/bin/python -m scripts.evaluate_holdout test
.venv/bin/python -m scripts.audit
.venv/bin/python -m scripts.write_evaluation_report
```

**What to expect when reproducing**
- **Model files are not in Git.** Retraining from scratch was not repeated, so identical results are not guaranteed. If retrained models differ at all from the frozen ones, the freeze checks refuse to continue, by design.
- **`score_split test` runs only once,** and this repository records that it already has (`reports/test_access.json`). To run steps 4–6 yourself, delete that file, `reports/frozen_models.json` and `reports/frozen_decision.json`, and commit your changes before scoring. The audit will then report that the freeze differs from the original commit. The result is a reproduction, not a new untouched evaluation.

## Repository
```
configs/experiment.yaml   all settings: split, features, models, costs
src/                      data, features, training, metrics, decisions, statistics
scripts/                  one command per step, in the order above
tests/                    automated tests (synthetic data, plus checks on real results)
reports/                  reports, figures and result files
data/, artifacts/         contents not in Git: raw data, caches, trained models
```

| Document | Contents |
|---|---|
| [One-page summary](reports/experiment_summary.md) | The whole project in brief |
| [Evaluation report](reports/evaluation_report.md) | Full test results, error analysis, audit and disclosures |
| [Decision report](reports/decision_report.md) | Cost model and thresholds (validation) |
| [Validation report](reports/validation_report.md) | Model comparison and ablations |
| [Statistical analysis](reports/statistical_analysis.md) and [data quality](reports/data_quality_report.md) | Training-period findings |
| [Feature inventory](reports/feature_inventory.md) | Features, preprocessing and leakage risks |
| [Protocol](reports/experiment_protocol.md) and [progress log](PROGRESS.md) | What was fixed in advance, and every later decision |
