# Cost-Sensitive Financial Fraud Detection and Risk Scoring

An offline research prototype that scores the fraud risk of online transactions (IEEE-CIS dataset) and turns those scores into decisions under an explicit, hypothetical cost model. It is not a production system.

> Status: **Phase 5 (held-out evaluation and audit) complete**. Final results are in [`reports/evaluation_report.md`](reports/evaluation_report.md); earlier reports show validation results. Results sections will be filled in only from executed code. See `PROGRESS.md`.

## Methodology at a glance
- Chronological 70/15/15 train/validation/test split, with no timestamp split across sets.
- Preprocessing is fitted on training data only.
- Comparison of a no-skill baseline, Logistic Regression and LightGBM, selected by Average Precision on validation.
- Decision thresholds are optimized on validation for a simulated cost (missed fraud = transaction amount, false positive = 10 units), then frozen before a single held-out test evaluation.

The full pre-registered protocol is in [`reports/experiment_protocol.md`](reports/experiment_protocol.md).

## Setup
Tested on macOS (Apple Silicon) with Python 3.14.

```bash
brew install libomp                     # OpenMP runtime required by LightGBM on macOS
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
```

## Data access
The data is under the Kaggle competition rules: non-commercial and academic use only, and no redistribution. It is not included in this repo.

1. Sign in to Kaggle and accept the rules at <https://www.kaggle.com/competitions/ieee-fraud-detection/rules>.
2. Get the training files, using either option:
   - **Kaggle CLI:** with a Kaggle API token configured, run:
     ```bash
     .venv/bin/kaggle competitions download -c ieee-fraud-detection -f train_transaction.csv -p data/raw
     .venv/bin/kaggle competitions download -c ieee-fraud-detection -f train_identity.csv -p data/raw
     ```
     Then unzip any `.zip` files in `data/raw/`.
   - **Manual:** use "Download All" on the competition's Data tab, then extract only the training files:
     ```bash
     unzip -j ieee-fraud-detection.zip train_transaction.csv train_identity.csv -d data/raw
     ```
3. Verify the data. This writes `reports/data_manifest.json` (checksums, counts, schema, join checks) and caches `data/processed/joined.parquet`:
   ```bash
   .venv/bin/python -m scripts.verify_data
   ```

## Reproduce the analysis so far
```bash
.venv/bin/python -m scripts.make_split   # locks reports/split_manifest.json; refuses to change an existing one
.venv/bin/python -m scripts.eda          # training period only -> reports/eda_results.json and reports/figures/
.venv/bin/python -m scripts.build_features  # fit preprocessing on training data -> reports/preprocessing_summary.json
.venv/bin/python -m src.train core ablation diagnostic search ablation_added   # about 30 minutes
.venv/bin/python -m scripts.validation_shift
.venv/bin/python -m scripts.compare_models importance lgbm_s3_leaves255        # about 4 minutes
.venv/bin/python -m scripts.compare_models report lgbm_s3_leaves255            # -> reports/metrics.json and figures
.venv/bin/python -m scripts.write_validation_report
.venv/bin/python -m scripts.freeze_models                                      # refuses to change an existing freeze
.venv/bin/python -m scripts.optimize_costs                                     # thresholds, policy costs and figures
.venv/bin/python -m scripts.write_decision_report
.venv/bin/python -m scripts.freeze_decision                                    # refuses to change an existing freeze
.venv/bin/python -m scripts.score_split valid && .venv/bin/python -m scripts.evaluate_holdout valid   # rehearsal
.venv/bin/python -m scripts.score_split test                                   # allowed once, from a clean commit
.venv/bin/python -m scripts.evaluate_holdout test
.venv/bin/python -m scripts.audit
.venv/bin/python -m scripts.write_evaluation_report
```
Findings: [`reports/data_quality_report.md`](reports/data_quality_report.md) and [`reports/statistical_analysis.md`](reports/statistical_analysis.md). Features and leakage risks: [`reports/feature_inventory.md`](reports/feature_inventory.md). Model comparison: [`reports/validation_report.md`](reports/validation_report.md). Decision policies: [`reports/decision_report.md`](reports/decision_report.md).

## Repository layout
```
configs/experiment.yaml   frozen protocol parameters (seed, split, metrics, costs)
src/config.py             config loading, seeds, CPU thread limits
src/data.py               CSV loading, validated join, locked chronological split
src/stats.py              rank effects, chi-square with pooling, stratified odds ratios, day bootstrap
src/features.py           training-fitted features and preprocessing pipelines for both models
src/train.py              runs the experiments listed in the config, one process per run
src/decision.py           simulated cost model and empirical threshold selection
src/evaluate.py           metrics, precision-target thresholds, paired day bootstrap
scripts/verify_data.py    Phase 0 dataset verification -> reports/data_manifest.json
scripts/make_split.py     Phase 1 split lock (reads no labels)
scripts/eda.py            Phase 1 EDA and statistics, training period only (plots in eda_figures.py)
scripts/build_features.py Phase 2 preprocessing run with time and memory measurements
scripts/validation_shift.py, compare_models.py, write_validation_report.py, freeze_models.py   Phase 3 analysis and freeze
scripts/optimize_costs.py, write_decision_report.py, freeze_decision.py   Phase 4 policies and freeze
scripts/score_split.py, evaluate_holdout.py, audit.py, write_evaluation_report.py   Phase 5 held-out evaluation and audit
tests/                    pytest suite (synthetic fixtures only)
reports/                  protocol, manifests, figures, reports
data/, artifacts/         git-ignored (raw data, caches, models)
```
