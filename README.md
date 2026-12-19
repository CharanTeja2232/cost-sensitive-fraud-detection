# Cost-Sensitive Financial Fraud Detection and Risk Scoring

An offline research prototype that scores the fraud risk of online transactions (IEEE-CIS dataset) and turns those scores into decisions under an explicit, hypothetical cost model. It is not a production system.

> Status: **Phase 0 (setup and data verification) complete**. Results sections will be filled in only from executed code. See `PROGRESS.md`.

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

## Repository layout
```
configs/experiment.yaml   frozen protocol parameters (seed, split, metrics, costs)
src/config.py             config loading, seeds, CPU thread limits
src/data.py               CSV loading and validated one-to-one left join
scripts/verify_data.py    Phase 0 dataset verification -> reports/data_manifest.json
tests/                    pytest suite (synthetic fixtures only)
reports/                  protocol, manifests, figures, reports
data/, artifacts/         git-ignored (raw data, caches, models)
```
