# PROGRESS

Started 2026-12-19 20:01 IST. Hard limit: 6 h.

| Phase | Budget | Status | Elapsed |
|---|---|---|---|
| 0 Setup and dataset verification | 20 min | **Complete**, awaiting approval for Phase 1 | ~10 min active (excludes the wait for the download) |
| 1 Data quality, EDA, statistics | 40 min | Not started | – |
| 2 Leakage-safe preprocessing and features | 45 min | Not started | – |
| 3 Model training and selection | 75 min | Not started | – |
| 4 Cost-sensitive decisions | 40 min | Not started | – |
| 5 Final evaluation and audit | 45 min | Not started | – |
| 6 Documentation and resume | 25 min | Not started | – |

## Phase 0 results (measured)
- **Machine:** Apple M5, 10 cores, 16 GB RAM (about 67% free at check), 324 GiB free disk, macOS arm64.
- **Python:** 3.14.7 in a venv. System 3.15.0 was not used, because a newer interpreter risks missing wheels.
- **Packages:** pinned in `requirements.txt`. LightGBM 4.7.0 needed `brew install libomp`; after that, a training smoke test passed.
- **Licence:** verified on the Kaggle rules page (s.7A non-commercial/academic use, s.7B no redistribution).
- **Labeling, currency and time definitions:** verified from the host's data post (discussion/101203). See `reports/experiment_protocol.md`.
- **Tests:** 5 passed, 0 failed (`tests/test_data.py`, join integrity on synthetic fixtures).
- **Dataset:** downloaded by the user from Kaggle as `ieee-fraud-detection.zip` (123,856,947 bytes, SHA-256 `4cc646da09d0a9b265983ffed775b1f9ee15af5266586df610e04d6adae0b829`). The archive passed its integrity test. Only the two training CSVs were extracted. File checksums and all counts are in `reports/data_manifest.json`.
  - Transactions: 590,540 rows × 394 columns. Identity: 144,233 rows × 41 columns.
  - Join: 590,540 rows × 435 columns, row count preserved, 0 duplicate IDs, 0 orphan identity rows. 24.42% of transactions have an identity record.
  - Fraud: 20,663 of 590,540 (3.499%), confirmed by a second read with a different CSV engine.
  - Time: `TransactionDT` 86,400 to 15,811,131 s (182.0 days), no missing values, sorted. 33,932 rows share a timestamp with another row.
  - Amount: 0.251 to 31,937.391, no missing or non-positive values.
  - Schema: 433 candidate input columns before feature selection (402 numeric, 31 text). All 49 documented categorical columns are present.
- **Feasibility:** the joined table uses 1.06 GB in memory. CSV verification peaked at about 5.3 GB. LightGBM took 5.1 s for 100 rounds on the first 70% of rows (413,378 × 433), with a 3.75 GB peak. That was a timing probe only and no metrics were computed. Full-data training is feasible, so no subsampling is needed.

## Decisions log
| # | Decision | Why | Alternative rejected |
|---|---|---|---|
| D1 | Python 3.14 venv | 3.15 too new for reliable wheels | conda (heavier) |
| D2 | Downcast float64 → float32 except ID, time, amount and target | Halves memory | Keep float64 (about 2 GB) |
| D3 | Strict join: raise on duplicate keys, orphan identity rows or row-count change | Silent join errors corrupt everything downstream | Warn only |
| D4 | Pre-registered a secondary precision target of 0.50 alongside 0.80 | Avoids post-hoc target shopping if 0.80 is infeasible | Choose a fallback after seeing validation |
| D5 | No train/validation embargo gap; label delay disclosed instead | Simplicity and time budget | 30-day gap (costs data, adds complexity) |
| D6 | Overall label prevalence computed in Phase 0 only as one aggregate | The spec asks to verify it; no per-period label stats before the split | – |

## Outstanding
- [x] Data provided by the user and verified.
- [ ] User approval to start Phase 1.
- [ ] Initial git commit, after the user approves.

## Implementation plan (by phase)
- **P1:** `src/data.py` gets `chronological_split()` (tie-aware) and a split manifest. `notebooks/01_eda.ipynb` plus `scripts/eda.py` produce 4–6 figures, training period only. Statistics: Mann-Whitney U plus Cliff's delta on amount; chi-square plus Cramér's V on ProductCD, card4/card6 and DeviceType (rare levels pooled).
- **P2:** `src/features.py` adds log amount, DT-relative day/hour, `has_identity`, train-fitted frequency encodings, and an amount-decimal feature. Logistic Regression uses a ColumnTransformer (median impute + missing indicators + scaling; one-hot with `handle_unknown="ignore"`, min_frequency). LightGBM uses native NaN handling and category dtype with train-fitted categories. Leakage tests are added.
- **P3:** `src/train.py` trains the baseline, Logistic Regression (×2 weightings) and LightGBM (×2 weightings + ≤6 configurations, early stopping). `src/evaluate.py` computes metrics. Results go to `reports/metrics.json`, plus one feature ablation.
- **P4:** `src/decision.py` adds the cost function, a threshold sweep on validation, the policy table, FP cost 5/10/25 sensitivity, and the frozen config.
- **P5:** freeze, then a single test scoring of both models, error analysis, feature importance, an optional time-block bootstrap, the full test suite and the audit checklist.
- **P6:** README, a one-page summary, resume bullets and interview notes.
