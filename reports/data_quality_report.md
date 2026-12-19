# Data quality report (Phase 1)

Scope: **training period only**, 413,378 transactions over days 1–120. All numbers come from `python -m scripts.eda` and are stored in `reports/eda_results.json`. Whole-file integrity checks (row counts, join, checksums) are in `reports/data_manifest.json`.

## Split
The split was locked and committed before any label analysis (`reports/split_manifest.json`). It was computed from `TransactionDT` only.

| Split | Rows | Share | `TransactionDT` range (s) | Days covered |
|---|---|---|---|---|
| Train | 413,378 | 70.0% | 86,400 – 10,437,996 | 119.8 |
| Validation | 88,581 | 15.0% | 10,438,003 – 13,151,840 | 31.4 |
| Test | 88,581 | 15.0% | 13,151,880 – 15,811,131 | 30.8 |

## Summary of checks

| Check | Result | Action in Phase 2 |
|---|---|---|
| Duplicate `TransactionID` | 0 | None |
| Duplicate rows ignoring the ID | 1 | Keep (could be a real repeat) |
| Duplicate rows ignoring ID and time | 263 | Keep, disclose |
| Same inputs, different label | 2 | Keep (label noise) |
| Infinite values | 0 | None |
| Negative values in `D` time-gap columns | 28 in 6 columns | Keep (negligible) |
| Constant columns | 1 (`V107`) | Drop, based on training data |
| `TransactionID` increases with time | Yes | Exclude: it is a stand-in for time |
| Column types | 398 float32, 1 float64, 5 integer, 31 text | Treat the documented integer codes (`card1`, `addr1`, …) as categories |

## Missing values
- 371 of 432 input columns have missing values, and 229 are more than half empty (figure 1, left).
- **`V` columns go missing in blocks.** For example, 46 columns from `V217` to `V278` are always missing together (75.6% of rows). Logistic Regression therefore needs one missing-value flag per block, not one per column.

### Missing identity record vs missing identity field
These are different situations and are kept separate (figure 1, right).

| Situation | Size | Meaning |
|---|---|---|
| **No identity record** | 303,467 rows (73.4%) | The transaction has no row in the identity table, so all 40 identity columns are empty together |
| **Record exists, one field missing** | Varies by field, among the 109,911 rows with a record | The record was collected but that field is blank |

Among transactions that do have a record, missingness ranges from 0% (`id_01`, `id_12`) to 96.7% (`id_24`). No record is entirely empty.

**Having a record depends almost entirely on the product:**

| Product | W | C | H | R | S |
|---|---|---|---|---|---|
| Transactions with an identity record | 0% | 89.4% | 99.7% | 99.6% | 99.6% |

Field missingness also follows product. `id_30` is missing for every product C record, but for only 3–7% of records in H, R and S.

## Leakage screen
- **No single numeric feature is suspiciously strong.** The best ROC-AUC is 0.746 (`D5`, lower values riskier, observed in 46% of rows). A copy of the label would be near 1.0.
- **Time stand-ins:** `TransactionID` and raw `TransactionDT` identify the period. Both are excluded from model inputs.
- **Drift:** the strongest time trends are in a block of `V` columns (`V143`–`V166`, only 16% observed), with rank correlations up to −0.34 with time.
- **Repeated cards:** see "Dependence" in `statistical_analysis.md`. A "was this card's last transaction fraud?" feature would look very strong, but chargebacks arrive late, so using it would leak the future. It will not be built.
- **Not provable:** how the anonymized `C`, `D`, `M` and `V` features were built is undisclosed. This screen can't rule out subtle leakage inside them.
